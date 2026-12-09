#!/usr/bin/env python3
"""The trial of ElevenLabs' Speech Engine as Keep's voice: this Mac's microphone and headphones, their
transcription, turn-taking and speech, and a running Keep server as the LLM in between.

Run by a person — never by the server, never by a test — with headphones on (nothing cancels the
echo, so on speakers the reply would interrupt itself), in three terminals from the root of the
checkout:

    ./start.sh                                               # 1. a Keep server on this Mac (port 8888)
    /Applications/Tailscale.app/Contents/MacOS/Tailscale funnel 3001     # 2. the tunnel; prints https://<mac>.<tailnet>.ts.net
    tools/speech_engine_trial/run.sh https://<mac>.<tailnet>.ts.net      # 3. the trial; Ctrl-C ends it

ElevenLabs bills the session by the minute from the first line to Ctrl-C: there is no wake word here.

Two connections make it up. The audio one goes out from here (the SDK's `Conversation` over this
Mac's default input and output, opened with sounddevice as the server's own audio is). The text one comes in: when ElevenLabs decides a turn is over it
calls the WebSocket server this script runs on --port, through the tunnel, with the turn as text —
every such connection carries a JWT signed with the API key and is refused without it. The turn goes
to Keep's /stream as a spoken request in text mode, the reply's text comes back token by token over
/stream_text (the app's overlay) and ElevenLabs speaks it. So it is the real assistant: commands
run, and the turns are in its history.

The first run creates a Speech Engine named "Keep trial" on the ElevenLabs account of the config's
key; every run points it at the URL, the voice and the language given. `--delete` removes it. A
session ends by itself after ten minutes, the engine's limit.

It runs on an SDK the server does not have (the server pins an older one), so `run.sh` keeps a venv
of its own beside this file."""
import argparse
import asyncio
import json
import os
import queue
import sys
import threading
import time
import uuid
from pathlib import Path
from urllib.parse import urlparse

import httpx
import sounddevice
import yaml
from elevenlabs.client import AsyncElevenLabs, ElevenLabs
from elevenlabs.conversational_ai.conversation import AudioInterface, Conversation
from elevenlabs.types import SpeechEngineAuthConfig, SpeechEngineConfig, TtsConversationalConfigInput

ROOT = Path(__file__).resolve().parents[2]
ENGINE_NAME = "Keep trial"
WS_PATH = "/ws"
DEFAULT_VOICE = "QtY3JBOUKEB5xzrRfOKc"   # the daytime voice of ElevenLabsVoiceSynthesizer
# How long ElevenLabs waits for the reply's text: its most (the default is 4), since a turn that
# runs a command writes nothing meanwhile. The SDK has no argument for it; the API takes the field.
REPLY_TIMEOUT_SECONDS = 15


def say(line: str) -> None:
    print(f"{time.strftime('%H:%M:%S')}  {line}", flush=True)


def install_config() -> dict:
    path = Path(os.environ.get("FLOXY_CONFIG") or ROOT / "config.yaml").expanduser()
    return yaml.safe_load(path.read_text()) or {}


def public_ws_url(tunnel: str) -> str:
    """wss://<host>/ws from whatever the tunnel printed (an https:// address, with or without a path)."""
    parsed = urlparse(tunnel if "://" in tunnel else f"https://{tunnel}")
    return f"wss://{parsed.netloc}{WS_PATH}"


async def find_engine(client: AsyncElevenLabs) -> str | None:
    found = await client.speech_engine.list(search=ENGINE_NAME)
    return next((e.speech_engine_id for e in found.speech_engines if e.name == ENGINE_NAME), None)


async def ensure_engine(client: AsyncElevenLabs, ws_url: str, voice: str, lang: str):
    # With client auth on, only a signed URL made with the API key opens an audio session: without
    # it whoever has the engine's id could talk to the assistant while the trial runs.
    settings = dict(speech_engine=SpeechEngineConfig(ws_url=ws_url),
                    tts=TtsConversationalConfigInput(voice_id=voice), language=lang,
                    auth=SpeechEngineAuthConfig(enable_auth=True),
                    request_options={"additional_body_parameters": {"cascade_timeout_seconds": REPLY_TIMEOUT_SECONDS}})
    engine_id = await find_engine(client)
    if engine_id:
        say(f"Speech Engine {engine_id} exists: pointing it at {ws_url} (voice {voice}, language {lang}).")
        return await client.speech_engine.update(engine_id, **settings)
    engine = await client.speech_engine.create(name=ENGINE_NAME, **settings)
    say(f"Created Speech Engine {engine.engine_id} at {ws_url} (voice {voice}, language {lang}).")
    return engine


class MacAudio(AudioInterface):
    """This Mac's default microphone and output, in the 16 kHz mono 16-bit PCM the conversation
    socket speaks both ways."""
    RATE = 16000
    INPUT_FRAMES = 4000   # 250 ms a chunk, what the SDK recommends

    def start(self, input_callback) -> None:
        self._pending: queue.Queue[bytes] = queue.Queue()
        self._stopped = threading.Event()
        self._input = sounddevice.RawInputStream(
            samplerate=self.RATE, channels=1, dtype="int16", blocksize=self.INPUT_FRAMES,
            callback=lambda data, frames, at, status: input_callback(bytes(data)))
        self._output = sounddevice.RawOutputStream(samplerate=self.RATE, channels=1, dtype="int16")
        self._input.start()
        self._output.start()
        self._player = threading.Thread(target=self._play, daemon=True)
        self._player.start()
        say(f"Microphone: {sounddevice.query_devices(kind='input')['name']}; "
            f"output: {sounddevice.query_devices(kind='output')['name']}.")

    def stop(self) -> None:
        self._stopped.set()
        self._player.join()
        for stream in (self._input, self._output):
            stream.stop()
            stream.close()

    def output(self, audio: bytes) -> None:
        self._pending.put(audio)

    def interrupt(self) -> None:
        dropped = 0
        while True:
            try:
                self._pending.get_nowait()
                dropped += 1
            except queue.Empty:
                break
        say(f"        interrupted: {dropped} chunks of speech dropped.")

    def _play(self) -> None:
        while not self._stopped.is_set():
            try:
                self._output.write(self._pending.get(timeout=0.25))
            except queue.Empty:
                pass


class KeepBrain:
    """One turn's text to a Keep server, the reply's text back as it is written."""

    def __init__(self, server: str, lang: str):
        self.server = server.rstrip("/")
        self.lang = lang

    async def on_transcript(self, transcript, session) -> None:
        query = next((m.content for m in reversed(transcript) if m.role == "user"), "").strip()
        if not query:
            say("A transcript without a user turn: nothing to answer.")
            return
        say(f"you   ▸ {query}")
        await session.send_response(self.reply(query))

    async def reply(self, query: str):
        request_id = uuid.uuid4().hex
        heard_at = time.monotonic()
        text = ""
        async with httpx.AsyncClient(timeout=httpx.Timeout(None, connect=5)) as http:
            # /stream runs the request; its body is the reply whole, which the overlay has already delivered.
            request = asyncio.create_task(http.get(f"{self.server}/stream", params={
                "source": "VoiceToVoice", "text": "true", "query": query, "lang": self.lang,
                "request_id": request_id, "mic": "speech-engine-trial"}))
            try:
                async with http.stream("GET", f"{self.server}/stream_text",
                                       params={"request_id": request_id}) as overlay:
                    if overlay.status_code != 200:
                        say(f"        Keep answered /stream_text with {overlay.status_code}: the reply's text is not streamed.")
                    async for line in overlay.aiter_lines():
                        event = json.loads(line) if line.strip() else {}
                        kind = event.get("type")
                        if kind == "token":
                            if not text:
                                say(f"        Keep's first text after {time.monotonic() - heard_at:.2f}s")
                            text += event["text"]
                            yield event["text"]
                        elif kind == "command":
                            item = event.get("item") or {}
                            say(f"        command {item.get('state', '')}: {item.get('text', '')}")
                        elif kind == "done":
                            break
                status = (await request).status_code
                if status != 200:
                    say(f"        Keep answered /stream with {status}: no reply for this turn.")
            except asyncio.CancelledError:
                say(f"        interrupted after {time.monotonic() - heard_at:.2f}s — a new turn came in.")
                raise
            except httpx.HTTPError as e:
                say(f"        Keep at {self.server} is out of reach ({type(e).__name__}: {e}) — is the server running?")
            finally:
                request.cancel()
        say(f"keep  ▸ {text.strip() or '(no text)'}  [{time.monotonic() - heard_at:.2f}s to write]")


def open_audio(api_key: str, engine_id: str) -> Conversation:
    """The audio session over this Mac's default microphone and output, opened with a signed URL:
    the conversation socket takes a Speech Engine's id where an agent's goes."""
    conversation = Conversation(
        ElevenLabs(api_key=api_key), engine_id, requires_auth=True, audio_interface=MacAudio(),
        callback_user_transcript=lambda text: say(f"        ElevenLabs heard: {text}"),
        callback_latency_measurement=lambda ms: say(f"        ElevenLabs latency: {ms} ms"),
        callback_disconnect=lambda details: say(f"The audio session ended: {details}"))
    conversation.start_session()
    return conversation


async def run(args) -> int:
    config = install_config()
    api_key = os.environ.get("ELEVENLABS_API_KEY") or (config.get("api_keys") or {}).get("elevenlabs")
    if not api_key:
        say("No ElevenLabs key: set api_keys.elevenlabs in config.yaml or ELEVENLABS_API_KEY.")
        return 1
    client = AsyncElevenLabs(api_key=api_key)

    if args.delete:
        engine_id = await find_engine(client)
        if not engine_id:
            say(f"No Speech Engine named '{ENGINE_NAME}' on the account: nothing to delete.")
            return 0
        await client.speech_engine.delete(engine_id)
        say(f"Deleted Speech Engine {engine_id}.")
        return 0

    voice = args.voice or ((config.get("tts") or {}).get("elevenlabs") or {}).get("voice") or DEFAULT_VOICE
    lang = args.lang or str(config.get("language") or "en").split("-")[0]
    engine = await ensure_engine(client, public_ws_url(args.tunnel), voice, lang)

    brain = KeepBrain(args.server, lang)
    server = asyncio.create_task(engine.serve(
        port=args.port, path=WS_PATH, debug=args.debug,
        on_transcript=brain.on_transcript,
        on_init=lambda conversation_id, session: say(f"ElevenLabs connected for the text side: conversation {conversation_id}."),
        on_error=lambda err, session: say(f"Text side error: {type(err).__name__}: {err}"),
        on_disconnect=lambda session: say("ElevenLabs disconnected from the text side.")))
    await asyncio.sleep(0.5)   # the listener is up, or its task has failed (the port taken)
    if server.done():
        say(f"The text side did not start on port {args.port}: {server.exception()}")
        return 1
    say(f"Text side listening on port {args.port}{WS_PATH}; Keep at {brain.server}.")

    conversation = await asyncio.to_thread(open_audio, api_key, engine.engine_id)
    say("Listening — talk. Ctrl-C ends the session.")
    try:
        await asyncio.to_thread(conversation.wait_for_session_end)
    finally:
        conversation.end_session()
        server.cancel()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("tunnel", nargs="?", help="the tunnel's public address, as Tailscale Funnel prints it")
    parser.add_argument("--server", default="http://127.0.0.1:8888", help="the Keep server that answers")
    parser.add_argument("--port", type=int, default=3001, help="the local port the tunnel forwards to")
    parser.add_argument("--voice", help="ElevenLabs voice id (default: tts.elevenlabs.voice, else Keep's daytime voice)")
    parser.add_argument("--lang", help="language code (default: the config's language)")
    parser.add_argument("--debug", action="store_true", help="the SDK's own lines for the text side")
    parser.add_argument("--delete", action="store_true", help="remove the trial's Speech Engine from the account")
    args = parser.parse_args()
    if not args.tunnel and not args.delete:
        parser.error("the tunnel's address is required")
    try:
        return asyncio.run(run(args))
    except KeyboardInterrupt:
        say("Ended.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
