#!/usr/bin/env python3
"""Plays a scenario to the real Keep app, so the landing page's animation is a screen recording of
the app itself: a server that speaks the app's chat routes and answers each message typed in the
app with the scenario's next reply — the thinking, the commands, the photo, the text streaming in.

    python docs/chatgif/serve.py docs/chatgif/scenarios/chair.yaml

Set the app's server to the address this prints, type what the terminal says next and record the
screen. The routes, the event stream and every item are the real server's (`interfaces/app`): only
the chat hub behind the transport is replaced by the script. Nothing of an install is read or
written — the config is the example one, the chat lives in a temporary folder, and no phone is
registered for notifications.

In the app, `//restart` empties the chat and starts the script over, `//restart 3` at the third
conversation; the stop button plays the rest of a reply at once.
"""
import argparse
import asyncio
import os
import queue
import re
import signal
import socket
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from html import escape
from pathlib import Path
from typing import Callable, Optional

import yaml

ROOT = Path(__file__).resolve().parents[2]
if "common.ConfigManager" not in sys.modules:       # run as a script: never the install's config.yaml
    os.environ.setdefault("FLOXY_CONFIG", str(ROOT / "config.example.yaml"))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from quart import Quart, request  # noqa: E402

from assistant import Dashboard  # noqa: E402
from assistant.commands.CommandEcho import describe_completion  # noqa: E402
from common.logging import info, note, trace  # noqa: E402
from interfaces.app import routes  # noqa: E402
from interfaces.app.AppTransport import CONVERSATION, KIND_USER, REPLYING, AppTransport, working_facts  # noqa: E402
from interfaces.app.Devices import Devices  # noqa: E402
from interfaces.app.Transcript import Transcript, new_id  # noqa: E402
from interfaces.chat import RichText  # noqa: E402
from interfaces.chat.ChatTypes import PHASE_COMMANDS, PHASE_THINKING, PHASE_WAITING, Progress  # noqa: E402
from interfaces.Interface import run_shutdown_hooks  # noqa: E402

DEFAULT_PORT = 8877
RESTART = "//restart"
# How often the working line counts on while the script thinks or runs a command.
TICK = 0.1
# The model reading what its commands handed back, before the reply starts.
ROUND_SECONDS = 0.6
# The scenario's pace, where it names none (the keys are the scenario's own).
PACE = {"thinking": 1.6, "command_pace": 1.0, "stream_cps": 250.0, "transition": 3.0}
_INLINE = ((r"`([^`]+)`", "code"), (r"\*\*(.+?)\*\*", "b"), (r"\*(.+?)\*", "i"), (r"~~(.+?)~~", "s"))


def to_html(text: str) -> str:
    """A scenario's text (**bold**, *italic*, ~~strike~~, `code`) in the chat's dialect."""
    html = escape(text.strip(), quote=False)
    for pattern, tag in _INLINE:
        html = re.sub(pattern, rf"<{tag}>\1</{tag}>", html)
    return html


def _whole_words(text: str, end: int) -> str:
    """The first *end* characters of *text*, cut back to the last word that is whole."""
    if end >= len(text):
        return text
    return text[:max(text.rfind(" ", 0, end), text.rfind("\n", 0, end)) + 1]


@dataclass
class Turn:
    """One message the user types and what the script answers it with."""
    says: str
    picture: Optional[Path]         # what the user sends with it
    conversation: int
    replies: list = field(default_factory=list)
    clears_after: Optional[float] = None    # the seconds the finished conversation stays; None: it goes on


class Scenario:
    """A scenario file as the turns of a chat: the user's messages, each with the assistant's
    messages that follow it, cut into conversations at the `transition` items."""

    def __init__(self, path: Path):
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        self.folder = Path(path).parent
        self.pace = {key: float(data.get(key, default)) for key, default in PACE.items()}
        self.turns: list[Turn] = []
        conversation = 1
        for message in data["messages"]:
            if not isinstance(message, dict) or "transition" in message:
                if not self.turns or self.turns[-1].clears_after is not None:
                    trace("Scenario: a transition with no conversation before it, skipped")
                    continue
                hold = message["transition"] if isinstance(message, dict) else self.pace["transition"]
                self.turns[-1].clears_after = float(hold)
                conversation += 1
            elif message["from"] == "user":
                picture = (self.folder / message["image"]).resolve() if message.get("image") else None
                self.turns.append(Turn(message.get("text", ""), picture, conversation))
            elif self.turns:
                self.turns[-1].replies.append(message)
            else:
                info("Scenario: an assistant message before the first of the user's has nothing to answer, skipped")
        if not self.turns:
            raise ValueError(f"{path} holds no message of the user's: nothing to answer")
        info(f"Scenario: {len(self.turns)} turn(s) in {self.turns[-1].conversation} conversation(s) from {path}")


class _NoPush:
    """Where the notifications of a scripted chat go."""

    def push(self, device, kind, body, title="") -> None:
        trace(f"Script: a {kind} is no notification here")

    def stop(self) -> None:
        pass


class ScriptedTransport(AppTransport):
    """The app's transport with a scenario where the chat hub is: a message from an app is
    answered by the next turn, played through the calls a real reply makes."""

    def __init__(self, transcript: Transcript, scenario: Scenario, sleep: Optional[Callable[[float], None]] = None):
        super().__init__(transcript, devices=Devices(), sender=_NoPush())
        self.scenario = scenario
        self._next = 0
        self._stopped = threading.Event()       # the app's stop button: the waits of this reply are over
        self._sleep = sleep or self._stopped.wait
        self._asked: queue.SimpleQueue = queue.SimpleQueue()

    def start(self, hub=None) -> None:
        threading.Thread(target=self._answer_for_ever, name="chatgifscript", daemon=True).start()
        self.prompt()

    def _answer_for_ever(self) -> None:
        while True:
            self.answer(self._asked.get())

    # --- from the apps ------------------------------------------------------------------------

    def submit(self, item_id: str, text: str, user: str = "", pictures: list = (), device: str = "") -> bool:
        text = (text or "").strip()
        pictures = list(pictures)
        if not text and not pictures:
            trace("Script: empty message ignored")
            return False
        if item_id and self.transcript.item(item_id) is not None:
            info(f"Script: message {item_id} is in the list already, sent again — no second turn")
            return True
        self.transcript.upsert(item_id or new_id(), KIND_USER, text=text,
                               images=[self._keep_picture(picture) for picture in pictures])
        self._asked.put(text)
        return True

    def interrupt(self) -> None:
        info("Script: stop — the rest of the reply is played at once")
        self._stopped.set()

    def register_device(self, device_id, token, environment, key, name) -> None:
        info("Script: a phone's registration for notifications is not kept — nothing is ever pushed from here")

    # --- the script ---------------------------------------------------------------------------

    def answer(self, text: str) -> None:
        """Play the next turn as the answer to what was typed, whatever it says."""
        words = text.split()
        if words and words[0] == RESTART:
            self.restart(int(words[1]) if len(words) > 1 and words[1].isdigit() else 1)
            return
        turns = self.scenario.turns
        number, turn = self._next, turns[self._next]
        self._next = (number + 1) % len(turns)
        info(f"Script: turn {number + 1} of {len(turns)} (conversation {turn.conversation})"
             + ("" if text == turn.says else " — answered, though what was typed is not the script's line"))
        self._stopped.clear()
        self.reply_started(CONVERSATION)
        try:
            for reply in turn.replies:
                self._reply(reply)
        finally:
            self.reply_finished(CONVERSATION)
        if turn.clears_after is not None:
            self._wait(turn.clears_after)
            self.clear()
        if not self._next:
            info("Script: that was the last turn, the next message starts the script over")
        self.prompt()

    def restart(self, conversation: int = 1) -> None:
        turns = self.scenario.turns
        self._next = next((n for n, turn in enumerate(turns) if turn.conversation == conversation), 0)
        info(f"Script: starting over at conversation {turns[self._next].conversation}")
        self.clear()
        self.prompt()

    def clear(self) -> None:
        items = self.transcript.items()
        for item in items:
            self.transcript.remove(item["id"])
        info(f"Script: the chat is empty again ({len(items)} item(s) removed)")

    def prompt(self) -> None:
        """Say in the terminal what to type in the app next."""
        turns = self.scenario.turns
        turn = turns[self._next]
        note(f"Type next ({self._next + 1}/{len(turns)}, conversation {turn.conversation}):  {turn.says}"
             + (f"\n    with the picture {turn.picture}" if turn.picture else ""))

    def _reply(self, message: dict) -> None:
        """One message of the assistant's, in the order a real reply arrives: the thinking,
        the commands and the round after them, the photo, the text."""
        pace = self.scenario.pace
        self._wait(message.get("pause_before", 0))
        draft = self.begin_draft(CONVERSATION)
        self._think(draft, message.get("thinking", pace["thinking"]), message.get("thought", ""))
        commands = message.get("commands") or []
        if commands:
            draft.discard()
            for command in commands:
                self._command(command if isinstance(command, dict) else {"text": command})
            draft = self.begin_draft(CONVERSATION)
            self._think(draft, ROUND_SECONDS)
        if message.get("image"):
            self.send_photo(CONVERSATION, (self.scenario.folder / message["image"]).read_bytes())
        html = to_html(message.get("text", ""))
        if html:
            self._stream(draft, html, message.get("cps", pace["stream_cps"]))
        else:
            trace("Script: a message without text, nothing to stream")
            draft.discard()
        self._wait(message.get("after", 0))

    def _think(self, draft, seconds: float, thought: str = "") -> None:
        steps = max(1, round(seconds / TICK))
        for step in range(1, steps + 1):
            elapsed = step * TICK
            if thought:
                shown = _whole_words(thought.strip(), len(thought) * step // steps)
                tokens = len(shown) // 4
                draft.show_progress(Progress(phase=PHASE_THINKING, thinking_text=shown, output_tokens=tokens,
                                             elapsed=elapsed, rate=tokens / elapsed))
            else:
                draft.show_progress(Progress(phase=PHASE_WAITING, elapsed=elapsed))
            self._wait(TICK)

    def _command(self, command: dict) -> None:
        text, result = command["text"], command.get("result")
        seconds = float(command.get("seconds", self.scenario.pace["command_pace"]))
        ref = self.send_command_line(CONVERSATION, text)
        for step in range(1, round(seconds / TICK) + 1):
            self.transcript.set_working(working_facts(Progress(phase=PHASE_COMMANDS, elapsed=step * TICK, commands=1)))
            self._wait(TICK)
        # The time the script gave it, whatever the clock made of the waits.
        self.finish_command_line(CONVERSATION, ref, text, describe_completion(time.time() - seconds, result), result)
        self.transcript.set_working(REPLYING)

    @staticmethod
    def _result_file(text: str) -> bytes:
        return text.encode("utf-8")     # a scenario's own words: no vault to keep out of them

    def _stream(self, draft, html: str, cps: float) -> None:
        shown = step = 0
        while True:
            step += 1
            end = int(step * routes.BATCH_SECONDS * cps)
            if end >= len(html):
                break
            cut = RichText.safe_prefix_end(_whole_words(html, end))
            if cut > shown:
                draft.update(html[:cut])
                shown = cut
            self._wait(routes.BATCH_SECONDS)
        draft.finalize(html)

    def _wait(self, seconds: float) -> None:
        if seconds > 0:
            self._sleep(seconds)


def build_app(transport: ScriptedTransport) -> Quart:
    """The chat routes of the real server, and of the rest what the app asks a server for."""
    app = Quart(__name__)
    routes.register(app, transport, lambda: Dashboard.snapshot(None))

    @app.route("/health")
    async def health():
        return {"status": "ok", "version": "scripted demo"}, 200

    @app.route("/voice_ready")
    async def voice_ready():
        return {"ready": False, "reason": "The scripted demo server has no voice."}, 200

    @app.route("/log")
    async def log():
        trace(f"{request.args.get('name', 'app')}: {request.args.get('message', '')}")
        return "", 200

    return app


def _addresses(port: int) -> list[str]:
    """Where an app reaches this server: the simulator on this Mac, a phone on its network."""
    found = [f"localhost:{port}", f"{socket.gethostname()}:{port}"]
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("192.0.2.1", 9))     # sends nothing: asks the system which address leads out
            found.append(f"{probe.getsockname()[0]}:{port}")
    except OSError as e:
        trace(f"No address on a network found ({e})")
    return found


async def _serve(app: Quart, port: int) -> None:
    from hypercorn.asyncio import serve
    from hypercorn.config import Config

    stop = asyncio.Event()
    for name in (signal.SIGINT, signal.SIGTERM):
        asyncio.get_running_loop().add_signal_handler(name, stop.set)

    async def stopped():
        await stop.wait()
        run_shutdown_hooks(app)     # ends the event streams, which never end by themselves

    config = Config()
    config.bind = [f"0.0.0.0:{port}"]
    config.graceful_timeout = 2
    await serve(app, config, shutdown_trigger=stopped)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scenario", type=Path)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = ap.parse_args()

    scenario = Scenario(args.scenario)
    with tempfile.TemporaryDirectory(prefix="chatgif-") as folder:
        transport = ScriptedTransport(Transcript(Path(folder), autosave=False), scenario)
        app = build_app(transport)
        note("Set the app's server to one of: " + ", ".join(_addresses(args.port)))
        transport.start()
        asyncio.run(_serve(app, args.port))


if __name__ == "__main__":
    main()
