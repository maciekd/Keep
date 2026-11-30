"""The server's own voice: its microphones (the local outposts), its speakers, the volume that
follows the room's noise, the end sound — say the wake word in the room and the house answers.

Off unless `interfaces.voice.enabled: true`, and a Mac's: on any other system the interface
does not start. Everything that opens an audio device or imports a library that does
(`server_audio`, `microphones/local_outposts`: sounddevice, Whisper on MLX) is imported here and
nowhere else, so a server without the switch loads none of it.

The spoken side of a request that needs no hardware — TTS, the turn's timing, the vote, voice id,
which the Keep app's voice runs on — is the speech interface's (`SpeechInterface`), on every
server. This one starts after it and hands it the speakers."""
import asyncio

from assistant.ChannelProfile import SOURCE_VOICE
from common import Platform
from common.logging import info, trace
from interfaces.Interface import Interface
from interfaces.voice.Announcer import Announcer, register_room, unregister_room
from interfaces.voice.microphones.OutpostServer import outpost_server
from interfaces.voice.microphones.speech_analysis.SentenceCompletenessDetector import preload_spacy
from interfaces.voice.tts.VoiceFactory import create_voice

OUTPOST_TCP_PORT = 43523
LOCAL_AUDIO = "The server's own microphones and speakers"


class VoiceInterface(Interface):
    """Runs the server's own microphones and speakers: local outposts, playback, volume, the room."""

    name = "voice"
    enabled_by_default = False

    def __init__(self, port: int, speech, running_as_testsuite: bool = False):
        """*speech* is the running SpeechInterface: its analyzer is the one the playback mutes
        the microphones by, and it is handed the speakers once they are up."""
        self.port = port
        self.speech = speech
        self.running_as_testsuite = running_as_testsuite
        self.outpost_server = outpost_server
        self.play_sound = None
        self.volume_controller = None
        self.local_outpost_manager = None
        self._outpost_server_task = None
        self.announcer: Announcer | None = None
        self._room: str | None = None   # the destination name the speakers are registered under

    @classmethod
    def enabled(cls, config) -> bool:
        if not super().enabled(config):
            return False
        if not Platform.is_mac():
            info(f"Voice interface not started. {Platform.mac_only(LOCAL_AUDIO)} "
                 f"The Keep app's voice needs none of it.")
            return False
        return True

    def playback_factory(self, is_killed):
        """Per-handler server-speaker playback; the only place ServerPlayback is constructed."""
        from interfaces.voice.server_audio.ServerPlayback import ServerPlayback
        return ServerPlayback(self.outpost_server, self.speech.speech_analyzer, is_killed)

    # --- lifecycle --------------------------------------------------------------------

    def start(self, assistant, app) -> None:
        from interfaces.voice.microphones.local_outposts.bootstrap import start_local_outposts
        from interfaces.voice.server_audio.DynamicServerVolumeController import DynamicServerVolumeController
        from interfaces.voice.server_audio.PlaySound import PlaySound

        preload_spacy()
        self.play_sound = PlaySound()
        self.local_outpost_manager = start_local_outposts(self.port, self.running_as_testsuite)
        self.volume_controller = DynamicServerVolumeController.get_instance(prompt_manager=assistant.prompt_manager)
        if self.running_as_testsuite:
            info("Voice interface in testsuite mode: no microphones, no volume controller.")
        else:
            self.volume_controller.start()
        self.speech.attach_server_audio(self.playback_factory, self.play_sound, self.volume_controller)
        self._register_room(assistant)
        info("Voice interface started.")

    def _register_room(self, assistant):
        """The server speakers as a `post_message` destination, named by the outposts' location.
        Busy means a voice turn other than the one posting is being served, or a reply still
        holds the outpost mute (speaking) — not any request: a post_message from a Telegram
        turn runs inside that turn, and one from a phone outpost's voice turn inside that
        voice turn; waiting for either would wait for itself."""
        if self.running_as_testsuite or self.local_outpost_manager is None:
            trace("Voice: no local outposts, the speakers are not a destination")
            return
        from interfaces.voice.server_audio.ServerPlayback import ServerPlayback
        self.announcer = Announcer(
            self.playback_factory, create_voice,
            busy=lambda sender: (assistant.is_busy(SOURCE_VOICE, except_ctx=sender)
                                 or ServerPlayback._active_mute_generation != 0))
        self._room = register_room(self.announcer)

    async def start_async(self) -> None:
        info(f"Starting Outpost server on port {OUTPOST_TCP_PORT}...")
        self._outpost_server_task = asyncio.create_task(self.outpost_server.start())

    async def stop_async(self) -> None:
        if self.local_outpost_manager is not None:
            self.local_outpost_manager.stop()
        await self.outpost_server.stop()
        if self._outpost_server_task is not None:
            self._outpost_server_task.cancel()
        info("Voice interface stopped.")

    def stop(self) -> None:
        """Stop all audio streams before Python teardown to prevent CoreAudio callback crashes."""
        if self.announcer is not None:
            self.announcer.stop()
        unregister_room(self._room)
        self._room = None
        import sounddevice as sd
        try:
            sd.stop()
        except Exception:
            pass
        try:
            if self.volume_controller is not None:
                self.volume_controller.stop()
        except Exception:
            pass
