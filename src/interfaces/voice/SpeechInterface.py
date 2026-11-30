"""The spoken side of a request, on every server: what the Keep app's voice needs.

The app transcribes on the phone and sends text to `/stream`; the server's part is the reply as
speech (TTS — a request speaks through the first enabled and configured engine, and is answered
as text while there is none), the timing of its first sound, the vote between transcriptions,
the `/stream_text` overlay and who is speaking (`speaker_id/VoiceId`, `voice_id.enabled`). It
has no switch and opens no audio device: nothing here imports a library that does, and the
models it uses — spaCy, torch — load when a spoken request or an enrolled voice first needs
them, so a server nobody speaks to pays an import.

The server's own microphones and speakers are the voice interface's (`VoiceInterface`,
`interfaces.voice.enabled`), which starts after this one and hands it what only a server with
speakers has (`attach_server_audio`)."""
from common.ConfigManager import config
from common.logging import info, trace
from interfaces.Interface import Interface
from interfaces.voice.ios.TextStreamRegistry import TextStreamRegistry
from interfaces.voice.microphones.FalsePositiveFlood import report_false_positive_flood
from interfaces.voice.microphones.speech_analysis.SpeechAnalyzer import SpeechAnalyzer
from interfaces.voice.speaker_id import VoiceId
from interfaces.voice.speaker_id.VoiceDiscovery import VoiceDiscovery
from interfaces.voice.tts.VoiceFactory import create_voice
from interfaces.voice.VoiceTurnGate import VoiceTurnGate


class SpeechInterface(Interface):
    """Speaks a reply to whoever asked by voice: TTS, the turn's timing, the vote and voice id."""

    name = "speech"

    def __init__(self, running_as_testsuite: bool = False):
        self.running_as_testsuite = running_as_testsuite
        self.speech_analyzer = SpeechAnalyzer(running_as_testsuite)
        self.text_stream = TextStreamRegistry.get_instance()
        self.microphone_routes = None
        self.voice_discovery = None
        self.playback_factory = None    # the server's speakers, while the voice interface runs

    @classmethod
    def enabled(cls, config) -> bool:
        return True

    # --- RequestProcessor wiring ------------------------------------------------------

    def turn_gate_factory(self, is_killed, kill_reason) -> VoiceTurnGate:
        """Per-handler reply-timing gate; the only place VoiceTurnGate is constructed."""
        return VoiceTurnGate(self.speech_analyzer, is_killed, kill_reason)

    def handler_kwargs(self) -> dict:
        """The RequestProcessor constructor arguments: without the voice interface no playback
        factory, so a handler has no server speakers to play through."""
        kwargs = dict(voice_factory=create_voice, turn_gate_factory=self.turn_gate_factory,
                      text_stream=self.text_stream)
        if self.playback_factory is not None:
            kwargs["playback_factory"] = self.playback_factory
        return kwargs

    def attach_server_audio(self, playback_factory, play_sound, volume_controller) -> None:
        """The voice interface's part: the playback every handler built from now on plays
        through, the end sound and the volume the wake-word line reports."""
        self.playback_factory = playback_factory
        self.microphone_routes.deps.play_sound = play_sound
        self.microphone_routes.deps.volume_controller = volume_controller
        info("Speech: replies can play through the server's speakers (the voice interface is on).")

    # --- lifecycle --------------------------------------------------------------------

    def start(self, assistant, app) -> None:
        from assistant.commands.Commands import Commands
        from assistant.commands.DebugCommands import DebugCommands
        from common.Language import configured_languages
        from interfaces.voice.ios.routes import register as register_ios_routes
        from interfaces.voice.microphones.routes import MicrophoneDeps, register as register_microphone_routes

        Commands.false_positive_reporter = report_false_positive_flood
        if self.running_as_testsuite:
            info("Speech interface in testsuite mode: no voice id and no TTS monitoring.")
        else:
            VoiceId.start()
            self.voice_discovery = VoiceDiscovery()
            self.voice_discovery.start()
            if VoiceId.discovery_enabled():
                DebugCommands.voice_discovery = self.voice_discovery.run
            else:
                trace("Speech: no //voice_discover, the discovery is off")
            self._register_tts_integrations()

        deps = MicrophoneDeps(
            running_handlers=assistant.running_handlers,
            speech_analyzer=self.speech_analyzer,
            wake_word=config.get('wake_word', 'Michelle'),
            configured_languages=configured_languages,
        )
        if self.running_as_testsuite:
            deps.voice_id_enabled = lambda: False    # no voice id there, so no turn says who was not recognised
        self.microphone_routes = register_microphone_routes(app, deps)
        register_ios_routes(app, self.text_stream)
        info("Speech interface started.")

    @staticmethod
    def _register_tts_integrations():
        """Every TTS engine goes through the monitor like any other integration: by class,
        so `enabled_integrations` decides which are built (ElevenLabs by default on cloud AI, Supertonic on local AI),
        `list_integrations` shows the rest as disabled and `restart_integration` can rebuild
        one. The singleton is the health probe; VoiceFactory builds its own instances."""
        from assistant.integration.IntegrationMonitor import IntegrationMonitor
        from interfaces.voice.tts.VoiceFactory import ENGINES

        monitor = IntegrationMonitor.get_instance()
        for cls in ENGINES:
            monitor.register_class(cls)
        info(f"TTS engines registered with the integration monitor: {', '.join(c.config_name() for c in ENGINES)}")

    def stop(self) -> None:
        if self.voice_discovery is None:
            trace("Speech: no voice discovery to stop")
            return
        from assistant.commands.DebugCommands import DebugCommands
        self.voice_discovery.stop()
        DebugCommands.voice_discovery = None
