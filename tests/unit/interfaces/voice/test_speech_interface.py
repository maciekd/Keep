"""The speech interface — the spoken side of a request, on every server: it starts on a Mac and
on Linux alike without importing or opening anything of the server's own microphones and
speakers, loads no model at start, and plays through the server only once the voice interface
has handed it the speakers."""
import asyncio
import importlib
import sys
from unittest.mock import Mock

import pytest
from quart import Quart

from common import Platform
from interfaces.voice import SpeechInterface as module

MAC_ONLY_LIBRARIES = ("sounddevice", "mlx_whisper", "silero_vad", "lingua")
MODELS = ("torch", "torchaudio", "speechbrain", "spacy")
VOICE = "interfaces.voice"
LOCAL_HALF = (f"{VOICE}.server_audio.", f"{VOICE}.microphones.local_outposts.LocalOutpost", f"{VOICE}.VoiceInterface")


@pytest.fixture
def fresh_module(monkeypatch):
    """`interfaces.voice.SpeechInterface` imported afresh — the whole voice package with it —
    with the libraries only a Mac installs refused. The modules the rest of the suite holds are
    put back afterwards."""
    held = {name: mod for name, mod in sys.modules.items() if name == VOICE or name.startswith(VOICE + ".")}
    package_attribute = getattr(sys.modules.get("interfaces"), "voice", None)
    for name in held:
        del sys.modules[name]
    for library in MAC_ONLY_LIBRARIES:
        monkeypatch.setitem(sys.modules, library, None)     # None makes `import` raise ImportError

    try:
        yield lambda: importlib.import_module(f"{VOICE}.SpeechInterface")
    finally:
        for name in [n for n in sys.modules if n == VOICE or n.startswith(VOICE + ".")]:
            del sys.modules[name]
        sys.modules.update(held)
        if package_attribute is not None:
            sys.modules["interfaces"].voice = package_attribute


@pytest.fixture
def quiet(monkeypatch):
    """What a start hands to the assistant's classes, put back afterwards."""
    from assistant.commands.Commands import Commands
    from assistant.commands.DebugCommands import DebugCommands
    monkeypatch.setattr(Commands, "false_positive_reporter", None, raising=False)
    monkeypatch.setattr(DebugCommands, "voice_discovery", None, raising=False)
    return DebugCommands


def _started(mod, monkeypatch, app=None, testsuite=False, discovery_on=True):
    """A SpeechInterface started the way the launcher starts it, voice id, the discovery and the
    TTS engines' registration replaced by recorders."""
    voice_id = Mock(name="VoiceId")
    voice_id.discovery_enabled.return_value = discovery_on
    monkeypatch.setattr(mod, "VoiceId", voice_id)
    monkeypatch.setattr(mod, "VoiceDiscovery", Mock(name="VoiceDiscovery"))
    monkeypatch.setattr(mod.SpeechInterface, "_register_tts_integrations", staticmethod(Mock(name="tts")))
    interface = mod.SpeechInterface(running_as_testsuite=testsuite)
    assistant = Mock()
    assistant.running_handlers.return_value = []     # no request in flight
    interface.start(assistant, app or Quart("speech"))
    return interface


@pytest.mark.unit
@pytest.mark.parametrize("system", [Platform.MAC, Platform.LINUX])
def test_the_interface_starts_without_the_servers_own_audio_and_without_a_model(fresh_module, quiet, monkeypatch, system):
    """The app's voice needs no hardware of the server's: on either system the start imports
    nothing that opens an audio device and nothing as heavy as a model — spaCy and torch load
    when a spoken request or an enrolled voice first needs them."""
    monkeypatch.setattr(Platform, "current", lambda: system)
    before = set(sys.modules)
    mod = fresh_module()
    app = Quart("speech-anywhere")

    interface = _started(mod, monkeypatch, app)

    imported = set(sys.modules) - before
    assert f"{VOICE}.SpeechInterface" in imported, "the fixture must import the package afresh, or nothing below is shown"
    assert sorted(name for name in imported if name.startswith(LOCAL_HALF)) == [], \
        "the server's own audio was imported by the interface that must not need it"
    assert sorted(name for name in imported if name.split(".")[0] in MODELS) == [], "a model library was loaded at start"
    assert "playback_factory" not in interface.handler_kwargs(), "a handler would build a ServerPlayback"
    assert {"voice_factory", "turn_gate_factory", "text_stream"} <= set(interface.handler_kwargs())
    assert interface.microphone_routes is not None, "the vote and speaker id need their routes"

    async def ask(path):
        return (await app.test_client().get(path)).status_code

    assert asyncio.run(ask("/end")) == 204, "the end sound is asked for and there is none to play"
    assert asyncio.run(ask("/stream_text")) == 400, "the overlay route is there (and wants a request_id)"
    interface.stop()


@pytest.mark.unit
def test_speech_has_no_switch():
    """`interfaces.speech.enabled` is no key of config.yaml: nothing written there turns off
    what the app's voice runs on."""
    config = Mock(get=lambda key, default=None: False)
    assert module.SpeechInterface.enabled(config) is True


@pytest.mark.unit
class TestStart:
    def test_a_server_start_brings_voice_id_the_discovery_and_the_tts_engines(self, quiet, monkeypatch):
        interface = _started(module, monkeypatch)
        module.VoiceId.start.assert_called_once()
        interface.voice_discovery.start.assert_called_once()
        assert quiet.voice_discovery is interface.voice_discovery.run, "//voice_discover runs the interface's discovery"
        module.SpeechInterface._register_tts_integrations.assert_called_once()

    def test_with_the_discovery_off_there_is_no_run_to_ask_for(self, quiet, monkeypatch):
        """//voice_discover answers that the discovery is off instead of running one by hand."""
        _started(module, monkeypatch, discovery_on=False)
        assert quiet.voice_discovery is None

    def test_the_testsuite_gets_the_routes_and_nothing_that_loads_or_calls_out(self, quiet, monkeypatch):
        interface = _started(module, monkeypatch, testsuite=True)
        module.VoiceId.start.assert_not_called()
        module.SpeechInterface._register_tts_integrations.assert_not_called()
        assert interface.voice_discovery is None and quiet.voice_discovery is None
        assert interface.microphone_routes is not None

    def test_in_the_testsuite_no_turn_is_told_its_speaker_was_not_recognised(self, quiet, monkeypatch):
        """The suite's servers run no voice id whatever the config says, so their routes are
        told it is off: a spoken test turn carries no note about its speaker."""
        from assistant.AssistantRequest import RequestContext
        from assistant.RequestProcessor import RequestData
        import interfaces.voice.microphones.routes as routes_module
        monkeypatch.setattr(routes_module, "preload_spacy", Mock())
        suite = _started(module, monkeypatch, testsuite=True)
        assert suite.microphone_routes.deps.voice_id_enabled() is False
        ctx = RequestContext()
        request = RequestData("GET", "/stream", {"query": "who am I", "confidence": "0.9"}, {"User-Agent": "okhttp/4"})
        assert suite.microphone_routes.accept_transcription(request, ctx) is None
        assert ctx.note is None

    def test_a_servers_routes_say_an_unidentified_speaker_is_unknown(self, quiet, monkeypatch):
        """End to end over the started interface: no identifier is loaded (voice id's start is
        a recorder here), and a spoken turn still carries the note."""
        from assistant.AssistantRequest import RequestContext
        from assistant.RequestProcessor import RequestData
        import interfaces.voice.microphones.routes as routes_module
        monkeypatch.setattr(routes_module, "preload_spacy", Mock())
        interface = _started(module, monkeypatch)
        interface.microphone_routes.deps.voice_id_enabled = lambda: True
        interface.microphone_routes.deps.speaker_identifier = lambda: None
        ctx = RequestContext()
        request = RequestData("GET", "/stream", {"query": "who am I", "confidence": "0.9"}, {"User-Agent": "Keep/1 CFNetwork/1490"})
        assert interface.microphone_routes.accept_transcription(request, ctx) is None
        assert ctx.note and ctx.user is None

    def test_the_false_positive_reporter_is_installed(self, quiet, monkeypatch):
        """The phones' gibberish is reported like the microphones': Commands gets the reporter
        whether or not the server listens itself."""
        from assistant.commands.Commands import Commands
        _started(module, monkeypatch)
        assert callable(Commands.false_positive_reporter)

    def test_stop_ends_the_discovery_and_takes_its_run_back(self, quiet, monkeypatch):
        interface = _started(module, monkeypatch)
        interface.stop()
        interface.voice_discovery.stop.assert_called_once()
        assert quiet.voice_discovery is None

    def test_stop_without_a_discovery_is_quiet(self, quiet, monkeypatch):
        _started(module, monkeypatch, testsuite=True).stop()


@pytest.mark.unit
class TestServerAudio:
    def test_the_speakers_the_voice_interface_hands_over_reach_the_handlers_and_the_routes(self, quiet, monkeypatch):
        app = Quart("speech-with-speakers")
        interface = _started(module, monkeypatch, app)
        playback_factory, end_sound, volume = Mock(), Mock(), Mock()

        interface.attach_server_audio(playback_factory, end_sound, volume)

        assert interface.handler_kwargs()["playback_factory"] is playback_factory
        assert interface.microphone_routes.deps.volume_controller is volume

        async def end():
            return (await app.test_client().get("/end")).status_code

        assert asyncio.run(end()) == 204
        end_sound.playsound_end.assert_called_once()

    def test_every_handler_gets_a_turn_gate_over_the_one_analyzer(self, quiet, monkeypatch):
        """The routes arm the gates through the analyzer they vote on: a gate over another
        analyzer would never see a Scribe verdict."""
        interface = _started(module, monkeypatch)
        gate = interface.handler_kwargs()["turn_gate_factory"](lambda: False, lambda: "")
        assert gate.speech_analyzer is interface.speech_analyzer
        assert interface.microphone_routes.deps.speech_analyzer is interface.speech_analyzer


@pytest.mark.unit
def test_every_engine_a_reply_can_speak_through_is_listed_by_the_monitor_and_none_is_built_while_off(monkeypatch):
    """`/voice_ready` names an engine for the owner to ask Keep about: `list_integrations` must
    hold it under that name, and listing an engine that is off constructs nothing."""
    from assistant.integration.Integration import IntegrationState
    from assistant.integration.IntegrationMonitor import IntegrationMonitor
    from interfaces.voice.tts.VoiceFactory import ENGINES
    monkeypatch.setattr(IntegrationMonitor, "_instance", None)
    monitor = IntegrationMonitor.get_instance()
    built = []
    for cls in ENGINES:
        monkeypatch.setattr(cls, "enabled", classmethod(lambda cls, config: False))
        monkeypatch.setattr(cls, "get_instance", classmethod(lambda cls: built.append(cls)))

    module.SpeechInterface._register_tts_integrations()

    listed = {status["name"]: status["state"] for status in monitor.get_all_statuses()}
    assert listed == {cls.config_name(): IntegrationState.DISABLED.value for cls in ENGINES}
    assert built == []
