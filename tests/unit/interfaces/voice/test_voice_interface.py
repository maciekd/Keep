"""The voice interface — the server's own microphones and speakers: a Mac's and behind its flag,
its room registered as a post_message destination (busy for another voice turn or a reply still
speaking, never for the turn that is posting), and its speakers handed to the speech interface."""
import pytest
from unittest.mock import Mock, patch

from assistant.ChannelProfile import SOURCE_VOICE
from common import Platform
from interfaces.voice import VoiceInterface as module
from interfaces.voice.server_audio.ServerPlayback import ServerPlayback


def _interface(**attrs):
    vi = module.VoiceInterface.__new__(module.VoiceInterface)
    vi.running_as_testsuite = False
    vi.speech = Mock()
    vi.local_outpost_manager = Mock()
    vi.playback_factory = Mock()
    vi.volume_controller = None
    vi.announcer = None
    vi._room = None
    for name, value in attrs.items():
        setattr(vi, name, value)
    return vi


def _config(**keys):
    return Mock(get=lambda key, default=None: keys.get(key, default))


@pytest.mark.unit
class TestEnabled:
    FLAG = "interfaces.voice.enabled"   # a contract with config.yaml

    def test_off_unless_the_config_says_so(self, on_a_mac):
        assert module.VoiceInterface.enabled(_config()) is False
        assert module.VoiceInterface.enabled(_config(**{self.FLAG: True})) is True

    def test_a_server_that_is_not_a_mac_has_no_microphones_to_start(self, monkeypatch):
        """The flag set on Linux — an install moved from a Mac, a config written by hand —
        starts nothing instead of failing on an audio library that is not installed there."""
        monkeypatch.setattr(Platform, "current", lambda: Platform.LINUX)
        assert module.VoiceInterface.enabled(_config(**{self.FLAG: True})) is False


@pytest.mark.unit
class TestStart:
    def _started(self, monkeypatch, testsuite=False):
        monkeypatch.setattr(module, "preload_spacy", Mock())
        outposts, volume, sound = Mock(name="outposts"), Mock(name="volume"), Mock(name="end sound")
        monkeypatch.setattr("interfaces.voice.microphones.local_outposts.bootstrap.start_local_outposts",
                            lambda port, running_as_testsuite=False: None if running_as_testsuite else outposts)
        monkeypatch.setattr("interfaces.voice.server_audio.DynamicServerVolumeController."
                            "DynamicServerVolumeController.get_instance", lambda **kwargs: volume)
        monkeypatch.setattr("interfaces.voice.server_audio.PlaySound.PlaySound", lambda: sound)
        speech = Mock(name="speech")
        vi = module.VoiceInterface(8888, speech, running_as_testsuite=testsuite)
        with patch.object(module, "Announcer"), patch.object(module, "register_room", return_value="kitchen"):
            vi.start(Mock(), Mock())
        return vi, speech, outposts, volume, sound

    def test_the_speakers_are_handed_to_the_speech_interface(self, monkeypatch):
        """Speech builds every request handler: the playback factory it is handed is what lets a
        reply play through the server, and the end sound and the volume are what its routes use."""
        vi, speech, outposts, volume, sound = self._started(monkeypatch)
        speech.attach_server_audio.assert_called_once_with(vi.playback_factory, sound, volume)
        assert vi.local_outpost_manager is outposts
        volume.start.assert_called_once()
        assert vi._room == "kitchen", "with microphones in a room the speakers are a destination"
        module.preload_spacy.assert_called_once()

    def test_the_playback_mutes_the_microphones_through_the_speech_interfaces_analyzer(self, monkeypatch):
        vi, speech, *_ = self._started(monkeypatch)
        with patch("interfaces.voice.server_audio.ServerPlayback.ServerPlayback") as playback:
            is_killed = lambda: False
            vi.playback_factory(is_killed)
        playback.assert_called_once_with(vi.outpost_server, speech.speech_analyzer, is_killed)

    def test_in_the_testsuite_no_microphone_listens_and_no_volume_follows_the_room(self, monkeypatch):
        vi, speech, _, volume, _ = self._started(monkeypatch, testsuite=True)
        assert vi.local_outpost_manager is None
        volume.start.assert_not_called()
        assert vi.announcer is None and vi._room is None
        speech.attach_server_audio.assert_called_once()


@pytest.mark.unit
class TestRegisterRoom:
    def test_the_room_is_busy_for_another_voice_turn_or_a_speaking_reply_never_for_the_posting_turn(self):
        """A post_message from a phone outpost's voice turn runs inside that turn: an announcer
        waiting for every voice turn would wait for itself, so the sender is the one turn
        excepted. A reply still holding the outpost mute is speaking, and counts."""
        assistant = Mock()
        vi = _interface()
        with patch.object(module, "Announcer") as announcer_cls, \
                patch.object(module, "register_room", return_value="kitchen") as register:
            vi._register_room(assistant)
        register.assert_called_once_with(announcer_cls.return_value)
        assert vi._room == "kitchen" and vi.announcer is announcer_cls.return_value

        busy = announcer_cls.call_args.kwargs["busy"]
        sender = object()
        assistant.is_busy.side_effect = lambda source=None, except_ctx=None: (
            source == SOURCE_VOICE and except_ctx is not sender)
        with patch.object(ServerPlayback, "_active_mute_generation", 0):
            assert busy(sender) is False, "the turn posting is not the house being busy"
            assert busy(None) is True, "a voice turn of someone else is"
        assistant.is_busy.side_effect = lambda source=None, except_ctx=None: False
        with patch.object(ServerPlayback, "_active_mute_generation", 3):
            assert busy(sender) is True, "a reply still speaking holds the mute"

    @pytest.mark.parametrize("attrs", [{"running_as_testsuite": True}, {"local_outpost_manager": None}])
    def test_without_local_outposts_the_speakers_are_no_destination(self, attrs):
        vi = _interface(**attrs)
        with patch.object(module, "register_room") as register:
            vi._register_room(Mock())
        register.assert_not_called()
        assert vi.announcer is None and vi._room is None

    def test_stop_silences_the_announcer_and_drops_the_room(self):
        vi = _interface()
        with patch.object(module, "Announcer"), patch.object(module, "register_room", return_value="kitchen"):
            vi._register_room(Mock())
        with patch.object(module, "unregister_room") as unregister:
            vi.stop()
        vi.announcer.stop.assert_called_once()
        unregister.assert_called_once_with("kitchen")
        assert vi._room is None
