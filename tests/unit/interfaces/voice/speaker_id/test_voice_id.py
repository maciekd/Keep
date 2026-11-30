"""Voice id's switch and the one way to the speaker models: off, nothing is loaded and nobody is
asked; on, the models are loaded once — at start only while there is a voice to recognise. No
test here builds a real SpeakerIdentifier: `create_instance` is always a fake."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from interfaces.voice.speaker_id import VoiceId
from interfaces.voice.speaker_id.SpeakerIdentifier import SpeakerIdentifier


@pytest.fixture
def section(monkeypatch):
    """The `voice_id` section of config.yaml as the test sets it; absent until it does."""
    held = {}
    manager = SimpleNamespace(get=lambda key, default=None: held.get(key, default))
    monkeypatch.setattr(VoiceId.ConfigManager, "get_instance", lambda: manager)
    return lambda value: held.__setitem__(VoiceId.CONFIG_KEY, value)


@pytest.fixture
def models(monkeypatch):
    """The identifier's singleton, empty, with a `create_instance` that counts instead of loading."""
    monkeypatch.setattr(SpeakerIdentifier, "_instance", None)
    created = []

    def create():
        SpeakerIdentifier._instance = Mock(name="identifier")
        created.append(SpeakerIdentifier._instance)
        return SpeakerIdentifier._instance

    monkeypatch.setattr(SpeakerIdentifier, "create_instance", create)
    return created


class InlineThread:
    """Runs the target at start(), so "in the background" is observable without a clock."""
    started = 0

    def __init__(self, target=None, **kwargs):
        self.target = target

    def start(self):
        InlineThread.started += 1
        self.target()


@pytest.fixture
def background(monkeypatch):
    InlineThread.started = 0
    monkeypatch.setattr(VoiceId.threading, "Thread", InlineThread)
    return InlineThread


@pytest.mark.unit
@pytest.mark.parametrize("value, on, discovering", [
    (None, True, True),                                     # a config that never mentions it
    ({"enabled": True}, True, True),
    ({"enabled": False}, False, False),
    ({"enabled": False, "discovery": True}, False, False),  # the discovery is a part of voice id
    ({"discovery": False}, True, False),                    # recognition without the nightly run
    ("not a section", True, True),
])
def test_voice_id_is_on_unless_the_config_turns_it_off__a_contract_with_config_yaml(section, value, on, discovering):
    if value is not None:
        section(value)
    assert VoiceId.enabled() is on
    assert VoiceId.discovery_enabled() is discovering


@pytest.mark.unit
def test_off_nobody_is_asked_and_nothing_is_loaded(section, models, background):
    section({"enabled": False})
    SpeakerIdentifier._instance = Mock(name="loaded before the switch was flipped")
    assert VoiceId.identifier() is None, "a request must not be identified while voice id is off"
    assert VoiceId.load() is None
    VoiceId.start()
    assert models == [] and background.started == 0


@pytest.mark.unit
def test_a_request_never_loads_the_models(section, models):
    assert VoiceId.identifier() is None
    assert models == []


@pytest.mark.unit
def test_load_builds_the_identifier_once(section, models):
    first = VoiceId.load()
    assert VoiceId.load() is first and VoiceId.identifier() is first
    assert len(models) == 1


@pytest.mark.unit
def test_start_loads_in_the_background_while_there_is_a_voice_to_recognise(section, models, background, monkeypatch):
    monkeypatch.setattr(SpeakerIdentifier, "has_voices", classmethod(lambda cls: True))
    VoiceId.start()
    assert background.started == 1 and len(models) == 1


@pytest.mark.unit
def test_start_loads_nothing_on_a_server_with_no_voice_enrolled(section, models, background, monkeypatch):
    monkeypatch.setattr(SpeakerIdentifier, "has_voices", classmethod(lambda cls: False))
    VoiceId.start()
    assert background.started == 0 and models == []
    assert VoiceId.identifier() is None


@pytest.mark.unit
def test_models_that_do_not_load_leave_the_server_without_an_identifier(section, background, monkeypatch):
    """The load runs on a thread of its own: its failure is logged there, not raised into the start."""
    monkeypatch.setattr(SpeakerIdentifier, "_instance", None)
    monkeypatch.setattr(SpeakerIdentifier, "has_voices", classmethod(lambda cls: True))
    monkeypatch.setattr(SpeakerIdentifier, "create_instance", Mock(side_effect=RuntimeError("no model file")))
    VoiceId.start()
    assert VoiceId.identifier() is None


@pytest.mark.unit
class TestHasVoices:
    @pytest.fixture
    def voice_id_dir(self, tmp_path, monkeypatch):
        monkeypatch.setattr(SpeakerIdentifier, "VOICE_ID_DIR", tmp_path / "voice_id")
        return tmp_path / "voice_id"

    def test_no_folder_and_an_empty_one_hold_nobody(self, voice_id_dir):
        assert not SpeakerIdentifier.has_voices()
        voice_id_dir.mkdir()
        assert not SpeakerIdentifier.has_voices()

    def test_a_folder_without_a_sample_is_nobody(self, voice_id_dir):
        (voice_id_dir / "charlotte").mkdir(parents=True)
        (voice_id_dir / "notes.wav").write_bytes(b"RIFF")     # a sample belongs to a person's folder
        assert not SpeakerIdentifier.has_voices()

    def test_an_enrolled_person_is_a_voice(self, voice_id_dir):
        (voice_id_dir / "charlotte").mkdir(parents=True)
        (voice_id_dir / "charlotte" / "good_morning.wav").write_bytes(b"RIFF")
        assert SpeakerIdentifier.has_voices()

    def test_an_unnamed_voice_the_discovery_filed_is_a_voice(self, voice_id_dir):
        folder = voice_id_dir / SpeakerIdentifier.CANDIDATES_FOLDER / "voice-kfmq"
        folder.mkdir(parents=True)
        (folder / "what_s_for_dinner.wav").write_bytes(b"RIFF")
        assert SpeakerIdentifier.has_voices()
