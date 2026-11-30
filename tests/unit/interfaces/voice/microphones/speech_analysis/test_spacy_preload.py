"""The spaCy warm-up: one load however often it is asked for — a server without microphones of
its own asks on every spoken request."""
import pytest

from interfaces.voice.microphones.speech_analysis import SentenceCompletenessDetector as module


class RecordedThread:
    started = []

    def __init__(self, target=None, **kwargs):
        self.target = target

    def start(self):
        RecordedThread.started.append(self.target)


@pytest.fixture
def cold(monkeypatch):
    """The module as a fresh process has it: nothing loaded, nothing asked for."""
    RecordedThread.started = []
    monkeypatch.setattr(module, "_nlp", None)
    monkeypatch.setattr(module, "_preload_started", False)
    monkeypatch.setattr(module.threading, "Thread", RecordedThread)
    return RecordedThread.started


@pytest.mark.unit
def test_however_often_it_is_asked_spacy_is_loaded_once(cold):
    for _ in range(3):
        module.preload_spacy()
    assert cold == [module._get_nlp]


@pytest.mark.unit
def test_a_model_already_loaded_is_not_loaded_again(cold, monkeypatch):
    """A sentence judged before the warm-up was asked for loaded the model on its own."""
    monkeypatch.setattr(module, "_nlp", object())
    module.preload_spacy()
    assert cold == []
