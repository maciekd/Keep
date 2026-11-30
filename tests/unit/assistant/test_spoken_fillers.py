import pytest

from assistant.SpokenFillers import SpokenFillers

LISTS = sorted(SpokenFillers.DIR.glob("*.txt"))


def _phrases(path):
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.mark.parametrize("path", LISTS, ids=lambda p: p.stem)
def test_every_list_has_phrases_to_vary_between_and_no_two_alike(path):
    phrases = _phrases(path)

    assert len(phrases) > SpokenFillers.RECENT + 1
    assert len({p.lower() for p in phrases}) == len(phrases)


@pytest.mark.parametrize("path", LISTS, ids=lambda p: p.stem)
def test_every_phrase_trails_off(path):
    """A filler is said while something is still going on: it ends in an ellipsis, which
    the voice reads as a pause rather than a statement."""
    assert all(phrase.endswith("...") and not phrase.endswith("....") for phrase in _phrases(path))


def test_a_phrase_comes_from_the_list_of_the_request_language():
    swedish = _phrases(SpokenFillers.DIR / "sv.txt")

    assert SpokenFillers.pick("sv-SE") in swedish


def test_bokmal_reads_the_norwegian_list():
    norwegian = _phrases(SpokenFillers.DIR / "no.txt")

    assert SpokenFillers.pick("nb-NO") in norwegian


def test_no_language_is_the_configured_one():
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("common.Language.configured_language", lambda: "de-DE")
        phrase = SpokenFillers.pick(None)

    assert phrase in _phrases(SpokenFillers.DIR / "de.txt")


def test_a_language_without_a_list_gets_none():
    assert SpokenFillers.pick("fi-FI") is None


def test_a_language_that_is_no_file_name_gets_none():
    assert SpokenFillers.pick("../en") is None


def test_a_phrase_is_not_one_of_the_last_three():
    picks = [SpokenFillers.pick("en-US") for _ in range(60)]

    for i, phrase in enumerate(picks):
        assert phrase not in picks[max(0, i - SpokenFillers.RECENT):i]
