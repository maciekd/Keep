"""A reply that is nothing but a call where none runs, in the shapes a chat reply wraps it in (issue #262)."""
import pytest

from tests.unit.assistant.commands.test_calls_start_a_line import EVERY_CHUNKING, LAMP, RUNS, processor, stream  # noqa: F401

WRAPPED = {
    "under a thinking block that words the step": f"<thinking>Turn the kitchen lamp on.</thinking>- {LAMP}",
    "in a list item": f"<ul><li>{LAMP}</li></ul>",
    "in a paragraph with an attribute": f'<p class="step">{LAMP}</p>',
    "in a paragraph behind a dash": f"<p>- {LAMP}</p>",
}


@pytest.mark.parametrize("size", EVERY_CHUNKING)
@pytest.mark.parametrize("reply", WRAPPED.values(), ids=WRAPPED.keys())
def test_the_words_of_the_thinking_and_of_the_tags_are_not_the_reply_s(processor, size, reply):
    """Only what the user reads beside the call makes it a mention: a tag's name and the
    thinking above the reply are no sentence, so the turn must not end in silence."""
    stream(processor, reply, size)
    assert processor.calls == []
    assert "turn_on" in processor.take_unterminated_command_report()


def test_every_command_of_the_reply_is_named_once(processor):
    stream(processor, f'- {LAMP}\n- turn_off("Porch")\n- {LAMP}', 7)
    report = processor.take_unterminated_command_report()
    named = report.split("Received:")[0]
    assert named.count("turn_on") == 1 and named.count("turn_off") == 1


def test_a_sentence_under_the_thinking_keeps_the_call_a_mention(processor):
    stream(processor, f"<thinking>Ask first.</thinking>Shall I {LAMP} now?", 7)
    assert processor.calls == []
    assert processor.take_unterminated_command_report() is None


LINE_TAGS = {
    "a paragraph tag in capitals": f"<P>{LAMP}</P>",
    "a line break tag with a space": f"On it.<br >{LAMP}",
    "right behind a paragraph's end": f"<p>On it.</p>{LAMP}",
}


@pytest.mark.parametrize("size", EVERY_CHUNKING)
@pytest.mark.parametrize("reply", LINE_TAGS.values(), ids=LINE_TAGS.keys())
def test_a_call_behind_a_line_tag_as_a_chat_writes_it_runs_once_and_the_tag_is_shown(processor, size, reply):
    shown = stream(processor, reply, size)
    assert processor.calls == RUNS
    assert shown == reply.replace(LAMP, "")
    assert processor.take_unterminated_command_report() is None
