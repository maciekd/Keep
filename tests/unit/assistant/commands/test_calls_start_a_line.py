"""A call runs where it starts a line or follows another call; inside a sentence it is the reply's text.

The cases are the shapes the production server's replies held between June and November 2026
(with the cast's names): the calls that were meant, and the mentions that ran.
"""
from unittest.mock import Mock

import pytest

from assistant.commands.CommandParser import CommandParser
from assistant.commands.CommandProcessor import CommandProcessor
from assistant.commands.formats.InvokeFormat import InvokeFormat, render_call
from assistant.commands.formats.KeepFormat import KeepFormat
from assistant.commands.formats.RescueFormat import RescueFormat
from assistant.commands.StoredReplyReader import StoredReplyReader

NAMES = ["turn_on", "turn_off", "dim", "play", "sonos_enqueue_and_play", "stop", "remember", "restart_server",
         "hue_pair", "try_pull_request", "pr_feedback", "load_toolkit", "find_phone", "save_watch"]

LAMP = 'turn_on("Kitchen lamp")'
RUNS = [("turn_on", ["Kitchen lamp"])]
# Longer than the parser keeps of a line: it goes on with the line's two ends.
LONG = "The hall has been lit since the early evening and nobody has been in there for hours as far as the sensors can tell"

MEANT = {
    "first thing in the reply": LAMP,
    "on a line of its own after prose": f"On it.\n{LAMP}\nDone.",
    "indented": f"On it.\n   {LAMP}",
    "wrapped in backticks": f"`{LAMP}`",
    "wrapped in a code tag": f"On it.\n<code>{LAMP}</code>",
    "with the answer after it on the line": f"{LAMP} The lamp is on.",
    "after a thinking block": f"<thinking>The lamp.\nYes.</thinking>{LAMP}",
    "behind a line break tag, the reply's whole text": f"<br>{LAMP}",
    "behind a line break tag after prose": f"On it.<br>{LAMP}",
    "behind a self-closing line break tag": f"On it.<BR />{LAMP}",
    "in a paragraph of its own": f"<p>On it.</p><p>{LAMP}</p>",
    "behind a line break tag after a sentence in bold": f"**On it.**<br/>{LAMP}",
    "behind a line break tag on the line under a list": f"- The hall is lit.\nOn it.<br>{LAMP}",
    "behind two line break tags": f"On it.<br><br>{LAMP}",
    "behind a line break tag after a long sentence that ended": f"{LONG}.<br>{LAMP}",
}

MENTIONED = {
    "after words on its line": f"Want me to run {LAMP} now?",
    "in a code span inside a sentence": f"I wrote `{LAMP}` in my last message.",
    "in a code tag inside a sentence": f"I can <code>{LAMP}</code> for you.",
    "behind a dash": f"- {LAMP} — fails",
    "behind a bullet": f"• `{LAMP}` worked",
    "behind a number": f"1. {LAMP} finds the lamp",
    "in a table row": f"| 20:50 | {LAMP} | ok |",
    "behind a quote mark": f"> {LAMP}",
    "in bold inside a sentence": f"Say the word and I <b>{LAMP}</b> for you.",
    "behind a line break tag and words": f"On it.<br>Shall I {LAMP} now?",
    "behind a line break tag in a table cell": f"| 20:50 | on<br>{LAMP} | ok |",
    "behind a line break tag in a table row without its first bar": f"20:50 | on.<br>{LAMP} | ok",
    "behind a line break tag in a list item": f"- Try this.<br>{LAMP}",
    "behind a line break tag in a numbered item": f"1. The lamp.<br>{LAMP}",
    "behind a line break tag in a quote": f"> Marcus wrote this.<br>{LAMP}",
    "behind a line break tag inside a sentence": f"The docs say<br>{LAMP} turns it on.",
    "in a paragraph tag inside a sentence": f"The docs say <p>{LAMP}</p> turns it on.",
    "behind two line break tags in a list item": f"- Try this.<br><br>{LAMP}",
    "behind a line break tag after a long line that did not end": f"{LONG}<br>{LAMP}",
    "behind a line break tag in a long list item": f"- {LONG}.<br>{LAMP}",
    "behind a line break tag in a long table row whose one bar is in its middle": f"{LONG[:50]} | {LONG[50:]}.<br>{LAMP}",
}


@pytest.fixture
def parser():
    return CommandParser(list(NAMES))


class TestWhereACallStands:
    @pytest.mark.parametrize("reply", MEANT.values(), ids=MEANT.keys())
    def test_a_call_that_starts_its_line_is_read(self, parser, reply):
        assert parser.extract_all_commands(reply) == RUNS
        assert parser.calls_in_prose(reply) == []

    @pytest.mark.parametrize("reply", MENTIONED.values(), ids=MENTIONED.keys())
    def test_a_call_inside_a_sentence_is_not_read(self, parser, reply):
        assert parser.extract_all_commands(reply) == []
        assert parser.calls_in_prose(reply) == RUNS

    def test_calls_that_follow_one_another_on_a_line_are_all_read(self, parser):
        both = [("turn_on", ["Hall"]), ("turn_off", ["Porch"])]
        assert parser.extract_all_commands('turn_on("Hall") turn_off("Porch")') == both
        assert parser.extract_all_commands('`turn_on("Hall")``turn_off("Porch")`The hall is lit.') == both

    def test_words_between_two_calls_on_a_line_end_the_run(self, parser):
        reply = 'turn_on("Hall") and then turn_off("Porch")'
        assert parser.extract_all_commands(reply) == [("turn_on", ["Hall"])]
        assert parser.calls_in_prose(reply) == [("turn_off", ["Porch"])]

    def test_every_call_of_a_sentence_is_a_mention_and_the_next_line_starts_fresh(self, parser):
        reply = 'You can run try_pull_request(72) and post with pr_feedback(72, "works").\nhue_pair()'
        assert parser.extract_all_commands(reply) == [("hue_pair", [])]
        assert parser.calls_in_prose(reply) == [("try_pull_request", ["72"]), ("pr_feedback", ["72", "works"])]

    def test_a_call_inside_the_value_of_a_call_that_runs_is_its_value(self, parser):
        reply = 'save_watch("lamps", """Each evening:\nturn_on("Hall")\nthen run hue_pair() once""")'
        calls = parser.extract_all_commands(reply)
        assert [name for name, _ in calls] == ["save_watch"]
        assert parser.calls_in_prose(reply) == []

    def test_a_call_never_closed_inside_a_sentence_takes_no_later_call_with_it(self, parser):
        reply = 'The outer hue_pair( was never closed.\nturn_on("Hall")\nDone :)'
        assert parser.extract_all_commands(reply) == [("turn_on", ["Hall"])]
        assert parser.calls_in_prose(reply) == []

    def test_a_name_inside_a_longer_word_is_no_call_and_no_mention(self, parser):
        reply = 'display("x")\nwindow.stop() and self.driver.stop()\nphone = location_find_phone("Charlotte")'
        assert parser.extract_all_commands(reply) == []
        assert parser.calls_in_prose(reply) == []

    def test_a_stray_character_glued_to_a_line_start_call_is_not_run(self, parser):
        """The one call of the five months that was meant and did not start its line."""
        assert parser.extract_all_commands('_load_toolkit("web")') == []
        assert parser.calls_in_prose('_load_toolkit("web")') == [("load_toolkit", ["web"])]

    def test_the_longer_of_two_names_that_end_alike_is_the_call(self, parser):
        calls = parser.extract_all_commands('sonos_enqueue_and_play("Kitchen", "F-2")')
        assert [name for name, _ in calls] == ["sonos_enqueue_and_play"]

    def test_a_name_added_after_the_parser_was_built_is_read(self, parser):
        assert parser.extract_all_commands('volume_up("Kitchen")') == []
        parser.possible_commands.append("volume_up")
        assert parser.extract_all_commands('volume_up("Kitchen")') == [("volume_up", ["Kitchen"])]


def dialog():
    dm = Mock()
    dm.is_killed = False
    return dm


@pytest.fixture
def processor():
    processor = CommandProcessor(test_suite_mode=True)
    processor.format = RescueFormat(KeepFormat(list(NAMES)), [InvokeFormat(list(NAMES), table={"dim": ["light_name", "dim_percentage"]})])
    processor.calls = []

    def dispatch(name, params, dm):
        processor.calls.append((name, params))
        processor.commands_dispatched += 1
    processor.invoke_command = dispatch
    yield processor
    processor.kill()


def stream(processor, reply: str, size: int, dm="a dialog") -> str:
    dm = dialog() if dm == "a dialog" else dm
    shown = [processor.process(reply[at:at + size], dm) for at in range(0, len(reply), size)]
    shown.append(processor.flush_buffer(dm))
    return "".join(text for text in shown if text)


def words(text: str) -> str:
    """The text without its spacing: how much whitespace around a call is shown depends on the chunks."""
    return "".join(text.split())


EVERY_CHUNKING = [1, 2, 3, 5, 8, 13, 1000]


@pytest.mark.parametrize("size", EVERY_CHUNKING)
class TestTheStream:
    @pytest.mark.parametrize("reply", [r for r in MEANT.values() if "<thinking>" not in r and "<code>" not in r])
    def test_a_call_that_starts_its_line_runs_and_is_not_shown(self, processor, size, reply):
        shown = stream(processor, reply, size)
        assert processor.calls == RUNS
        assert "turn_on" not in shown

    @pytest.mark.parametrize("reply", MENTIONED.values(), ids=MENTIONED.keys())
    def test_a_call_inside_a_sentence_is_shown_and_does_not_run(self, processor, size, reply):
        shown = stream(processor, reply, size)
        assert processor.calls == []
        assert words(shown) == words(reply)

    def test_a_sentence_of_mentions_then_a_real_call(self, processor, size):
        reply = 'I could run try_pull_request(72), then pr_feedback(72, "ok").\n\nturn_on("Hall")\nThe hall is lit.'
        shown = stream(processor, reply, size)
        assert processor.calls == [("turn_on", ["Hall"])]
        assert words(shown) == words(reply.replace('turn_on("Hall")', ""))

    def test_calls_that_follow_one_another_on_a_line_all_run(self, processor, size):
        shown = stream(processor, 'On it.\n  dim("Hall", 40) dim("Porch", 10)\nBoth dimmed.', size)
        assert processor.calls == [("dim", ["Hall", "40"]), ("dim", ["Porch", "10"])]
        assert words(shown) == "Onit.Bothdimmed."

    def test_a_call_after_the_answer_on_the_line_of_a_call_does_not_run(self, processor, size):
        stream(processor, 'turn_on("Hall") Done. Say the word and I run restart_server() too.', size)
        assert processor.calls == [("turn_on", ["Hall"])]

    @pytest.mark.parametrize("reply", [
        "The hall is <b>lit</b>.<br>The porch is dark.<p>Good night.</p>",
        "Is 3 < 5? A <button> says so, and <pre> is no <p",
        "The dimmer shows <b",
        "On it.<br",
        "Good night.</",
    ])
    def test_text_held_as_the_start_of_a_line_tag_is_shown_whole_and_in_order(self, processor, size, reply):
        assert stream(processor, reply, size) == reply and processor.calls == []

    def test_calls_behind_line_tags_of_their_own_all_run(self, processor, size):
        """The call in front is no sentence that ended, and still the tag behind it starts a line."""
        stream(processor, f'On it.<br>{LAMP}<br>turn_off("Porch")<br>Both done.', size)
        assert processor.calls == RUNS + [("turn_off", ["Porch"])]

    def test_a_call_behind_a_line_tag_runs_once_and_the_tags_around_it_stay(self, processor, size):
        shown = stream(processor, f"On it.<br/>`{LAMP}`<br/>Done.", size)
        assert processor.calls == RUNS
        assert words(shown) == "Onit.<br/>``<br/>Done."

    def test_a_word_that_begins_like_a_command_is_shown_whole(self, processor, size):
        reply = "I will stop here, play it safe and remember the next step."
        assert stream(processor, reply, size) == reply and processor.calls == []

    def test_a_block_of_another_syntax_still_runs_inside_a_sentence(self, processor, size):
        block = render_call("dim", [("light_name", "Hall"), ("dim_percentage", "20")])
        stream(processor, f"Dimming it: {block}", size)
        assert processor.calls == [("dim", ["Hall", "20"])]


class TestNobodyIsCalledBack:
    """A reply that mentioned a command is over when it ends: no round goes back to the model for it."""

    def test_a_mention_leaves_nothing_for_a_follow_up_round(self, processor):
        stream(processor, "Want me to run restart_server() after you have edited the file?", 7)
        assert processor.unterminated_command_report is None and processor.command_reply is None

    def test_a_call_the_reply_never_closed_is_still_reported_alone(self, processor):
        stream(processor, 'I ran hue_pair() before.\nturn_on("Hall', 1000)
        report = processor.take_unterminated_command_report()
        assert "turn_on" in report and "hue_pair" not in report

    def test_the_next_reply_through_the_processor_starts_on_a_clear_line(self, processor):
        stream(processor, "Want me to run restart_server() now?", 1000)
        processor.start_new_reply()
        stream(processor, 'turn_on("Hall")', 1000)
        assert processor.calls == [("turn_on", ["Hall"])]


class TestTheStoredTurn:
    """Whatever reads a stored reply back reads the calls the stream ran, and no others."""

    def test_the_cut_counts_the_calls_that_ran_and_not_a_mention_before_them(self):
        fmt = KeepFormat(list(NAMES))
        reply = 'I ran hue_pair() before.\nturn_on("Hall")\nturn_on("Porch")\nturn_on("Attic")\nAll lit.'
        kept = fmt.cut(reply, 2)
        assert fmt.extract_all(kept) == [("turn_on", ["Hall"]), ("turn_on", ["Porch"])]
        assert kept.startswith("I ran hue_pair() before.") and "Attic" not in kept

    def test_a_rescued_block_inside_a_sentence_is_stored_as_a_call_that_starts_its_line(self):
        names = list(NAMES)
        fmt = RescueFormat(KeepFormat(names), [InvokeFormat(names, table={"dim": ["light_name", "dim_percentage"]})])
        stored = fmt.rewritten("Dimming it: " + render_call("dim", [("light_name", "Hall"), ("dim_percentage", "20")]))
        assert "<invoke" not in stored
        assert KeepFormat(names).extract_all(stored) == [("dim", ["Hall", "20"])]

    def test_a_chat_redrawn_from_the_history_keeps_the_mention_in_the_prose(self):
        read = StoredReplyReader().read('Say the word and I run restart_server() for you.\nturn_on("Kitchen lamp")')
        assert "restart_server()" in read.prose and "turn_on" not in read.prose
        assert len(read.before) + len(read.after) == 1


ALONE = {
    "behind a dash": f"- {LAMP}",
    "behind a number": f"1. {LAMP}",
    "behind an arrow": f"→ {LAMP}",
    "in bold": f"<b>{LAMP}</b>",
    "two of them": f"- {LAMP}\n- {LAMP}",
}


class TestAReplyThatIsOnlyACallWhereNoneRuns:
    """Beside a sentence a call is a mention; a reply of the call alone was the model's next
    step, and the turn ended on it with nothing run and nothing said (issue #262)."""

    @pytest.mark.parametrize("size", EVERY_CHUNKING)
    @pytest.mark.parametrize("reply", ALONE.values(), ids=ALONE.keys())
    def test_the_model_is_told_that_nothing_ran(self, processor, size, reply):
        stream(processor, reply, size)
        assert processor.calls == []
        assert "turn_on" in processor.take_unterminated_command_report()

    BESIDE_A_WORD = {shape: reply for shape, reply in MENTIONED.items() if shape != "behind a quote mark"}

    @pytest.mark.parametrize("reply", BESIDE_A_WORD.values(), ids=BESIDE_A_WORD.keys())
    def test_a_call_beside_a_word_is_a_mention_and_nobody_is_told(self, processor, reply):
        stream(processor, reply, 7)
        assert processor.take_unterminated_command_report() is None

    def test_a_reply_that_ran_a_call_is_not_reported(self, processor):
        """A report would have the model run its command a second time."""
        stream(processor, f'turn_off("Porch")\n- {LAMP}', 7)
        assert processor.calls == [("turn_off", ["Porch"])]
        assert processor.take_unterminated_command_report() is None

    def test_a_code_sample_is_not_reported(self, processor):
        dm, raw = dialog(), f"```\n- {LAMP}\n```"
        processor.process(raw.replace("`", ""), dm)
        processor.flush_buffer(dm, raw)
        assert processor.take_unterminated_command_report() is None

    def test_the_prose_beside_the_calls_is_what_the_parser_hands_back(self, parser):
        reply = f"Want me to run {LAMP} now, or hue_pair() first?"
        assert parser.without_calls_in_prose(reply) == "Want me to run  now, or  first?"


HEADLESS = {
    "the head of the name lost": '_act("35")',
    "a stray underscore before a whole name": '_load_toolkit("web")',
    "a command that does not exist": 'switch_lamp("Kitchen lamp", "on")',
    "indented, after a line of prose": 'On it.\n  _act("35")',
    "a value over several lines": '_message("owner", """Dinner is ready.\nCome down (now).""")',
}

NO_CALL_OF_ANYTHING = {
    "a known command": LAMP,
    "a method of something": 'console.log("lamp")',
    "a word with a capital": "Done(ish)",
    "inside a sentence": 'I tried _act("35") twice.',
    "behind a bullet": '- _act("35")',
    "words after it on the line": '_act("35") did nothing',
    "no name at all": "(const lamp = 1; return lamp)",
}


class TestACallOfNoCommand:
    """A line that is a call of something that is no command: the model lost a part of the name."""

    @pytest.mark.parametrize("reply", HEADLESS.values(), ids=HEADLESS.keys())
    def test_the_line_is_found(self, parser, reply):
        (name, line), = parser.unknown_calls(reply)
        assert name not in NAMES and line.startswith(name + "(") and reply.endswith(line)

    @pytest.mark.parametrize("reply", NO_CALL_OF_ANYTHING.values(), ids=NO_CALL_OF_ANYTHING.keys())
    def test_anything_else_is_not(self, parser, reply):
        assert parser.unknown_calls(reply) == []

    @pytest.mark.parametrize("size", EVERY_CHUNKING)
    @pytest.mark.parametrize("reply", HEADLESS.values(), ids=HEADLESS.keys())
    def test_the_model_is_told_and_the_user_has_read_the_line(self, processor, size, reply):
        shown = stream(processor, reply, size)
        report = processor.take_unterminated_command_report()
        name, line = processor.format.unknown_calls(reply)[0]
        assert processor.calls == [] and words(shown) == words(reply)
        assert name in report and line[:40] in report

    def test_a_reply_that_wrote_the_call_again_right_is_not_reported(self, processor):
        """The model's own correction ran: a report on top would have it run the call twice."""
        stream(processor, '_on("Hall")\n\nOops, let me write that correctly.\n\nturn_on("Hall")', 7)
        assert processor.calls == [("turn_on", ["Hall"])]
        assert processor.take_unterminated_command_report() is None

    @pytest.mark.parametrize("raw", ['Run this:\n```python\nprint("lamp")\n```', 'Run this:\n<pre>\nprint("lamp")\n</pre>'],
                             ids=["a code fence", "a pre block"])
    def test_a_line_of_a_code_sample_is_not_reported(self, processor, raw):
        dm = dialog()
        for chunk in (raw.replace("`", ""),):   # the dialog strips the backticks before the processor
            processor.process(chunk, dm)
        processor.flush_buffer(dm, raw)
        assert processor.take_unterminated_command_report() is None

    def test_a_reply_through_no_dialog_has_nobody_to_tell(self, processor):
        stream(processor, '_act("35")', 1000, dm=None)
        assert processor.take_unterminated_command_report() is None

    def test_a_block_syntax_has_no_such_line(self):
        assert InvokeFormat(list(NAMES)).unknown_calls('_act("35")') == []
