"""A `browse_act` call from the reply as the model wrote it to what the browser is told to do:
the parser's arguments, `Commands.run` and the batch split the browser tool reads a spec by —
each has tests of its own, and the fill that ran as a click (prod 2026-12-11) fell between them."""
from unittest.mock import Mock, patch

import pytest

from assistant.commands.CommandProcessor import CommandProcessor
from assistant.commands.Commands import Commands
from assistant.commands.formats.CommandFormats import CommandFormats
from assistant.commands.formats.RescueFormat import RescueFormat
from assistant.tools.WebAccess import WebAccess
from common import BrowseFillMask

MARKUP_FORMATS = ["qwen", "dsml", "invoke"]


@pytest.fixture(autouse=True)
def browser():
    with patch.object(WebAccess, "get_instance", return_value=Mock()) as get_instance:
        yield get_instance.return_value


@pytest.fixture
def commands():
    return Commands(Mock(command_reply=None, command_reply_contains_error=False))


def parsed(reply: str, format_name: str = "keep") -> list[tuple[str, list[str]]]:
    """The calls a processor under *format_name* reads out of *reply*."""
    processor = CommandProcessor(test_suite_mode=True)
    processor.format = RescueFormat.wrap(CommandFormats.BY_NAME[format_name](processor.possible_commands))
    calls = []
    processor.invoke_command = lambda name, params, dm: calls.append((name, params))
    try:
        processor.process(reply, None)
        processor.flush_buffer(None)
    finally:
        processor.kill()
    return calls


def actions(commands, reply: str, format_name: str = "keep") -> list[tuple[str, str | None]]:
    """What the browser does for *reply*: an (index, typed value) per action, None for a click."""
    with patch.object(commands, "background_command") as background:
        for name, params in parsed(reply, format_name):
            commands.run(name, params)
    done = []
    for call in background.call_args_list:
        for action in WebAccess._split_act_batch(call.args[1]):
            index, equals, value = action.partition("=")
            done.append((index.strip(), value.strip() if equals else None))
    return done


@pytest.mark.unit
class TestTheReplyToTheBrowser:
    @pytest.mark.parametrize("reply, expected", [
        ('browse_act("71", "08/31")\n', [("71", "08/31")]),
        ("browse_act(71, 08/31)\n", [("71", "08/31")]),
        ('browse_act("45", "Storgatan 1, lgh 1102")\n', [("45", "Storgatan 1, lgh 1102")]),
        ("browse_act(45=Storgatan 1, lgh 1102)\n", [("45", "Storgatan 1, lgh 1102")]),
        ('browse_act("45=Storgatan 1, lgh 1102")\n', [("45", "Storgatan 1, lgh 1102")]),
        ('browse_act("71")\n', [("71", None)]),
        ('browse_act("4=2026-05-02; 5=4; 7")\n', [("4", "2026-05-02"), ("5", "4"), ("7", None)]),
    ], ids=["two quoted arguments", "two bare arguments", "a comma inside the second argument",
            "an unquoted fill with a comma", "a quoted fill with a comma", "a click", "a batch"])
    def test_a_call_in_keep_syntax_does_what_it_says(self, commands, reply, expected):
        assert actions(commands, reply) == expected

    @pytest.mark.parametrize("name", MARKUP_FORMATS)
    def test_a_markup_call_with_a_value_parameter_of_its_own_is_a_fill(self, commands, name):
        """The declaration has one parameter, the spec; a second one is the model's guess."""
        reply = CommandFormats.BY_NAME[name].render_tool_call("browse_act", {"spec": "71", "value": "08/31"}) + "\n"
        assert actions(commands, reply, name) == [("71", "08/31")]

    @pytest.mark.parametrize("name", MARKUP_FORMATS)
    def test_a_markup_spec_with_a_comma_is_not_split_at_it(self, commands, name):
        reply = CommandFormats.BY_NAME[name].render_tool_call("browse_act", {"spec": "45=Storgatan 1, lgh 1102; 46"}) + "\n"
        assert actions(commands, reply, name) == [("45", "Storgatan 1, lgh 1102"), ("46", None)]

    def test_an_invoke_block_under_the_keep_format_is_a_fill_too(self, commands):
        reply = ('<invoke name="browse_act">\n<parameter name="spec">71</parameter>\n'
                 '<parameter name="value">08/31</parameter>\n</invoke>\n')
        assert actions(commands, reply) == [("71", "08/31")]

    @pytest.mark.parametrize("reply", ['browse_act("45", "46", "47")\n', 'browse_act("the pay button", "now")\n',
                                       'browse_act("10=Marcus", "11")\n', "browse_act(7=1,5)\n",
                                       "browse_act(10=Marcus, 11=4000 0000 0000 0002, 12)\n"],
                             ids=["three indices", "no index in front", "a click behind a fill",
                                  "a bare decimal comma", "a click ending fills as arguments"])
    def test_a_call_that_is_no_spec_reaches_the_page_as_nothing(self, commands, reply):
        assert actions(commands, reply) == []

    @pytest.mark.parametrize("reply", ['browse_act("10=Marcus", "11=4000 0000 0000 0002", "12=737")\n',
                                       "browse_act(10=Marcus, 11=4000 0000 0000 0002, 12=737)\n"],
                             ids=["quoted", "bare"])
    def test_fills_written_as_separate_arguments_each_reach_their_own_field(self, commands, reply):
        assert actions(commands, reply) == [("10", "Marcus"), ("11", "4000 0000 0000 0002"), ("12", "737")]

    @pytest.mark.parametrize("name", MARKUP_FORMATS)
    def test_markup_parameters_that_are_each_a_fill_reach_their_own_fields(self, commands, name):
        reply = CommandFormats.BY_NAME[name].render_tool_call(
            "browse_act", {"spec": "10=Marcus", "second": "11=4000 0000 0000 0002", "third": "12=737"}) + "\n"
        assert actions(commands, reply, name) == [("10", "Marcus"), ("11", "4000 0000 0000 0002"), ("12", "737")]

    @pytest.mark.parametrize("reply", ["browse_act(45=Storgatan 1, lgh 1102, 46=Uppsala)\n",
                                       'browse_act("45=Storgatan 1, lgh 1102", "46=Uppsala")\n'],
                             ids=["bare", "quoted"])
    def test_a_comma_in_one_fill_of_several_stays_in_its_own_field(self, commands, reply):
        assert actions(commands, reply) == [("45", "Storgatan 1, lgh 1102"), ("46", "Uppsala")]

    def test_an_argument_that_is_a_batch_goes_on_where_the_fill_before_it_ended(self, commands):
        reply = 'browse_act("10=Marcus", "11=4000 0000 0000 0002; 12")\n'
        assert actions(commands, reply) == [("10", "Marcus"), ("11", "4000 0000 0000 0002"), ("12", None)]

    @pytest.mark.xfail(strict=True, reason="join_arguments glues an index and its value into 'N=value', which the "
                       "batch split then cuts wherever '; <index>' stands in the value: the rest is clicked or "
                       "filled as an action of its own")
    @pytest.mark.parametrize("value, stray", [("Storgatan 1; 1102", "1102"), ("a=b; 4=c", "4")],
                             ids=["an address ending in a number", "a value that reads as a second fill"])
    def test_the_second_argument_is_typed_whole_and_acts_on_no_other_element(self, commands, value, stray):
        done = actions(commands, f'browse_act("45", "{value}")\n')
        assert stray not in [index for index, _ in done]
        assert done == [("45", value)]

    @pytest.mark.xfail(strict=True, reason="the parser strips the pieces of an unquoted fill it split at a comma and "
                       "join_arguments puts them back with ', ': 1,5 kg is typed as '1, 5 kg'")
    @pytest.mark.parametrize("value", ["1,5 kg", "Marcus,Charlotte"], ids=["a decimal comma", "a list without blanks"])
    def test_an_unquoted_fill_gets_back_the_comma_alone(self, commands, value):
        assert actions(commands, f"browse_act(45={value})\n") == [("45", value)]


@pytest.mark.unit
class TestTheCommandLineInTheLog:
    """`Commands.run` writes the call into the log before anything is known of it; the log's
    masker (`floxy_ai_server._launch`) is what keeps a typed value out."""

    @staticmethod
    def _logged(commands, params) -> str:
        with patch("assistant.commands.Commands.note") as note, patch.object(commands, "background_command"):
            commands.run("browse_act", params)
        return BrowseFillMask.mask_fills("\n".join(call.args[0] for call in note.call_args_list))

    @pytest.mark.parametrize("params", [
        ["72", "hunter2-Tr0ub4dor"],
        ["72", "hunter2, Tr0ub4dor"],
        ["72=hunter2", "Tr0ub4dor"],
        ["72", "73", "hunter2-Tr0ub4dor"],
        ["72=hunter2", "73=Tr0ub4dor"],
        ["72=hunter2", " lgh Tr0ub4dor", "73=Tr0ub4dor"],
        ["72=hunter2-Tr0ub4dor", "73"],
    ], ids=["an index and a value", "a comma in the value", "a fill split at its comma", "refused: three arguments",
            "fills as arguments", "a comma piece between fills", "refused: a click behind a fill"])
    def test_nothing_typed_is_in_the_line(self, commands, params):
        line = self._logged(commands, params)
        assert "browse_act(72" in line
        assert "hunter2" not in line and "Tr0ub4dor" not in line

    @pytest.mark.xfail(strict=True, reason="_TWO_ARGUMENTS_RE reads a two-argument call only behind an index: a "
                       "refused call whose first argument is a name or a batch is logged with its value, while "
                       "the same call as one argument (Password=…) is masked")
    @pytest.mark.parametrize("first", ["Password", "7; 8"], ids=["a field named instead of numbered", "a batch in front"])
    def test_the_value_of_a_call_that_was_refused_is_not_in_the_line_either(self, commands, first):
        assert "hunter2" not in self._logged(commands, [first, "hunter2-Tr0ub4dor"])

    @pytest.mark.xfail(strict=True, reason="mask_fills reads a call line by line and takes the value to end with its "
                       "first line: of a typed value holding a line break, which reaches the page whole, every "
                       "line after the first is logged in the clear")
    @pytest.mark.parametrize("params", [["4", "Hej Alice\nkoden hunter2"], ["4=Hej Alice\nkoden hunter2"],
                                        ["4=Hej Alice", "5=rad ett\nkoden hunter2"]],
                             ids=["two arguments", "one fill", "the last fill of a batch"])
    def test_the_later_lines_of_a_value_typed_over_several_are_not_in_the_line(self, commands, params):
        line = self._logged(commands, params)
        assert "browse_act(4" in line
        assert "hunter2" not in line


@pytest.mark.unit
class TestAValueOverSeveralLines:
    """A text area takes a message of several lines, and a call may write one in any syntax."""
    VALUE = "Hej Alice\nkoden 737"

    @pytest.mark.parametrize("reply", [f'browse_act("4", "{VALUE}")\n', f'browse_act("4={VALUE}")\n',
                                       f"browse_act(4={VALUE})\n"],
                             ids=["two quoted arguments", "a quoted fill", "an unquoted fill"])
    def test_a_keep_call_types_every_line_into_the_one_field(self, commands, reply):
        assert actions(commands, reply) == [("4", self.VALUE)]

    @pytest.mark.parametrize("name", MARKUP_FORMATS)
    def test_a_markup_call_types_every_line_into_the_one_field(self, commands, name):
        written = CommandFormats.BY_NAME[name].render_tool_call("browse_act", {"spec": "4", "value": self.VALUE})
        assert actions(commands, written + "\n", name) == [("4", self.VALUE)]

    def test_a_later_line_that_reads_as_an_action_is_still_text_of_the_two_argument_fill(self, commands):
        value = "rad ett\n5=rad tva"
        assert actions(commands, f'browse_act("4", "{value}")\n') == [("4", value)]


@pytest.mark.unit
class TestTheEchoOfACallInArguments:
    def test_a_secret_field_filled_through_two_arguments_shows_no_value(self, commands, browser):
        browser.get_snapshot_label.return_value = "Password"
        browser.fill_is_secret.side_effect = lambda index: index == 72
        text = commands.echo_text("browse_act", ["72", "hunter2-Tr0ub4dor"])
        assert "Password" in text and "hunter2" not in text

    def test_fills_as_arguments_are_each_shown_by_their_own_field(self, commands, browser):
        """Joined into one fill, the card number stood in the echo as text of the name field."""
        browser.get_snapshot_label.side_effect = {10: "Namn", 11: "Kortnummer", 12: "CVC"}.get
        browser.fill_is_secret.side_effect = lambda index: index in (11, 12)
        text = commands.echo_text("browse_act", ["10=Marcus", "11=4000 0000 0000 0002", "12=737"])
        assert all(word in text for word in ("Namn", "Marcus", "Kortnummer", "CVC"))
        assert "4000" not in text and "737" not in text

    def test_a_refused_call_shows_nothing_of_its_arguments(self, commands, browser):
        browser.fill_is_secret.return_value = False
        text = commands.echo_text("browse_act", ["72=hunter2-Tr0ub4dor", "73"])
        assert text and "hunter2" not in text

    def test_a_fill_split_at_its_comma_is_described_with_the_whole_value(self, commands, browser):
        browser.get_snapshot_label.return_value = "Adress"
        browser.fill_is_secret.return_value = False
        text = commands.describe("browse_act", ["45=Storgatan 1", "lgh 1102"])
        assert "Adress" in text and "Storgatan 1" in text and "lgh 1102" in text
        assert "·" not in text, "one action, not a batch"

    def test_the_enter_marker_on_the_second_argument_is_not_shown_as_typed(self, commands, browser):
        browser.get_snapshot_label.return_value = "Sök"
        browser.fill_is_secret.return_value = False
        text = commands.describe("browse_act", ["3", "ferry timetable\\n"])
        assert "'ferry timetable'" in text and "Enter" in text
