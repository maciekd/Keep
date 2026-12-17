import pytest

from common import BrowseFillMask


@pytest.mark.unit
class TestSpecLabel:
    def test_a_click_is_its_index_and_a_fill_its_length(self):
        label = BrowseFillMask.spec_label("55=4111 1111 1111 1111; 56=12/29; 57; 58=737")
        assert "4111" not in label and "12/29" not in label and "737" not in label
        assert [part.split("=")[0] for part in label.split("; ")] == ["55", "56", "57", "58"]
        assert "19 chars" in label and "5 chars" in label and "3 chars" in label

    def test_a_semicolon_inside_a_value_does_not_let_the_rest_of_it_out(self):
        label = BrowseFillMask.spec_label("3=first; second half; 4")
        assert "second" not in label and label.endswith("; 4")

    def test_a_label_masked_once_stays_as_it_is(self):
        once = BrowseFillMask.spec_label("3=secret")
        assert BrowseFillMask.spec_label(once) == once


@pytest.mark.unit
class TestJoinArguments:
    @pytest.mark.parametrize("spec", ["71", "71=12/29", "4=2026-05-02; 5=4; 7", "3=query\n", ""])
    def test_one_argument_is_the_spec_as_written(self, spec):
        assert BrowseFillMask.join_arguments([spec]) == spec

    def test_no_argument_is_an_empty_spec(self):
        assert BrowseFillMask.join_arguments([]) == ""

    @pytest.mark.parametrize("value", ["12/29", "12345", "Storgatan 1, lgh 1102", "a=b; 4=c", "KEP 47L\\n"])
    def test_an_index_and_a_value_are_a_fill_of_the_whole_value(self, value):
        spec = BrowseFillMask.join_arguments(["71", value])
        assert spec.partition("=") == ("71", "=", value)

    def test_a_fill_the_parser_split_at_a_comma_gets_the_rest_of_its_value_back(self):
        spec = BrowseFillMask.join_arguments(["45=Storgatan 1", " lgh 1102", " Uppsala"])
        assert spec.startswith("45=Storgatan 1") and "lgh 1102" in spec and spec.endswith("Uppsala")

    def test_fills_written_as_separate_arguments_are_a_batch_and_each_keeps_its_own_field(self):
        spec = BrowseFillMask.join_arguments(["10=Marcus", "11=4000 0000 0000 0002", " 12 = 737"])
        assert [action.partition("=")[::2] for action in BrowseFillMask.split_batch(spec)] == [
            ("10", "Marcus"), ("11", "4000 0000 0000 0002"), ("12 ", " 737")]

    def test_a_comma_piece_between_two_fills_stays_with_the_fill_before_it(self):
        spec = BrowseFillMask.join_arguments(["45=Storgatan 1", " lgh 1102", "46=Uppsala"])
        first, second = BrowseFillMask.split_batch(spec)
        assert first.startswith("45=Storgatan 1") and first.endswith("lgh 1102")
        assert second == "46=Uppsala"

    @pytest.mark.parametrize("args", [["3=a", "4"], ["7=1", "5"], ["3=a", "4=b", " 5 "]],
                             ids=["a click behind a fill", "a decimal comma", "a click ending a batch"])
    def test_an_index_alone_behind_a_fill_is_text_or_a_click_and_is_not_guessed_at(self, args):
        assert BrowseFillMask.join_arguments(args) is None

    @pytest.mark.parametrize("args", [["45", "46", "47"], ["the pay button", "x"], ["", "x"]],
                             ids=["three indices", "no index in front", "an empty index"])
    def test_arguments_that_are_no_index_and_value_make_no_spec(self, args):
        assert BrowseFillMask.join_arguments(args) is None


@pytest.mark.unit
class TestMaskFills:
    @pytest.mark.parametrize("line", [
        'Running command: browse_act(72, 12/29)',
        'browse_act("72", "12/29")',
        "browse_act('72', '12/29'): page unchanged after the action",
        'browse_act("72", "12/29',
    ], ids=["the command line", "the reply as written", "single quotes", "cut off"])
    def test_a_fill_written_as_two_arguments_leaves_no_typed_value(self, line):
        masked = BrowseFillMask.mask_fills(line)
        assert "12/29" not in masked and "72" in masked

    @pytest.mark.parametrize("name", ["qwen", "dsml", "invoke"])
    def test_a_second_markup_parameter_is_what_is_typed_and_is_masked_whole(self, name):
        from assistant.commands.formats.CommandFormats import CommandFormats
        written = CommandFormats.BY_NAME[name].render_tool_call("browse_act", {"spec": "72", "value": "12/29"})
        assert "12/29" in written, "the format writes the value into the reply"
        masked = BrowseFillMask.mask_fills(f"Reply: {written}")
        assert "12/29" not in masked and "72" in masked

    @pytest.mark.parametrize("line", [
        'Running command: browse_act(56=12/29; 57=737)',
        'browse_act("56=12/29; 57=737")',
        "browse_act('57=737'): page unchanged after the action",
        "Exception running command browse_act(57=737): boom (TimeoutError)",
        "browse_act(57=737",
    ], ids=["the command line", "the reply as written", "the tool's label", "an error after the call", "cut off"])
    def test_no_typed_value_is_left_wherever_the_call_stands(self, line):
        masked = BrowseFillMask.mask_fills(line)
        assert "737" not in masked and "12/29" not in masked
        assert "57=" in masked

    @pytest.mark.parametrize("display", ["72, 12/29", "73=12/29", "56=12/29; 57=737", "10=Marcus, 11=12/29"],
                             ids=["two arguments", "one fill", "a batch", "fills as arguments"])
    def test_the_label_a_note_names_a_dropped_call_by_leaves_no_typed_value(self, display):
        from assistant.commands.CommandProcessor import CommandProcessor
        label = CommandProcessor._label("browse_act", display)
        masked = BrowseFillMask.mask_fills(f"Reply cut after the stop-and-wait command browse_act: the call {label} "
                                           f"written before its result existed")
        assert "12/29" not in masked and "737" not in masked and "Marcus" not in masked
        assert display.partition("=")[0].partition(",")[0] in masked

    @staticmethod
    def _logged_for(reply: str) -> str:
        """The masked info lines a real processor writes for *reply*."""
        from unittest.mock import patch
        from assistant.commands.CommandProcessor import CommandProcessor
        from assistant.commands.formats.CommandFormats import CommandFormats
        processor = CommandProcessor(test_suite_mode=True)
        processor.format = CommandFormats.BY_NAME["keep"](processor.possible_commands)
        with patch("assistant.commands.CommandProcessor.info") as info:
            try:
                processor.process(reply, None)
                processor.flush_buffer(None)
            finally:
                processor.kill()
        return BrowseFillMask.mask_fills("\n".join(call.args[0] for call in info.call_args_list))

    @pytest.mark.parametrize("call", ['browse_act("72", "12/29")', "browse_act(73=12/29)",
                                      'browse_act("10=Marcus", "11=12/29")'],
                             ids=["two arguments", "one fill", "fills as arguments"])
    def test_a_call_the_processor_found_inside_a_sentence_is_logged_without_what_it_types(self, call):
        logged = self._logged_for(f"I will then use {call} on the form.\n")
        assert "browse_act (" in logged, "the line that names the call by its label"
        assert "12/29" not in logged and "Marcus" not in logged

    @pytest.mark.parametrize("line", [
        "2 call(s) written inside a sentence — shown as text, not run: browse_act (12); browse_act (72, 12/29)",
        'Then browse_act(12) and after it browse_act("72", "12/29") to pay.',
    ], ids=["two labels", "two calls as written"])
    def test_a_two_argument_fill_behind_a_click_on_the_same_line_leaves_no_typed_value(self, line):
        assert "12/29" not in BrowseFillMask.mask_fills(line)

    @pytest.mark.parametrize("call", ['browse_act("72", "12/29', "browse_act(72, 12/29", "browse_act(72=12/29"],
                             ids=["two quoted arguments", "two arguments", "one fill"])
    def test_a_reply_cut_off_inside_a_fill_is_reported_without_what_it_types(self, call):
        from unittest.mock import patch
        from assistant.commands.CommandProcessor import CommandProcessor
        processor = CommandProcessor(test_suite_mode=True)
        try:
            with patch("assistant.commands.CommandProcessor.error") as error, \
                    patch.object(processor, "_report_not_run"):
                processor._report_unterminated_command("browse_act", call, None)
        finally:
            processor.kill()
        line = error.call_args.args[0]
        assert "12/29" in line, "the processor writes the call as the reply had it"
        masked = BrowseFillMask.mask_fills(line)
        assert "12/29" not in masked and "72" in masked

    @pytest.mark.parametrize("text", [
        "Running command: browse_act(5=first line\nsecond SECRET)",
        "Running command: browse_act(5, first line\nsecond SECRET)",
        'browse_act("5", "first line (a)\nsecond SECRET")\nlast',
        'browse_act("5=first line\nsecond SECRET',
    ], ids=["one fill", "two arguments", "quoted, a parenthesis on the first line", "cut off"])
    def test_a_value_over_several_lines_is_masked_to_its_last_line(self, text):
        masked = BrowseFillMask.mask_fills(text)
        assert "SECRET" not in masked and "first" not in masked
        assert "browse_act(" in masked and "5=" in masked

    def test_the_lines_behind_a_call_over_several_lines_stay_as_written(self):
        text = "browse_act(5=first\nsecond)\nlast (x=2)"
        assert BrowseFillMask.mask_fills(text).endswith(")\nlast (x=2)")

    def test_two_calls_in_one_sentence_are_logged_without_what_the_second_types(self):
        logged = self._logged_for("First browse_act(12) and then browse_act(72=12/29) on the form.\n")
        assert "browse_act (12)" in logged and "12/29" not in logged

    def test_a_click_named_by_its_label_is_shown_as_written(self):
        line = "Reply cut at the repeated call browse_act (12): written 2 times in a row"
        assert BrowseFillMask.mask_fills(line) == line

    def test_a_value_holding_a_parenthesis_is_masked_whole(self):
        assert "tail" not in BrowseFillMask.mask_fills("Running command: browse_act(4=pw)tail; 5)")

    def test_only_the_lines_with_a_call_change(self):
        text = "first = 1\nbrowse_act(9=hello)\nlast (x=2)"
        first, call, last = BrowseFillMask.mask_fills(text).split("\n")
        assert (first, last) == ("first = 1", "last (x=2)")
        assert "hello" not in call

    def test_a_click_is_shown_as_written(self):
        assert BrowseFillMask.mask_fills("Running command: browse_act(12)") == "Running command: browse_act(12)"

    @pytest.mark.parametrize("name", ["qwen", "dsml", "invoke"])
    def test_a_call_written_as_markup_leaves_no_typed_value_either(self, name):
        from assistant.commands.formats.CommandFormats import CommandFormats
        written = CommandFormats.BY_NAME[name].render_tool_call("browse_act", {"spec": "56=12/29; 57=737"})
        assert "737" in written, "the format writes the value into the reply"
        masked = BrowseFillMask.mask_fills(f"Reply: {written}")
        assert "737" not in masked and "12/29" not in masked

    @pytest.mark.parametrize("name", ["qwen", "dsml", "invoke"])
    def test_markup_of_another_command_and_the_text_around_the_call_stay_as_written(self, name):
        from assistant.commands.formats.CommandFormats import CommandFormats
        fmt = CommandFormats.BY_NAME[name]
        other = fmt.render_tool_call("web_search", {"query": "ferry 7=9 timetable"})
        text = f"before 1=2\n{other}\n{fmt.render_tool_call('browse_act', {'spec': '57=737'})}\nafter 3=4"
        masked = BrowseFillMask.mask_fills(text)
        assert other in masked and masked.startswith("before 1=2\n") and masked.endswith("\nafter 3=4")
        assert "737" not in masked

    def test_a_markup_value_over_several_lines_is_masked_to_its_last_line(self):
        text = '<invoke name="browse_act">\n<parameter name="spec">4=first line\nsecret second</parameter>\n</invoke>'
        assert "secret" not in BrowseFillMask.mask_fills(text)

    def test_a_markup_call_cut_off_inside_its_value_is_masked_to_the_end(self):
        assert "737" not in BrowseFillMask.mask_fills('<function=browse_act>\n<parameter=spec>\n57=737')


# The spellings of an invoke that carry the command's name in the tag itself, each read as a call
# (`InvokeFormat`): the bare name since 2026-12-16, the fused ones since 2026-10-22.
NAME_IN_THE_TAG = {
    "bare": '<invoke browse_act>\n<parameter name="spec">56=12/29; 57=737</parameter>\n</invoke>',
    "fused _": '<invoke_browse_act>\n<parameter name="spec">56=12/29; 57=737</parameter>\n</invoke_browse_act>',
    "fused -": '<invoke-browse_act>\n<parameter name="spec">56=12/29; 57=737</parameter>\n</invoke-browse_act>',
}


@pytest.mark.unit
class TestAnInvokeNamedInItsTag:
    @pytest.mark.parametrize("written", NAME_IN_THE_TAG.values(), ids=NAME_IN_THE_TAG)
    def test_the_spelling_is_a_call_that_runs(self, written):
        from assistant.commands.formats.InvokeFormat import InvokeFormat
        assert InvokeFormat(["browse_act"]).extract_all(written) == [("browse_act", ["56=12/29; 57=737"])]

    @pytest.mark.parametrize("written", NAME_IN_THE_TAG.values(), ids=NAME_IN_THE_TAG)
    def test_its_typed_values_stay_out_of_the_log(self, written):
        masked = BrowseFillMask.mask_fills(f"Reply: {written}\nDone.")
        assert "737" not in masked and "12/29" not in masked
        assert masked.endswith("Done.")

    @pytest.mark.parametrize("written", NAME_IN_THE_TAG.values(), ids=NAME_IN_THE_TAG)
    def test_a_call_after_it_is_masked_too_and_another_command_stays_as_written(self, written):
        other = '<invoke_web_search>\n<parameter name="query">ferry 7=9</parameter>\n</invoke_web_search>'
        masked = BrowseFillMask.mask_fills(f"{other}\n{written}\n{written.replace('737', '858')}")
        assert masked.startswith(other)
        assert "737" not in masked and "858" not in masked
