"""The Qwen4 format: the `<function=…>` invoke, and the JSON and opener-less bodies Qwen4 writes in its place."""
import json

import pytest

from assistant.commands.CommandProcessor import CommandProcessor
from assistant.commands.formats.KeepFormat import KeepFormat
from assistant.commands.formats.Qwen4Format import Qwen4Format
from assistant.commands.formats.QwenFormat import CLOSE, OPEN, QwenFormat, render_call
from assistant.commands.formats.RescueFormat import RescueFormat

NAMES = ["turn_on", "dim", "load_toolkit", "restart_server", "remember"]
TABLE = {"turn_on": ["light_name"], "dim": ["light_name", "dim_percentage"], "load_toolkit": ["name"],
         "restart_server": [], "remember": ["text"]}
VARIADIC = {"load_toolkit"}


@pytest.fixture
def fmt():
    return Qwen4Format(NAMES, table=TABLE, variadic=VARIADIC)


def body(text) -> str:
    return f"{OPEN}\n{text if isinstance(text, str) else json.dumps(text)}\n{CLOSE}"


class TestTheNativeInvoke:
    def test_reads_what_the_qwen_format_reads(self, fmt):
        block = render_call("dim", [("dim_percentage", "40"), ("light_name", "Kitchen lamp")])
        assert fmt.extract(block)[0][:2] == ("dim", ["Kitchen lamp", "40"])
        assert fmt.rewritten(block) == block

    def test_a_json_object_under_an_undeclared_parameters_parameter_is_the_arguments(self, fmt):
        assert fmt.extract(render_call("restart_server", [("parameters", "{}")]))[0][:2] == ("restart_server", [])
        assert fmt.extract(render_call("dim", [("arguments", '{"dim_percentage": 40, "light_name": "Lamp"}')]))[0][:2] \
            == ("dim", ["Lamp", "40"])

    def test_a_declared_parameter_called_arguments_is_left_alone(self):
        fmt = Qwen4Format(["run"], table={"run": ["arguments"]}, variadic=set())
        assert fmt.extract(render_call("run", [("arguments", '{"a": 1}')]))[0][1] == ['{"a": 1}']

    @pytest.mark.parametrize("value", ["the porch lamp flickers", "[1, 2]", '"Kitchen lamp"', '{"text": '],
                             ids=["words", "a JSON list", "a JSON string", "an object cut short"])
    def test_a_lone_parameters_parameter_that_holds_no_json_object_is_the_value_the_model_wrote(self, fmt, value):
        """Only an object is a set of arguments: anything else under the name is a value, and the call runs with it."""
        assert fmt.extract(render_call("remember", [("parameters", value)]))[0][:2] == ("remember", [value])

    def test_a_parameters_parameter_beside_another_is_not_opened(self, fmt):
        block = render_call("dim", [("light_name", "Lamp"), ("parameters", '{"dim_percentage": 40}')])
        assert fmt.extract(block)[0][1][0] == "Lamp"
        assert "40" not in fmt.extract(block)[0][1]


class TestAJsonBody:
    @pytest.mark.parametrize("call", [
        {"name": "dim", "arguments": {"light_name": "Lamp", "dim_percentage": 40}},
        {"name": "dim", "parameters": {"dim_percentage": 40, "light_name": "Lamp"}},
        {"type": "function", "function": {"name": "dim", "arguments": {"light_name": "Lamp", "dim_percentage": 40}}},
        {"type": "function", "function": {"name": "dim", "parameters": {"light_name": "Lamp", "dim_percentage": 40}}},
        {"name": "dim", "arguments": '{"light_name": "Lamp", "dim_percentage": 40}'},
        {"name": "dim", "light_name": "Lamp", "dim_percentage": 40},
        {"type": "function", "function": "dim", "light_name": "Lamp", "dim_percentage": 40},
        [{"name": "dim", "parameters": {"light_name": "Lamp", "dim_percentage": 40}, "id": "call_1", "type": "function"}],
    ])
    def test_every_shape_runs_the_call_in_the_declared_order(self, fmt, call):
        assert fmt.extract(body(call))[0] == ("dim", ["Lamp", "40"], "Lamp, 40")

    def test_the_keys_of_an_echoed_schema_are_no_arguments(self, fmt):
        echoed = {"type": "function", "function": {"name": "turn_on", "parameters": {
            "light_name": "Lamp", "type": "object", "required": ["light_name"], "properties": {}}}}
        assert fmt.extract(body(echoed))[0][:2] == ("turn_on", ["Lamp"])

    def test_several_objects_are_several_calls_and_the_text_after_the_block_stays(self, fmt):
        text = body('{"name": "turn_on", "arguments": {"light_name": "Lamp"}}\n{"name": "restart_server", "arguments": {}}') + " Done."
        assert fmt.extract_all(text) == [("turn_on", ["Lamp"]), ("restart_server", [])]
        first, rest = fmt.extract(text)
        assert first[0] == "turn_on" and fmt.extract(rest)[0][0] == "restart_server" and rest.endswith(" Done.")

    def test_a_variadic_list_is_split(self, fmt):
        assert fmt.extract(body({"name": "load_toolkit", "arguments": {"name": ["email", "web"]}}))[0][1] == ["email", "web"]

    @pytest.mark.parametrize("text", ["nonsense", '{"arguments": {"light_name": "Lamp"}}', '{"name": "dim", "arguments": {'])
    def test_a_body_that_names_no_call_is_a_block_without_one(self, fmt, text):
        call, rest = fmt.extract(body(text) + "tail")
        assert call is None and rest == "tail"

    def test_the_qwen_format_itself_reads_none_of_it(self):
        qwen = QwenFormat(NAMES, table=TABLE, variadic=VARIADIC)
        assert qwen.extract(body({"name": "turn_on", "arguments": {"light_name": "Lamp"}}))[0] is None

    def test_a_declared_parameter_named_like_a_schema_key_is_an_argument(self):
        """`id` and `type` are dropped as the echo of a tool call or a schema — unless the command takes them."""
        fmt = Qwen4Format(["pr_feedback", "turn_on"], table={"pr_feedback": ["id", "type"], "turn_on": ["light_name"]}, variadic=set())
        assert fmt.extract(body({"name": "pr_feedback", "arguments": {"id": 72, "type": "works"}}))[0][1] == ["72", "works"]
        assert fmt.extract(body({"name": "turn_on", "arguments": {"light_name": "Lamp", "id": "call_1", "type": "object"}}))[0][1] == ["Lamp"]

    @pytest.mark.xfail(strict=True, reason="_json_call reads `\"arguments\": null` as no wrapper at all, so the key itself "
                                           "becomes an argument and the command is called with the text 'null'")
    def test_null_arguments_are_no_arguments(self, fmt):
        assert fmt.extract(body({"name": "restart_server", "arguments": None}))[0][:2] == ("restart_server", [])

    def test_an_invoke_quoted_in_an_argument_is_that_arguments_text(self, fmt):
        quoting = "the syntax is <function=restart_server></function>"
        block = body({"name": "remember", "arguments": {"text": quoting}})
        assert fmt.extract_all(block) == [("remember", [quoting])]
        stored = RescueFormat(KeepFormat(NAMES), [fmt]).rewritten(block)
        assert KeepFormat(NAMES).extract_all(stored) == [("remember", [quoting])]

    def test_a_whole_block_quoted_in_an_argument_is_that_arguments_text(self, fmt):
        """The closer an argument quotes closes nothing: the block ends behind its JSON."""
        quoting = "the syntax is " + render_call("restart_server", []) + ", closer and all"
        block = body({"name": "remember", "arguments": {"text": quoting}})
        reply = "Noted.\n" + block + "\nDone."
        assert fmt.extract_all(reply) == [("remember", [quoting])]
        assert fmt.call_end(block + "\nDone.") == len(block)
        assert fmt.cut(reply, 1, after_last=True) == "Noted.\n" + block
        stored = RescueFormat(KeepFormat(NAMES), [fmt]).rewritten(reply)
        assert KeepFormat(NAMES).extract_all(stored) == [("remember", [quoting])] and stored.endswith("\nDone.")

    @pytest.mark.parametrize("text", [
        '{"note": "<function=restart_server>\\n</function>"}',
        '{"name": "remember", "arguments": {"text": "<function=restart_server>\\n</function>"}',
        '[{"name": "remember", "arguments": {"text": "<function=restart_server>\\n</function>"',
    ])
    def test_a_json_body_that_is_no_call_runs_no_invoke_it_quotes(self, fmt, text):
        call, rest = fmt.extract(body(text) + "tail")
        assert call is None and rest == "tail"
        assert fmt.extract_all(body(text)) == [] and fmt.rewritten(body(text)) == body(text)

    def test_a_cut_list_of_calls_keeps_the_ones_that_ran(self, fmt):
        lamps = [{"name": "turn_on", "arguments": {"light_name": name}} for name in ("Hall", "Porch", "Attic")]
        for reply in ("On it.\n" + body(lamps) + "\nDone.", "On it.\n" + OPEN + "\n" + json.dumps(lamps)):
            for count in (1, 2):
                for cutter in (fmt, RescueFormat(KeepFormat(NAMES), [fmt])):
                    kept = cutter.cut(reply, count)
                    assert fmt.extract_all(kept) == [("turn_on", [name]) for name in ("Hall", "Porch", "Attic")[:count]]
                    assert kept.startswith("On it.\n") and "Done." not in kept
            assert fmt.cut(reply, 3) == reply

    def test_a_stream_that_ends_inside_a_json_call_names_its_command(self, fmt):
        assert fmt.unterminated(f'{OPEN}\n{{"name": "dim", "argu') == "dim"


class TestALostOpener:
    def test_a_command_name_in_front_of_the_parameters_is_the_call(self, fmt):
        assert fmt.extract(f"{OPEN}load_toolkit>\n<parameter=name>\n[\"email\"]\n</parameter>\n</function>\n{CLOSE}")[0][:2] \
            == ("load_toolkit", ["email"])

    def test_a_name_that_is_no_command_is_not(self, fmt):
        assert fmt.extract(f"{OPEN}query>\nlamps\n</query>\n{CLOSE}")[0] is None


class TestABlockTheReplyEndsIn:
    UNCLOSED = [
        f'{OPEN}\n{{"name": "turn_on", "arguments": {{"light_name": "Lamp"}}}}',
        f"{OPEN}\n<function=turn_on>\n<parameter=light_name>\nLamp\n</parameter>\n</function>\n",
        f"{OPEN}\n<function=turn_on>\n<parameter=light_name>\nLamp\n</parameter>\n</function_call>",
    ]

    @pytest.mark.parametrize("reply", UNCLOSED)
    def test_runs_once_the_stream_has_ended_and_never_while_it_may_grow(self, fmt, reply):
        assert not fmt.complete(reply, streaming=True)
        assert fmt.complete(reply) and fmt.extract(reply)[0][:2] == ("turn_on", ["Lamp"])
        assert fmt.extract_all("Sure. " + reply) == [("turn_on", ["Lamp"])]
        assert fmt.call_end(reply) == len(reply)

    @pytest.mark.parametrize("reply", UNCLOSED)
    def test_the_processor_runs_it_at_the_end_of_the_stream_and_stores_it_closed(self, fmt, reply):
        processor = CommandProcessor(test_suite_mode=True)
        processor.format = RescueFormat.wrap(fmt)
        calls = []
        processor.invoke_command = lambda name, params, dm: calls.append((name, params))
        try:
            shown = "".join(text for chunk in (reply[:20], reply[20:]) if (text := processor.process(chunk, None)))
            assert calls == []
            shown += processor.flush_buffer(None) or ""
        finally:
            processor.kill()
        assert calls == [("turn_on", ["Lamp"])] and shown.strip() == ""
        assert processor.format.rewritten(reply) == render_call("turn_on", [("light_name", "Lamp")])

    def test_prose_after_the_invoke_keeps_the_block_open(self, fmt):
        reply = f"{OPEN}\n<function=restart_server>\n</function>\nBack in a minute."
        assert not fmt.complete(reply) and fmt.unterminated(reply) == "restart_server"

    def test_a_closed_block_before_it_ends_where_it_closes(self, fmt):
        first = render_call("restart_server", [])
        assert fmt.call_end(first + "\n" + self.UNCLOSED[0]) == len(first)
        assert fmt.extract_all(first + "\n" + self.UNCLOSED[0]) == [("restart_server", []), ("turn_on", ["Lamp"])]


class TestTheStoredTurn:
    def test_a_json_block_is_stored_as_the_native_invoke_and_the_prose_around_it_kept(self, fmt):
        stored = fmt.rewritten("On it. " + body({"name": "dim", "arguments": {"light_name": "Lamp", "dim_percentage": 40}}) + " Done.")
        assert stored == "On it. " + render_call("dim", [("light_name", "Lamp"), ("dim_percentage", "40")]) + " Done."

    def test_under_the_rescue_wrapper_too(self, fmt):
        stored = RescueFormat.wrap(fmt).rewritten(body({"name": "restart_server", "arguments": {}}))
        assert stored == render_call("restart_server", [])


class TestAsARescueUnderKeepsSyntax:
    @pytest.fixture
    def processor(self, fmt):
        processor = CommandProcessor(test_suite_mode=True)
        processor.format = RescueFormat(KeepFormat(NAMES), [fmt])
        processor.calls = []
        processor.invoke_command = lambda name, params, dm: processor.calls.append((name, params))
        yield processor
        processor.kill()

    @pytest.mark.parametrize("block", [
        render_call("turn_on", [("light_name", "Lamp")]),
        body({"name": "turn_on", "arguments": {"light_name": "Lamp"}}),
    ])
    def test_a_tool_call_block_runs_and_none_of_it_is_shown(self, processor, block):
        shown = "".join(text for chunk in (block[:9], block[9:]) if (text := processor.process(chunk, None)))
        shown += processor.flush_buffer(None) or ""
        assert processor.calls == [("turn_on", ["Lamp"])] and shown.strip() == ""
        assert processor.format.rewritten(block).startswith("turn_on(") and OPEN not in processor.format.rewritten(block)

    UNCLOSED = 'On it.\n' + OPEN + '\n{"name": "turn_on", "arguments": {"light_name": "Lamp"}}'

    def test_a_block_the_reply_ends_in_runs_at_the_end_of_the_stream(self, processor):
        shown = "".join(text for at in range(0, len(self.UNCLOSED), 9) if (text := processor.process(self.UNCLOSED[at:at + 9], None)))
        assert processor.calls == []
        shown += processor.flush_buffer(None) or ""
        assert processor.calls == [("turn_on", ["Lamp"])] and shown.strip() == "On it."

    def test_a_block_the_reply_ends_in_is_stored_as_the_call_that_ran(self, processor):
        stored = processor.format.rewritten(self.UNCLOSED)
        assert KeepFormat(NAMES).extract_all(stored) == [("turn_on", ["Lamp"])] and OPEN not in stored

    def test_a_block_quoted_in_the_value_of_a_call_of_keeps_own_is_that_calls_text(self, processor):
        """A `remember` or `report_issue` describing the slip: the block it quotes, closed or not, runs nothing."""
        for quoted in (body({"name": "turn_on", "arguments": {"light_name": "Lamp"}}), self.UNCLOSED):
            reply = f'remember("""Qwen wrote {quoted}""")'
            processor.calls.clear()
            processor.process(reply, None)
            processor.flush_buffer(None)
            assert processor.calls == [("remember", [f"Qwen wrote {quoted}"])]
            assert processor.format.rewritten(reply) == reply

    @pytest.mark.parametrize("size", [1, 7, 40, 1000])
    def test_a_block_quoted_in_a_json_argument_runs_nothing_at_any_chunk_size(self, processor, size):
        """The stream holds the first closer, the quoted one, with half the JSON still to come."""
        quoting = "Qwen wrote " + render_call("restart_server", []) + " again"
        block = body({"name": "remember", "arguments": {"text": quoting}})
        shown = "".join(text for at in range(0, len(block), size) if (text := processor.process(block[at:at + size], None)))
        shown += processor.flush_buffer(None) or ""
        assert processor.calls == [("remember", [quoting])] and shown.strip() == ""

    def test_the_wrapper_puts_it_beside_keep_and_not_beside_the_qwen_formats(self):
        beside = lambda primary: {type(r) for r in RescueFormat.wrap(primary(NAMES)).rescues}
        assert Qwen4Format in beside(KeepFormat)
        assert Qwen4Format not in beside(QwenFormat) and Qwen4Format not in beside(Qwen4Format)
