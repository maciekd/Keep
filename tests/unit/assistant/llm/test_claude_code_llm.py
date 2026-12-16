"""ClaudeCodeLLM over a scripted `claude -p` child: no process is started and no clock is real."""
import json
import os
import threading
import time as real_time
from collections import deque
from unittest.mock import patch

import pytest

from assistant import PlanUsage as plan_usage_module
from assistant.PlanUsage import CLAUDE_PLAN, PlanUsage
from assistant.llm import ClaudeCodeLLM as module
from assistant.llm.AbstractLLM import LLMUnavailable, take_thinking
from assistant.llm.ClaudeCodeLLM import ClaudeCodeLLM
from common import ClaudeCli
from common.RequestKilledException import RequestKilledException
from tests.unit.waiting import FAILURE_BOUND, wait_until

MARKER = ClaudeCodeLLM.CACHE_BREAKPOINT_MARKER
NOW = real_time.time()     # read once: the system files' own times are the real clock's
LATER = NOW + 3 * 3600
DAY = 24 * 3600


class Clock:
    """The modules' `time`: the real one, with a `time()` a test sets and a `sleep` that returns."""
    def __init__(self):
        self.now = NOW
        self.slept = []

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)

    def __getattr__(self, name):
        return getattr(real_time, name)


def event(kind, **fields):
    return json.dumps({"type": "stream_event", "event": {"type": kind, **fields}})


def message_start(**usage):
    return event("message_start", message={"usage": usage})


def text(chunk):
    return event("content_block_delta", delta={"type": "text_delta", "text": chunk})


def block(kind):
    return event("content_block_start", content_block={"type": kind})


def thought(chunk):
    return event("content_block_delta", delta={"type": "thinking_delta", "thinking": chunk})


BLOCK_END = event("content_block_stop")


def message_end(stop_reason="end_turn", output_tokens=4):
    return event("message_delta", delta={"stop_reason": stop_reason}, usage={"output_tokens": output_tokens})


def limits(**info):
    return json.dumps({"type": "rate_limit_event", "rate_limit_info": {"status": "allowed", **info}})


def failed(code, message):
    return json.dumps({"type": "assistant", "error": code,
                       "message": {"content": [{"type": "text", "text": message}]}})


def result(**fields):
    return json.dumps({"type": "result", "subtype": "success", "is_error": False, "num_turns": 1, **fields})


def reply(*chunks):
    return [message_start(input_tokens=2), block("text"), *[text(c) for c in chunks], BLOCK_END, message_end(),
            limits(), result()]


class FakeClaude:
    """A child that takes frames on stdin and answers from a script: a zero-turn result for
    each replayed user turn, then — once stdin is closed — the script's lines. A callable in
    the script is run when the reader reaches it."""

    def __init__(self, script, pid=4242, refuse_frame=None):
        self.pid = pid
        self.script = list(script)
        self.refuse_frame = refuse_frame
        self.frames = []
        self.lines = deque(['{"type": "system", "subtype": "init"}', "not json at all"])
        self.returncode = None
        self.closed = False
        self.stdin, self.stdout = self, self

    # stdin
    def write(self, line):
        frame = json.loads(line)
        self.frames.append(frame)
        if frame.get("shouldQuery") is False:
            refused = self.refuse_frame == len(self.frames) - 1
            self.lines.append(json.dumps({"type": "result", "num_turns": 0, "is_error": refused,
                                          "subtype": "error_during_execution" if refused else "success"}))

    def flush(self):
        pass

    def close(self):
        if not self.closed:
            self.closed = True
            self.lines.extend(self.script)

    # stdout
    def __iter__(self):
        return self

    def __next__(self):
        while self.lines and self.returncode is None:
            line = self.lines.popleft()
            if callable(line):
                line()
                continue
            return line + "\n"
        if self.returncode is None and not self.closed:
            raise AssertionError("the reader waits for output the child would not write yet")
        raise StopIteration

    # the process
    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        if self.returncode is None:
            self.returncode = 0
        return self.returncode

    def kill(self):
        self.returncode = -9


class Children:
    """What stands in for `subprocess.Popen`: one FakeClaude per start, from the scripts given."""
    def __init__(self):
        self.scripts = deque()
        self.started = []
        self.commands = []
        self.envs = []

    def will_answer(self, *script, **options):
        self.scripts.append((script, options))

    def __call__(self, command, **kwargs):
        script, options = self.scripts.popleft()
        child = FakeClaude(script, pid=4242 + len(self.started), **options)
        self.started.append(child)
        self.commands.append(command)
        self.envs.append(kwargs["env"])
        assert kwargs["start_new_session"] is True     # the kill takes the group: it must be the child's own
        return child

    def kill_group(self, pid, _signal):
        next(child for child in self.started if child.pid == pid and child.returncode is None).kill()


@pytest.fixture
def clock():
    clock = Clock()
    with patch.object(module, "time", clock), patch.object(plan_usage_module, "time", clock):
        yield clock


@pytest.fixture
def usage():
    plan = PlanUsage(route=lambda: CLAUDE_PLAN, fetchers={CLAUDE_PLAN: lambda: None})
    with patch.object(PlanUsage, "shared", return_value=plan):
        yield plan


@pytest.fixture
def children(tmp_path, clock, usage):
    children = Children()
    logged_in = ClaudeCli.AuthStatus("/opt/bin/claude", True, "pro", "m@mlab.test")
    with patch.object(module.subprocess, "Popen", children), \
            patch.object(module.os, "killpg", children.kill_group), \
            patch.object(ClaudeCli, "path", return_value="/opt/bin/claude"), \
            patch.object(ClaudeCli, "auth_status", return_value=logged_in), \
            patch.object(module, "extra_usage_allowed", return_value=False), \
            patch.object(ClaudeCodeLLM, "WORK_DIR", tmp_path / "claude_code"), \
            patch.object(ClaudeCodeLLM, "_refusals", {}), \
            patch.object(ClaudeCodeLLM, "_children", set()), \
            patch.object(ClaudeCodeLLM, "_slots", module._Slots(3, 2)), \
            patch.object(ClaudeCodeLLM, "_login_checked_at", 0.0):
        yield children


def llm(model="claude-opus-5-5", **kwargs):
    llm = ClaudeCodeLLM(model, **kwargs)
    llm.initialize()
    return llm


SYSTEM = f"The rules.{MARKER}\nThe house.\n{MARKER}It is 14:02."
HISTORY = [{"role": "system", "content": SYSTEM},
           {"role": "user", "content": "Is the garage closed?"},
           {"role": "assistant", "content": "It is."},
           {"role": "user", "content": "And the gate?"},
           {"role": "assistant", "content": "Open."},
           {"role": "user", "content": "Close it."}]


def option(command, name):
    return command[command.index(name) + 1]


def markers(frames):
    """(frame index, block index, ttl) of every cache marker in the frames."""
    return [(i, j, b["cache_control"]["ttl"]) for i, frame in enumerate(frames)
            for j, b in enumerate(frame["message"]["content"]) if "cache_control" in b]


def texts(frame):
    return [b.get("text") for b in frame["message"]["content"]]


class TestRequestLayout:
    def test_the_stable_system_prompt_is_the_file_and_the_volatile_rest_leads_the_first_turn(self, children):
        children.will_answer(*reply("Done."))
        assert llm().create_completion(HISTORY) == "Done."
        with open(option(children.commands[0], "--system-prompt-file"), encoding="utf-8") as f:
            assert f.read() == "The rules.\n\nThe house."
        frames = children.started[0].frames
        assert texts(frames[0]) == ["It is 14:02.", "Is the garage closed?"]

    def test_earlier_user_turns_are_replayed_and_only_the_last_asks(self, children):
        children.will_answer(*reply("Done."))
        llm().create_completion(HISTORY)
        frames = children.started[0].frames
        assert [f["type"] for f in frames] == ["user", "assistant", "user", "assistant", "user"]
        assert [f.get("shouldQuery") for f in frames] == [False, None, False, None, None]
        assert texts(frames[-1]) == ["Close it."]

    def test_the_one_marker_is_on_the_turn_before_the_asking_one_at_the_hour_tier(self, children):
        children.will_answer(*reply("Done."))
        llm().create_completion(HISTORY)
        assert markers(children.started[0].frames) == [(3, 0, "1h")]
        assert ClaudeCodeLLM.TTL_SWITCH not in children.envs[0]

    def test_a_follow_up_round_runs_the_whole_process_at_five_minutes(self, children):
        children.will_answer(*reply("Done."))
        llm().create_completion(HISTORY, follow_up=True)
        assert markers(children.started[0].frames) == [(3, 0, "5m")]
        assert children.envs[0][ClaudeCodeLLM.TTL_SWITCH] == "5m"

    def test_turns_no_later_request_repeats_push_the_marker_back(self, children):
        children.will_answer(*reply("Done."))
        llm().create_completion(HISTORY, volatile_tail=2)
        assert markers(children.started[0].frames) == [(2, 0, "1h")]

    def test_without_the_prompt_cache_no_marker_of_ours_is_sent(self, children):
        children.will_answer(*reply("Done."))
        llm(prompt_cache=False).create_completion(HISTORY)
        assert markers(children.started[0].frames) == []
        assert children.envs[0][ClaudeCodeLLM.TTL_SWITCH] == "5m"

    def test_a_one_off_prompt_without_markers_is_written_for_five_minutes(self, children):
        children.will_answer(*reply("Done."))
        llm().think("You curate the memory bank.", "Please do it now.")
        assert children.envs[0][ClaudeCodeLLM.TTL_SWITCH] == "5m"

    def test_a_single_question_asks_at_once_behind_the_volatile_part(self, children):
        children.will_answer(*reply("Done."))
        llm().create_completion([HISTORY[0], {"role": "user", "content": "Close it."}])
        frames = children.started[0].frames
        assert len(frames) == 1 and "shouldQuery" not in frames[0]
        assert texts(frames[0]) == ["It is 14:02.", "Close it."]
        assert markers(frames) == []

    def test_a_history_that_opens_with_a_reply_gets_the_volatile_part_as_a_turn_of_its_own(self, children):
        children.will_answer(*reply("Done."))
        llm().create_completion([HISTORY[0]] + HISTORY[2:])
        frames = children.started[0].frames
        assert texts(frames[0]) == ["It is 14:02."] and frames[0]["shouldQuery"] is False
        assert frames[1]["type"] == "assistant"

    def test_a_prompt_that_did_not_change_is_the_same_file(self, children):
        children.will_answer(*reply("One."))
        children.will_answer(*reply("Two."))
        children.will_answer(*reply("Three."))
        model = llm()
        model.create_completion(HISTORY)
        model.create_completion([{"role": "system", "content": SYSTEM + " Later."}] + HISTORY[1:])
        model.create_completion([{"role": "system", "content": "Other rules." + SYSTEM}] + HISTORY[1:])
        files = [option(command, "--system-prompt-file") for command in children.commands]
        assert files[0] == files[1] != files[2]

    def test_a_system_file_nobody_used_for_a_day_goes_when_a_new_one_is_written(self, children, tmp_path):
        children.will_answer(*reply("One."))
        children.will_answer(*reply("Two."))
        model = llm()
        model.create_completion(HISTORY)
        first = option(children.commands[0], "--system-prompt-file")
        old = NOW - ClaudeCodeLLM.SYSTEM_FILE_KEEP_SECONDS - 60
        os.utime(first, (old, old))
        model.create_completion([{"role": "system", "content": "New rules."}] + HISTORY[1:])
        assert not os.path.exists(first)
        assert os.path.exists(option(children.commands[1], "--system-prompt-file"))

    def test_the_child_runs_on_the_login_and_never_on_a_key_of_the_environment(self, children):
        children.will_answer(*reply("Done."))
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-ant-test-key", "CLAUDE_CONFIG_DIR": "/home/marcus/.claude"}):
            llm().create_completion(HISTORY)
        assert "ANTHROPIC_API_KEY" not in children.envs[0]
        assert children.envs[0]["CLAUDE_CONFIG_DIR"] == "/home/marcus/.claude"

    def test_a_request_that_ends_in_a_reply_is_refused(self, children):
        with pytest.raises(ValueError):
            llm().create_completion(HISTORY[:-1])
        assert children.started == []


class TestPromptSuite:
    """The suite's own layout (TEST_SUITE_CACHED_TAIL): every test sends the fixture history and
    the toolkit result with its own query merged behind them."""
    TOOLKITS = "result: the toolkits, the same in every test"

    def suite_history(self, query):
        return HISTORY[:-1] + [{"role": "user", "content": self.TOOLKITS + "\n\nUser: " + query}]

    def test_the_one_marker_is_on_the_toolkit_result_and_the_query_stands_behind_it(self, children):
        children.will_answer(*reply("Done."))
        with patch.object(ClaudeCodeLLM, "TEST_SUITE_CACHED_TAIL", self.TOOLKITS):
            llm().create_completion(self.suite_history("Close the gate."), volatile_tail=1)
        frames = children.started[0].frames
        assert markers(frames) == [(4, 0, "1h")]
        assert texts(frames[4]) == [self.TOOLKITS, "\n\nUser: Close the gate."]

    def test_a_later_round_keeps_the_marker_on_the_toolkit_result_the_tests_share(self, children):
        later = self.suite_history("Close the gate.") + [{"role": "assistant", "content": "close(gate)"},
                                                         {"role": "user", "content": "result: closed"}]
        children.will_answer(*reply("Done."))
        with patch.object(ClaudeCodeLLM, "TEST_SUITE_CACHED_TAIL", self.TOOLKITS):
            llm().create_completion(later, follow_up=True)
        assert markers(children.started[0].frames) == [(4, 0, "5m")]

    def test_a_request_without_the_toolkit_turn_keeps_the_history_marker(self, children):
        children.will_answer(*reply("Done."))
        with patch.object(ClaudeCodeLLM, "TEST_SUITE_CACHED_TAIL", self.TOOLKITS):
            llm().create_completion(HISTORY)
        assert markers(children.started[0].frames) == [(3, 0, "1h")]


class TestImages:
    PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 16

    def test_the_picture_stands_in_front_of_the_question(self, children):
        children.will_answer(*reply("A gate."))
        answer = llm("claude-sonnet-5-5").think("You describe pictures.", "What is this?", images=[self.PNG])
        assert answer == "A gate."
        content = children.started[0].frames[0]["message"]["content"]
        assert [b["type"] for b in content] == ["image", "text"]
        assert content[0]["source"]["media_type"] == "image/png"
        assert content[1]["text"] == "What is this?"

    def test_a_prompt_without_markers_is_written_for_five_minutes(self, children):
        children.will_answer(*reply("A gate."))
        llm("claude-haiku-5-5").think("You describe pictures.", "What is this?", images=[self.PNG])
        assert children.envs[0][ClaudeCodeLLM.TTL_SWITCH] == "5m"

    def test_background_work_gives_way_while_a_window_is_nearly_full(self, children, usage):
        usage.note_claude_event({"unifiedWindows": {"five_hour": {"utilization": 0.86, "resetsAt": LATER}}})
        with pytest.raises(LLMUnavailable) as refused:
            llm("claude-haiku-5-5").create_completion_with_images(
                [{"role": "user", "content": "What is this?"}], [self.PNG], background=True)
        assert "86%" in str(refused.value)
        assert children.started == []

    def test_a_picture_somebody_waits_for_is_described_all_the_same(self, children, usage):
        usage.note_claude_event({"unifiedWindows": {"five_hour": {"utilization": 0.86, "resetsAt": LATER}}})
        children.will_answer(*reply("A gate."))
        assert llm("claude-sonnet-5-5").create_completion_with_images(
            [{"role": "user", "content": "What is this?"}], [self.PNG]) == "A gate."


class TestStream:
    def test_text_arrives_as_it_is_written(self, children):
        children.will_answer(*reply("The gate ", "is ", "closing."))
        assert list(llm().create_streaming_completion(HISTORY)) == ["The gate ", "is ", "closing."]

    def test_the_thinking_is_handed_over_beside_a_blocking_reply_and_is_no_part_of_it(self, children):
        children.will_answer(message_start(input_tokens=2), block("thinking"), thought("The gate is open, "),
                             thought("so close it."), BLOCK_END, block("text"), text("Closing."), BLOCK_END,
                             message_end(), result())
        take_thinking()
        assert llm().create_completion(HISTORY) == "Closing."
        assert take_thinking() == "The gate is open, so close it."

    def test_usage_is_the_calls_own_and_counted_as_drawn_from_the_plan(self, children):
        children.will_answer(
            message_start(input_tokens=2, cache_creation_input_tokens=1000, cache_read_input_tokens=30000,
                          cache_creation={"ephemeral_1h_input_tokens": 1000, "ephemeral_5m_input_tokens": 0}),
            block("text"), text("Done."), BLOCK_END, message_end(output_tokens=50), result())
        model = llm()
        model.create_completion(HISTORY)
        used = model.last_usage
        assert (used.input_tokens, used.cache_write_1h, used.cache_write_5m, used.cache_read, used.output_tokens) \
            == (2, 1000, 0, 30000, 50)
        assert used.plan
        # Opus at list price: $4 in, a one-hour write twice that, $0.20 a cached read, $20 out, per million
        assert used.cost_usd == pytest.approx((2 * 4 + 1000 * 8 + 30000 * 0.2 + 50 * 20) / 1_000_000)

    def test_the_stop_reason_is_the_models(self, children):
        children.will_answer(message_start(input_tokens=2), block("text"), text("Partly"), BLOCK_END,
                             message_end("refusal"), result())
        model = llm()
        assert "".join(model.create_streaming_completion(HISTORY)) == "Partly"
        assert model.last_stop_reason == "refusal"

    def test_a_reply_cut_at_claude_codes_cap_keeps_its_text_and_says_so(self, children):
        children.will_answer(message_start(input_tokens=2), block("text"), text("Snow is"), BLOCK_END,
                             failed("max_output_tokens", "API Error: Claude's response exceeded the output token maximum."),
                             result(is_error=True))
        model = llm()
        assert model.create_completion(HISTORY) == "Snow is"
        assert model.last_stop_reason == "max_tokens"

    def test_every_call_reports_the_plans_windows(self, children, usage):
        children.will_answer(message_start(input_tokens=2), block("text"), text("Done."), BLOCK_END, message_end(),
                             limits(rateLimitType="five_hour",
                                    unifiedWindows={"five_hour": {"utilization": 0.41, "resetsAt": LATER}}),
                             result())
        llm().create_completion(HISTORY)
        window = usage.reading().windows[0]
        assert (window.label, round(window.percent)) == ("5 h", 41)


class TestFailures:
    def test_anthropic_failing_for_now_is_asked_again_before_anything_was_written(self, children, clock):
        children.will_answer(failed("overloaded", "Overloaded"), result(is_error=True))
        children.will_answer(*reply("Done."))
        assert llm().create_completion(HISTORY) == "Done."
        assert len(children.started) == 2 and clock.slept == [ClaudeCodeLLM.OVERLOADED_RETRY_DELAYS[0]]

    def test_a_request_anthropic_rejects_is_not_sent_again(self, children):
        children.will_answer(failed("unknown", "API Error: 400 messages: bad request"),
                             result(is_error=True, api_error_status=400))
        with pytest.raises(RuntimeError) as failure:
            llm().create_completion(HISTORY)
        assert "400" in str(failure.value)
        assert len(children.started) == 1

    def test_a_login_that_is_gone_says_how_to_sign_in(self, children):
        children.will_answer(failed("authentication_failed", "Not logged in"), result(is_error=True))
        with pytest.raises(LLMUnavailable) as failure:
            llm().create_completion(HISTORY)
        assert "/login" in str(failure.value)

    def test_a_child_that_dies_without_an_answer_fails_the_request(self, children):
        children.will_answer(message_start(input_tokens=2))
        with pytest.raises(RuntimeError) as failure:
            llm().create_completion(HISTORY)
        assert "exit 0" in str(failure.value)

    def test_a_history_claude_code_does_not_take_fails_the_request(self, children):
        children.will_answer(*reply("Done."), refuse_frame=2)
        with pytest.raises(RuntimeError) as failure:
            llm().create_completion(HISTORY)
        assert "frame 2" in str(failure.value)
        assert children.started[0].returncode == -9      # the child is not left running


class TestRetries:
    FAILING = (failed("overloaded", "Overloaded"), result(is_error=True))

    def test_a_failure_after_text_was_written_is_not_asked_again(self, children, clock):
        """A second child would write the reply's beginning a second time behind the first."""
        children.will_answer(message_start(input_tokens=2), block("text"), text("The gate "), *self.FAILING)
        children.will_answer(*reply("The gate is closed."))
        written = []
        with pytest.raises(RuntimeError):
            for chunk in llm().create_streaming_completion(HISTORY):
                written.append(chunk)
        assert written == ["The gate "]
        assert len(children.started) == 1 and clock.slept == []

    def test_anthropic_failing_through_every_attempt_fails_the_request_with_its_words(self, children, clock):
        delays = ClaudeCodeLLM.OVERLOADED_RETRY_DELAYS
        for _ in range(len(delays) + 2):
            children.will_answer(*self.FAILING)
        with pytest.raises(RuntimeError, match="Overloaded") as failure:
            llm().create_completion(HISTORY)
        assert not isinstance(failure.value, LLMUnavailable)
        assert len(children.started) == len(delays) + 1 and clock.slept == list(delays)
        assert all(child.returncode is not None for child in children.started)


class TestReadiness:
    LOGGED_OUT = ClaudeCli.AuthStatus("/opt/bin/claude")
    CONSOLE = ClaudeCli.AuthStatus("/opt/bin/claude", True, "", "console", "firstParty")

    def test_a_server_starts_without_the_cli_and_the_request_says_what_to_install(self, children):
        with patch.object(ClaudeCli, "path", return_value=None):
            model = llm()       # the check's LLM is initialized while the server starts
            with pytest.raises(LLMUnavailable) as failure:
                model.create_completion(HISTORY)
        assert "claude.ai/install.sh" in str(failure.value)
        assert children.started == []

    def test_a_server_starts_signed_out_and_the_request_says_how_to_sign_in(self, children):
        with patch.object(ClaudeCli, "auth_status", return_value=self.LOGGED_OUT):
            model = llm()
            with pytest.raises(LLMUnavailable) as failure:
                list(model.create_streaming_completion(HISTORY))
        assert "/login" in str(failure.value)
        assert children.started == []

    def test_a_missing_login_is_not_asked_about_by_every_worker_and_is_found_again_without_a_restart(self, children, clock):
        with patch.object(ClaudeCli, "auth_status", return_value=self.LOGGED_OUT) as status:
            for _ in range(3):
                with pytest.raises(LLMUnavailable):
                    llm().create_completion(HISTORY)
            assert status.call_count == 1
        clock.now += ClaudeCodeLLM.NOT_READY_RETRY_SECONDS + 1
        children.will_answer(*reply("Done."))
        assert llm().create_completion(HISTORY) == "Done."      # the owner signed in meanwhile

    def test_a_cli_installed_after_the_start_is_the_one_used(self, children, clock):
        with patch.object(ClaudeCli, "path", return_value=None):
            model = llm()
            with pytest.raises(LLMUnavailable):
                model.create_completion(HISTORY)
        clock.now += ClaudeCodeLLM.NOT_READY_RETRY_SECONDS + 1
        children.will_answer(*reply("Done."))
        assert model.create_completion(HISTORY) == "Done."
        assert children.commands[0][0] == "/opt/bin/claude"

    def test_a_login_that_is_no_plan_is_refused_since_it_would_be_billed_per_token(self, children):
        with patch.object(ClaudeCli, "auth_status", return_value=self.CONSOLE), \
                patch.dict(os.environ, {}, clear=False) as env:
            env.pop(module.LOGIN_TOKEN_ENV, None)
            with pytest.raises(LLMUnavailable) as failure:
                llm().create_completion(HISTORY)
        assert "Claude plan" in str(failure.value) and "cloud_backend" in str(failure.value)
        assert children.started == []

    def test_a_setup_token_login_runs_whatever_plan_the_status_names(self, children):
        children.will_answer(*reply("Done."))
        with patch.object(ClaudeCli, "auth_status", return_value=self.CONSOLE), \
                patch.dict(os.environ, {module.LOGIN_TOKEN_ENV: "sk-ant-oat01-test"}):
            assert llm().create_completion(HISTORY) == "Done."

    def test_a_login_check_that_cannot_run_does_not_stop_the_route(self, children):
        unreadable = ClaudeCli.AuthStatus("/opt/bin/claude", problem="`claude auth status` timed out after 30s")
        children.will_answer(*reply("Done."))
        with patch.object(ClaudeCli, "auth_status", return_value=unreadable):
            assert llm().create_completion(HISTORY) == "Done."

    def test_a_good_login_is_not_asked_about_again_for_every_request(self, children):
        children.will_answer(*reply("One."))
        children.will_answer(*reply("Two."))
        with patch.object(ClaudeCli, "auth_status",
                          return_value=ClaudeCli.AuthStatus("/opt/bin/claude", True, "pro", "m@mlab.test")) as status:
            llm().create_completion(HISTORY)
            llm().create_completion(HISTORY)
        assert status.call_count == 1

    def test_a_probe_after_the_sign_in_lets_requests_through_at_once(self, children):
        with patch.object(ClaudeCli, "auth_status", return_value=self.LOGGED_OUT):
            model = llm()
            with pytest.raises(LLMUnavailable):
                model.create_completion(HISTORY)
            assert model.probe() is False
        assert model.probe() is True
        assert model.unavailable() is None


class TestLimits:
    REJECTED = [limits(status="rejected", rateLimitType="five_hour", resetsAt=LATER,
                       unifiedWindows={"five_hour": {"utilization": 1.0, "resetsAt": LATER, "status": "rejected"}}),
                failed("rate_limit", "You've hit your session limit"), result(is_error=True)]

    def test_a_refused_request_says_which_limit_and_nothing_is_sent_until_it_resets(self, children, clock):
        children.will_answer(*self.REJECTED)
        model = llm()
        with pytest.raises(LLMUnavailable) as refused:
            model.create_completion(HISTORY)
        assert "5-hour" in str(refused.value)
        with pytest.raises(LLMUnavailable):
            llm().create_completion(HISTORY)        # another worker's instance does not discover it again
        assert len(children.started) == 1
        assert "5-hour" in model.unavailable()

        clock.now = LATER + 1
        children.will_answer(*reply("Done."))
        assert model.create_completion(HISTORY) == "Done."

    def test_a_refusal_that_names_no_window_marks_none_and_is_asked_again_soon(self, children, usage, clock):
        usage.note_claude_usage({"subscription_type": "pro", "rate_limits": {
            "five_hour": {"utilization": 20, "resets_at": LATER},
            "seven_day": {"utilization": 45, "resets_at": NOW + 5 * DAY}}})
        children.will_answer(failed("rate_limit", "Too many requests"), result(is_error=True, api_error_status=429))
        model = llm()
        with pytest.raises(LLMUnavailable):
            model.create_completion(HISTORY)
        assert not any(window.full for window in usage.reading().windows)
        assert model.unavailable()
        clock.now += ClaudeCodeLLM.REFUSAL_RETRY_SECONDS + 1
        children.will_answer(*reply("Done."))
        assert model.create_completion(HISTORY) == "Done."

    def test_a_newer_reading_with_room_in_every_window_ends_the_refusal_before_the_reset(self, children, usage, clock):
        children.will_answer(*self.REJECTED)
        model = llm()
        with pytest.raises(LLMUnavailable):
            model.create_completion(HISTORY)
        clock.now += 600
        assert model.unavailable()
        usage.note_claude_usage({"subscription_type": "pro", "rate_limits": {
            "five_hour": {"utilization": 3, "resets_at": LATER + 5 * 3600}}})
        assert model.unavailable() is None

    def test_a_limit_one_family_has_to_itself_stops_that_family_alone(self, children):
        children.will_answer(limits(status="rejected", rateLimitType="seven_day_opus", resetsAt=LATER),
                             failed("rate_limit", "You've hit your Opus limit"), result(is_error=True))
        with pytest.raises(LLMUnavailable):
            llm("claude-opus-5-5").create_completion(HISTORY)
        children.will_answer(*reply("Done."))
        assert llm("claude-sonnet-5-5").create_completion(HISTORY) == "Done."
        assert llm("claude-opus-5-5").unavailable()
        assert len(children.started) == 2

    def test_a_reset_written_in_milliseconds_is_the_same_moment(self, children, clock):
        reset = int(LATER * 1000)
        children.will_answer(limits(status="rejected", rateLimitType="five_hour", resetsAt=reset,
                                    unifiedWindows={"five_hour": {"utilization": 1.0, "resetsAt": reset}}),
                             failed("rate_limit", "You've hit your session limit"), result(is_error=True))
        model = llm()
        with pytest.raises(LLMUnavailable):
            model.create_completion(HISTORY)
        clock.now = LATER - 60
        assert model.unavailable()
        clock.now = LATER + 60
        assert model.unavailable() is None

    def test_a_reset_no_window_could_have_blocks_no_longer_than_an_unnamed_one(self, children, clock):
        children.will_answer(limits(status="rejected", resetsAt=1e300),
                             failed("rate_limit", "Too many requests"), result(is_error=True))
        model = llm()
        with pytest.raises(LLMUnavailable):
            model.create_completion(HISTORY)
        clock.now += ClaudeCodeLLM.REFUSAL_RETRY_SECONDS + 1
        assert model.unavailable() is None

    def test_a_refusal_is_not_retried_by_the_blocking_helpers(self, children):
        children.will_answer(*self.REJECTED)
        with pytest.raises(LLMUnavailable):
            llm().think("The rules.", "Close it.")
        assert len(children.started) == 1

    def test_a_call_drawn_from_paid_usage_is_answered_and_stops_the_ones_after_it(self, children):
        children.will_answer(message_start(input_tokens=2), block("text"), text("Done."), BLOCK_END, message_end(),
                             limits(isUsingOverage=True, resetsAt=LATER), result())
        model = llm()
        assert model.create_completion(HISTORY) == "Done."
        with pytest.raises(LLMUnavailable) as refused:
            model.create_completion(HISTORY)
        assert "claude_plan.extra_usage" in str(refused.value)
        assert len(children.started) == 1

    @pytest.mark.parametrize("model", ["claude-fable-5-2", "claude-mythos-5-2"])
    def test_a_model_the_plan_bills_to_usage_credits_is_never_started(self, children, model):
        """A config from before the plan route may name one: `config_set` is not the only way in."""
        paid = llm(model)
        for ask in (lambda: paid.create_completion(HISTORY), lambda: paid.create_completion_with_images(HISTORY, [b"jpeg"], background=True)):
            with pytest.raises(LLMUnavailable) as refused:
                ask()
            assert model in str(refused.value) and "claude_plan.extra_usage" in str(refused.value)
        assert children.started == [] and llm().unavailable() is None      # another tier's model still goes out

    def test_a_paid_model_goes_out_once_the_owner_allows_paid_usage(self, children):
        children.will_answer(*reply("Done."))
        with patch.object(module, "extra_usage_allowed", return_value=True):
            assert llm("claude-fable-5-2").create_completion(HISTORY) == "Done."

    def test_allowing_paid_usage_lets_requests_through_at_once(self, children):
        children.will_answer(message_start(input_tokens=2), block("text"), text("Done."), BLOCK_END, message_end(),
                             limits(isUsingOverage=True, resetsAt=LATER), result())
        model = llm()
        model.create_completion(HISTORY)
        assert model.unavailable()
        children.will_answer(*reply("Again."))
        with patch.object(module, "extra_usage_allowed", return_value=True):     # the config is read live
            assert model.unavailable() is None
            assert model.create_completion(HISTORY) == "Again."

    def test_a_reply_cut_while_served_on_allowed_paid_usage_is_a_cut_reply_and_no_refusal(self, children):
        children.will_answer(limits(status="rejected", rateLimitType="five_hour", resetsAt=LATER, isUsingOverage=True),
                             message_start(input_tokens=2), block("text"), text("Half a "), BLOCK_END,
                             failed("max_output_tokens", "cut"), result(is_error=True))
        with patch.object(module, "extra_usage_allowed", return_value=True):
            model = llm()
            assert model.create_completion(HISTORY) == "Half a "
            assert model.last_stop_reason == "max_tokens"
            assert model.unavailable() is None

    def test_a_request_that_fails_while_served_on_paid_usage_was_not_turned_away_by_the_limit(self, children):
        children.will_answer(limits(status="rejected", rateLimitType="five_hour", resetsAt=LATER, isUsingOverage=True),
                             failed("unknown", "API Error: 400 messages: bad request"),
                             result(is_error=True, api_error_status=400))
        with patch.object(module, "extra_usage_allowed", return_value=True):
            model = llm()
            with pytest.raises(RuntimeError):
                model.create_completion(HISTORY)
            assert model.unavailable() is None

    def test_paid_usage_the_owner_allowed_stops_nothing(self, children):
        paid = [message_start(input_tokens=2), block("text"), text("Done."), BLOCK_END, message_end(),
                limits(isUsingOverage=True, resetsAt=LATER), result()]
        children.will_answer(*paid)
        children.will_answer(*paid)
        model = llm()
        with patch.object(module, "extra_usage_allowed", return_value=True):
            model.create_completion(HISTORY)
            assert model.create_completion(HISTORY) == "Done."

    def test_a_full_window_refuses_before_the_call_while_paid_usage_is_not_allowed(self, children, usage):
        usage.note_claude_event({"unifiedWindows": {"seven_day": {"utilization": 1.0, "resetsAt": LATER}}})
        with pytest.raises(LLMUnavailable) as refused:
            llm().create_completion(HISTORY)
        assert "weekly" in str(refused.value) and "claude_plan.extra_usage" in str(refused.value)
        assert children.started == []

    def test_a_full_window_is_asked_all_the_same_once_paid_usage_is_allowed(self, children, usage):
        usage.note_claude_event({"unifiedWindows": {"seven_day": {"utilization": 1.0, "resetsAt": LATER}}})
        children.will_answer(*reply("Done."))
        with patch.object(module, "extra_usage_allowed", return_value=True):
            assert llm().create_completion(HISTORY) == "Done."

    def test_a_window_whose_reset_has_passed_refuses_nothing(self, children, usage, clock):
        usage.note_claude_event({"unifiedWindows": {"five_hour": {"utilization": 1.0, "resetsAt": NOW - 60}}})
        children.will_answer(*reply("Done."))
        assert llm().create_completion(HISTORY) == "Done."

    def test_a_probe_that_finds_room_lets_requests_through_again(self, children, usage):
        children.will_answer(*self.REJECTED)
        model = llm()
        with pytest.raises(LLMUnavailable):
            model.create_completion(HISTORY)
        usage._fetchers = {CLAUDE_PLAN: lambda: {"subscription_type": "pro", "rate_limits": {
            "five_hour": {"utilization": 3, "resets_at": LATER + 5 * 3600}}}}
        assert model.probe() is True
        assert model.unavailable() is None

    def test_a_probe_that_finds_the_window_still_full_changes_nothing(self, children, usage):
        children.will_answer(*self.REJECTED)
        model = llm()
        with pytest.raises(LLMUnavailable):
            model.create_completion(HISTORY)
        usage._fetchers = {CLAUDE_PLAN: lambda: {"subscription_type": "pro", "rate_limits": {
            "five_hour": {"utilization": 100, "resets_at": LATER}}}}
        assert model.probe() is False
        assert model.unavailable()


class TestKill:
    def test_a_cancel_ends_the_child_and_the_request_as_a_killed_one(self, children):
        model = llm()
        children.will_answer(message_start(input_tokens=2), block("text"), text("Snow "), model.cancel, text("is"))
        stream = model.create_streaming_completion(HISTORY)
        assert next(stream) == "Snow "
        with pytest.raises(RequestKilledException):
            next(stream)
        assert children.started[0].returncode == -9

    def test_a_reader_that_stops_early_ends_the_child(self, children):
        children.will_answer(*reply("Snow ", "is ", "white."))
        stream = llm().create_streaming_completion(HISTORY)
        assert next(stream) == "Snow "
        stream.close()
        assert children.started[0].returncode == -9

    def test_a_killed_request_gives_its_slot_back(self, children):
        model = llm()
        with patch.object(ClaudeCodeLLM, "_slots", module._Slots(1, 1)):
            children.will_answer(message_start(input_tokens=2), block("text"), text("Snow "), model.cancel)
            with pytest.raises(RequestKilledException):
                list(model.create_streaming_completion(HISTORY))
            children.will_answer(*reply("Done."))
            assert model.create_completion(HISTORY) == "Done."

    def test_a_reader_that_stops_early_gives_its_slot_back(self, children):
        model = llm()
        with patch.object(ClaudeCodeLLM, "_slots", module._Slots(1, 1)):
            children.will_answer(*reply("Snow ", "is ", "white."))
            stream = model.create_streaming_completion(HISTORY)
            next(stream)
            stream.close()
            children.will_answer(*reply("Done."))
            assert model.create_completion(HISTORY) == "Done."

    def test_a_child_that_cannot_be_started_gives_its_slot_back(self, children):
        model = llm()
        with patch.object(ClaudeCodeLLM, "_slots", module._Slots(1, 1)):
            with patch.object(module.subprocess, "Popen", side_effect=OSError("Exec format error")), \
                    pytest.raises(OSError):
                model.create_completion(HISTORY)
            children.will_answer(*reply("Done."))
            assert model.create_completion(HISTORY) == "Done."

    def test_a_failed_request_gives_its_slot_back(self, children):
        model = llm()
        with patch.object(ClaudeCodeLLM, "_slots", module._Slots(1, 1)):
            children.will_answer(failed("unknown", "API Error: 400 bad request"), result(is_error=True, api_error_status=400))
            with pytest.raises(RuntimeError):
                model.create_completion(HISTORY)
            children.will_answer(*reply("Done."))
            assert model.create_completion(HISTORY) == "Done."

    def test_a_request_cancelled_while_it_waits_for_a_slot_starts_no_child(self, children):
        model = llm()
        taken = module._Slots(1, 1)
        taken.acquire(False, lambda: False, 0)
        with patch.object(ClaudeCodeLLM, "_slots", taken), patch.object(ClaudeCodeLLM, "SLOT_POLL_SECONDS", 0.001):
            with pytest.raises(RequestKilledException):
                next(model._stream_once({"call": module._Call(cancelled=True)}))
        assert children.started == []

    def test_a_cancel_while_the_login_is_looked_at_ends_the_request_before_a_child_is_started(self, children):
        model = llm()
        check = ClaudeCodeLLM._ensure_ready

        def cancelled_meanwhile(self):
            model.cancel()
            return check(self)
        children.will_answer(*reply("Snow ", "is ", "white."))
        with patch.object(ClaudeCodeLLM, "_ensure_ready", cancelled_meanwhile), pytest.raises(RequestKilledException):
            list(model.create_streaming_completion(HISTORY))
        assert children.started == []

    def test_a_cancel_ends_every_call_of_the_instance(self, children):
        model = llm()
        children.will_answer(*reply("Snow ", "is ", "white."))
        children.will_answer(*reply("Coal ", "is ", "black."))
        first, second = model.create_streaming_completion(HISTORY), model.create_streaming_completion(HISTORY)
        assert (next(first), next(second)) == ("Snow ", "Coal ")
        model.cancel()
        for stream in (first, second):
            with pytest.raises(RequestKilledException):
                next(stream)
        assert [child.returncode for child in children.started] == [-9, -9]

    def test_a_cancel_leaves_another_instances_call_running(self, children):
        chat, other = llm(), llm()
        children.will_answer(*reply("Snow ", "is ", "white."))
        children.will_answer(*reply("Coal ", "is ", "black."))
        first, second = chat.create_streaming_completion(HISTORY), other.create_streaming_completion(HISTORY)
        assert (next(first), next(second)) == ("Snow ", "Coal ")
        chat.cancel()
        with pytest.raises(RequestKilledException):
            next(first)
        assert list(second) == ["is ", "black."]

    def test_a_timeout_is_said_of_the_call_it_ended_and_of_no_other_on_the_instance(self, children):
        model = llm()
        children.will_answer(message_start(input_tokens=2), block("text"), text("Snow "), text("is"))
        children.will_answer(message_start(input_tokens=2), block("text"), text("Coal "))
        slow, dying = model.create_streaming_completion(HISTORY), model.create_streaming_completion(HISTORY)
        assert (next(slow), next(dying)) == ("Snow ", "Coal ")
        model._on_timeout(next(call for call in model._calls if call.process is children.started[0]), 900)
        with pytest.raises(RuntimeError) as failure:
            next(dying)                 # its child ended by itself, without an answer
        assert "exit" in str(failure.value) and "in time" not in str(failure.value)
        with pytest.raises(RuntimeError) as failure:
            next(slow)
        assert "in time" in str(failure.value)

    def test_the_children_still_running_are_ended_with_the_interpreter(self, children):
        children.will_answer(*reply("Snow ", "is ", "white."))
        children.will_answer(*reply("Done."))
        llm().create_completion(HISTORY[:1] + HISTORY[-1:])     # one that ended by itself is nobody's to end
        stream = llm().create_streaming_completion(HISTORY)
        next(stream)
        ended = []
        with patch.object(module.os, "killpg", lambda pid, _signal: (ended.append(pid), children.kill_group(pid, _signal))):
            ClaudeCodeLLM.end_children()
        assert len(ended) == 1 and children.started[1].returncode == -9

    def test_ending_the_children_at_exit_never_raises(self, children):
        children.will_answer(*reply("Snow ", "is ", "white."))
        stream = llm().create_streaming_completion(HISTORY)
        next(stream)
        with patch.object(module.os, "killpg", side_effect=RuntimeError("no such group")):
            ClaudeCodeLLM.end_children()
        stream.close()


class TestSlots:
    def never(self):
        return False

    def at_once(self):
        return True

    def test_bulk_work_leaves_a_slot_that_only_a_chat_takes(self):
        slots = module._Slots(3, 2)
        assert slots.acquire(True, self.never, 0) and slots.acquire(True, self.never, 0)
        assert not slots.acquire(True, self.at_once, 0)
        assert slots.acquire(False, self.never, 0)

    def test_a_slot_given_back_is_there_for_the_next_bulk_call(self):
        slots = module._Slots(3, 2)
        slots.acquire(True, self.never, 0)
        slots.acquire(True, self.never, 0)
        slots.release(True)
        assert slots.acquire(True, self.at_once, 0)

    def test_bulk_work_stands_behind_a_chat_that_waits(self):
        slots = module._Slots(2, 2)
        slots.acquire(True, self.never, 0)
        slots.acquire(True, self.never, 0)
        got = []
        deadline = real_time.monotonic() + FAILURE_BOUND
        chat = threading.Thread(target=lambda: got.append(
            slots.acquire(False, lambda: real_time.monotonic() > deadline, FAILURE_BOUND)), daemon=True)
        chat.start()
        assert wait_until(lambda: slots.waiting == 1)
        slots.release(True)
        # the freed slot is the chat's, whether or not its thread has woken to take it yet
        assert not slots.acquire(True, self.at_once, 0)
        chat.join(FAILURE_BOUND)
        assert got == [True]

    def test_a_chat_that_gave_up_waiting_no_longer_holds_bulk_work_back(self):
        slots = module._Slots(1, 1)
        slots.acquire(True, self.never, 0)
        assert not slots.acquire(False, self.at_once, 0)
        slots.release(True)
        assert slots.acquire(True, self.at_once, 0)

    class Recorded:
        """Slots that are always free and remember who asked."""
        def __init__(self, on_acquire=None):
            self.acquired, self.released, self.on_acquire = [], [], on_acquire

        def acquire(self, bulk, gave_up, poll):
            self.acquired.append(bulk)
            if self.on_acquire:
                self.on_acquire()
            return True

        def release(self, bulk):
            self.released.append(bulk)

    def test_a_background_picture_is_bulk_work_and_a_chat_round_is_not(self, children):
        slots = self.Recorded()
        children.will_answer(*reply("A gate."))
        children.will_answer(*reply("Done."))
        with patch.object(ClaudeCodeLLM, "_slots", slots):
            llm("claude-haiku-5-5").create_completion_with_images(
                [{"role": "user", "content": "What is this?"}], [TestImages.PNG], background=True)
            llm().create_completion(HISTORY)
        assert slots.acquired == slots.released == [True, False]

    def test_a_call_that_queued_behind_a_refusal_starts_no_child_of_its_own(self, children):
        slots = self.Recorded(on_acquire=lambda: ClaudeCodeLLM._block("the limit is reached", LATER, module.REFUSED))
        with patch.object(ClaudeCodeLLM, "_slots", slots):
            with pytest.raises(LLMUnavailable):
                llm().create_completion(HISTORY)
        assert children.started == []
        assert slots.released == [False]
