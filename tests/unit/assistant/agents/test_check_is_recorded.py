"""An autonomous check leaves a record of itself (`CheckRecord`) as it runs: each round's
thinking from wherever the backend put it, the commands through the processor's echo, and how
it ended — and only a check the server itself started is recorded."""
import queue
import time
from unittest.mock import Mock, patch

import pytest

from assistant import WatchList
from assistant.agents import CheckRecord as records
from assistant.agents.AutonomousActionManager import AutonomousActionManager, _UserTookOver
from assistant.commands.CommandProcessor import CommandProcessor
from assistant.llm.AbstractLLM import LLMRefusalError, note_thinking
from tests.unit.assistant.activity_fakes import NOW, own_timeline
from tests.unit.assistant.agents.test_autonomous_action_manager import make_manager

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def own_state(tmp_path, monkeypatch):
    own_timeline(tmp_path, monkeypatch)
    monkeypatch.setattr(WatchList, "WATCHLIST_DIR", tmp_path / "watchlist")
    monkeypatch.setattr(WatchList, "LOG_DIR", tmp_path / "log" / "watchlist")
    monkeypatch.setattr('assistant.agents.AutonomousActionManager.LAST_CHECK_FILE', tmp_path / "last_autonomous_check.json")
    AutonomousActionManager.reset_instance()
    yield
    AutonomousActionManager.reset_instance()


def run_check(replies, prompt=None, recorded=True, commands=(), lock=None):
    """A check whose model answers `replies` in turn — a reply is the text, an exception, or
    (thinking the backend hands over beside it, text) — over a processor that reports `commands`
    as run after the first reply. Returns the manager's processor stand-in."""
    mgr, llm = make_manager()

    def answer(*args, **kwargs):
        reply = replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        if isinstance(reply, tuple):
            note_thinking(reply[0])
            return reply[1]
        return reply
    llm.think_with_messages.side_effect = answer
    llm.refusal_fallback.return_value = None
    mgr._retry_when_quiet = Mock()      # a check that gave way would run again on a thread of its own, into a later test
    if lock is not None:
        mgr.activity_check_lock = lock
    with patch('assistant.commands.CommandProcessor.CommandProcessor') as mock_cp:
        inst = Mock()
        inst.command_queue = queue.Queue()
        inst.command_being_processed = False
        inst.command_running_in_background = False
        inst.command_reply = "result:\nclosed" if commands else None
        inst.executed_commands = list(commands)
        inst.clear_command_reply.side_effect = lambda: setattr(inst, "command_reply", None)
        inst.flush_buffer.return_value = None

        pending = list(commands) if recorded else []

        def process(*args, **kwargs):
            while pending:
                name = pending.pop(0)
                inst.echo_record.command(name, f"Running {name}").complete("done after 1s", "closed")
        inst.process.side_effect = process
        inst.process.return_value = None
        mock_cp.return_value = inst
        mgr.test_mode = not recorded
        try:
            mgr.activity_check(prompt=prompt)
        finally:
            mgr.test_mode = True
    return inst


def the_check() -> dict:
    (found,) = records.recorded()
    return found


class TestWhatIsRecorded:
    def test_a_check_that_answers_no_is_recorded_with_its_thinking(self):
        run_check([("Nothing has changed since the last check.", "NO")])
        found = the_check()
        assert (found["cause"], found["outcome"]) == (records.PERIODIC, records.NOTHING)
        assert [round_["thinking"] for round_ in found["rounds"]] == ["Nothing has changed since the last check."]

    def test_thinking_written_into_the_reply_is_recorded_as_well(self):
        run_check(["<thinking>The garage may be open.</thinking>NO"])
        assert the_check()["rounds"][0]["thinking"] == "The garage may be open."

    def test_each_round_keeps_its_own_thinking_and_commands(self):
        run_check([("I'll look at the garage door.", "door_state(garage)"), ("It is closed. Nothing to do.", "NO")],
                  commands=["door_state"])
        found = the_check()
        assert [round_["thinking"] for round_ in found["rounds"]] == ["I'll look at the garage door.", "It is closed. Nothing to do."]
        assert [[command["name"] for command in round_["commands"]] for round_ in found["rounds"]] == [["door_state"], []]
        assert found["outcome"] == records.WORKED and found["ended"] is not None

    def test_the_thinking_of_an_earlier_reply_on_the_thread_is_not_the_checks(self):
        note_thinking("A chat reply's thinking, left behind.")
        run_check(["NO"])
        assert the_check()["rounds"][0]["thinking"] == ""

    def test_a_check_that_waited_for_the_one_ahead_is_timed_from_when_it_began(self, monkeypatch):
        clock = [NOW]
        monkeypatch.setattr(time, "time", lambda: clock[0])

        class HeldForAMinute:
            def acquire(self, timeout=None):
                clock[0] += 60
                return True

            def release(self):
                pass
        run_check(["NO"], lock=HeldForAMinute())
        found = the_check()
        assert found["started"] == NOW + 60 and found["ended"] == NOW + 60

    def test_a_refused_check_is_recorded_as_refused(self):
        run_check([LLMRefusalError("refused")])
        assert the_check()["outcome"] == records.REFUSED

    def test_a_check_the_user_interrupted_before_it_ran_anything_leaves_nothing(self):
        run_check([_UserTookOver()])
        assert records.recorded() == []

    def test_no_check_is_left_running_once_it_returned(self):
        with pytest.raises(RuntimeError):
            run_check([RuntimeError("the backend is away")])
        assert the_check()["outcome"] == records.FAILED


class TestWhatIsNot:
    def test_a_check_run_with_a_prompt_of_its_own_is_not_recorded(self):
        processor = run_check(["NO"], prompt="a debug prompt")
        assert records.recorded() == [] and processor.echo_record is None

    def test_a_test_suites_check_is_not_recorded(self):
        run_check(["NO"], recorded=False)
        assert records.recorded() == []


class TestTheProcessorsEcho:
    @pytest.fixture
    def processor(self):
        processor = CommandProcessor(test_suite_mode=True)
        yield processor
        processor.kill()

    def test_an_autonomous_command_is_echoed_into_the_checks_record(self, processor):
        record = records.CheckRecord.begin(records.PERIODIC)
        processor.echo_record = record
        processor.commands.echo_text = lambda name, params: "Looking at the garage door"
        processor.commands.echo_body = lambda name, params: None
        echo = processor._echo_command("door_state", ["garage"], "garage", None)
        processor._complete_echo(echo, "done after 1s", "closed")
        (command,) = records.find(record.id)["rounds"][0]["commands"]
        assert (command["name"], command["text"], command["state"]) == ("door_state", "Looking at the garage door", records.STATE_DONE)
        assert records.file(record.id, command["result"])[0] == b"closed"

    def test_without_a_record_an_autonomous_command_has_no_echo(self, processor):
        assert processor._echo_command("door_state", ["garage"], "garage", None) is None

    def test_a_command_with_nothing_to_show_is_not_in_the_record(self, processor):
        record = records.CheckRecord.begin(records.PERIODIC)
        processor.echo_record = record
        processor.commands.echo_text = lambda name, params: None
        assert processor._echo_command("door_state", ["garage"], "garage", None) is None
        assert records.find(record.id)["rounds"] == []
