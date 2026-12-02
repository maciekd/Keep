"""A chat's working line counts the commands a round still has to run: `CommandQueued` when a call
takes its place in the queue, `CommandRan` when it is through the worker. The count is right only
while the processor sends the first ahead of the worker and the second for every call, whatever
became of it."""
import threading
from unittest.mock import Mock

import pytest

from assistant.AssistantEvents import CommandQueued, CommandRan
from assistant.commands.CommandProcessor import CommandProcessor
from tests.unit.waiting import FAILURE_BOUND


def _dialog(guest=False):
    dm = Mock()
    dm.is_killed = False
    dm.request_id = "req-1"
    dm.web_request_handler.wait_so_that_response_timing_is_natural.return_value = True
    dm.web_request_handler.ctx = Mock(source="VoiceToVoice", guest=guest)
    return dm


def _events(dm, kind):
    return [call.args[0].name for call in dm.emit.call_args_list if isinstance(call.args[0], kind)]


def _pending(dm) -> int:
    return len(_events(dm, CommandQueued)) - len(_events(dm, CommandRan))


@pytest.fixture
def processor(monkeypatch):
    monkeypatch.setattr("assistant.commands.CommandProcessor.LOCAL_DEVELOPMENT_MODE", False)
    p = CommandProcessor(test_suite_mode=False)
    yield p
    p.kill()


@pytest.mark.unit
class TestCommandQueued:
    def test_every_call_of_a_round_is_counted_while_the_first_still_runs(self, processor):
        dm = _dialog()
        started, release = threading.Event(), threading.Event()

        def run(command, params):
            started.set()
            assert release.wait(FAILURE_BOUND)

        processor.commands.run = run
        for name in ("turn_on", "dim", "turn_off"):
            processor.invoke_command(name, ["kitchen"], dm)
        assert started.wait(FAILURE_BOUND)
        try:
            assert _events(dm, CommandQueued) == ["turn_on", "dim", "turn_off"]
            assert _pending(dm) == 3
        finally:
            release.set()
        processor.command_queue.join()

        assert _events(dm, CommandRan) == ["turn_on", "dim", "turn_off"]

    def test_a_call_that_fails_leaves_the_count_like_one_that_ran(self, processor):
        dm = _dialog()
        processor.commands.run = lambda command, params: "could not find device kitchen"

        processor.invoke_command("turn_on", ["kitchen"], dm)
        processor.command_queue.join()

        assert processor.executed_commands == []
        assert _events(dm, CommandQueued) == ["turn_on"] and _pending(dm) == 0

    def test_a_guests_refused_call_leaves_the_count(self, processor):
        dm = _dialog(guest=True)
        processor.commands.run = Mock(return_value="")

        processor.invoke_command("turn_on", ["kitchen"], dm)
        processor.command_queue.join()

        processor.commands.run.assert_not_called()
        assert _events(dm, CommandQueued) == ["turn_on"] and _pending(dm) == 0

    def test_a_call_answered_as_unreadable_is_counted_in_and_out_without_running(self, processor):
        dm = _dialog()
        processor.commands.run = Mock(return_value="")

        processor._answer_unreadable("send_email", ["alice@example.com"], dm, "The call was not run: text after a value.")
        processor.invoke_command("turn_on", ["kitchen"], dm)
        processor.command_queue.join()

        processor.commands.run.assert_called_once_with("turn_on", ["kitchen"])
        assert _events(dm, CommandQueued) == ["send_email", "turn_on"] and _pending(dm) == 0

    def test_a_run_without_a_request_has_no_stream_to_count_on(self, processor):
        """The autonomous check queues its commands with no dialog."""
        processor.commands.run = Mock(return_value="")

        processor.invoke_command("turn_on", ["kitchen"], None)
        processor.command_queue.join()

        processor.commands.run.assert_called_once()
