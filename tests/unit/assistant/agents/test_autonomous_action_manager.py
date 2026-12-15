import re
import json
import queue
import threading
from datetime import datetime, timedelta
import time
from types import SimpleNamespace
import pytest
from unittest.mock import Mock, patch

from assistant import Destinations, WatchList
from assistant.llm.AbstractLLM import LLMRefusalError, Thinking
from assistant.agents.LongTermMemoryCurator import LongTermMemoryCurator

from assistant.agents.AutonomousActionManager import (
    AutonomousActionManager,
    DUE_CHECK_ATTEMPTS,
    AUTONOMOUS_ACTION_PROMPT,
    MISSED_WAKEUP_STARTUP_GRACE_SECONDS,
    PERIODIC_CHECK_INTERVAL_MINUTES,
    PERIODIC_CHECK_INTERVAL_SECONDS,
    POSTPONED_CHECK_RETRY_SECONDS,
    SCHEDULED_WAKEUP_QUIET_PERIOD_SECONDS,
    THINKING_TAG_INSTRUCTION,
    USER_INTERACTION_QUIET_PERIOD_SECONDS,
)
from tests.unit.waiting import FAILURE_BOUND

THREAD = 'assistant.agents.AutonomousActionManager.threading.Thread'


def run_started_thread(thread):
    """Run in the test the body of the one thread the manager started under *thread*, a patched
    `threading.Thread`: a real one has to be joined within a bound a stalled CI runner can miss."""
    thread.return_value.start.assert_called_once()
    return thread.call_args.kwargs["target"]()

# What a model without thinking of its own receives (a bare Mock LLM counts as one).
FORMATTED_AUTONOMOUS_ACTION_PROMPT = AUTONOMOUS_ACTION_PROMPT.format(
    interval_minutes=PERIODIC_CHECK_INTERVAL_MINUTES,
    watch_list=WatchList.NOTHING_DUE,
    watch_toolkit="",
    destinations=Destinations.NONE_YET,
    thinking_tag_instruction=THINKING_TAG_INSTRUCTION,
)


@pytest.fixture(autouse=True)
def no_destinations():
    Destinations.clear()
    yield
    Destinations.clear()


@pytest.fixture(autouse=True)
def empty_watch_list(tmp_path, monkeypatch):
    monkeypatch.setattr(WatchList, "WATCHLIST_DIR", tmp_path / "watchlist")
    monkeypatch.setattr(WatchList, "LOG_DIR", tmp_path / "log" / "watchlist")


@pytest.fixture(autouse=True)
def own_last_check_file(tmp_path, monkeypatch):
    """The periodic loop records each check's start; the record of a real run must neither
    leak into a test nor be overwritten by one."""
    monkeypatch.setattr('assistant.agents.AutonomousActionManager.LAST_CHECK_FILE',
                        tmp_path / "last_autonomous_check.json")


@pytest.fixture(autouse=True)
def no_real_curation():
    """The periodic loop starts a real `MemoryCuration` thread at any hour from 04:00 when the
    isolated journal dir holds no run of the day — on 2026-11-03 a test running the loop on the
    real clock let that thread curate the developer's live memory/bank.md with the real LLM, and
    a later test joining `MemoryCuration` threads waited 200 s for it. The curator's run is
    stubbed for every test here; one that reaches it anyway fails instead of leaking."""
    with patch('assistant.agents.AutonomousActionManager.LongTermMemoryCurator.run', return_value=None) as run:
        yield
        for thread in threading.enumerate():
            if thread.name == "MemoryCuration":
                thread.join(timeout=1)
    assert not run.called, "a test ran the periodic loop on the real clock and started the real memory curation"


@pytest.fixture(autouse=True)
def reset_singleton():
    AutonomousActionManager.reset_instance()
    yield
    AutonomousActionManager.reset_instance()


def make_mock_prompt_manager(prompt="test prompt", night=False):
    pm = Mock()
    pm.prompt = prompt
    pm.save_prompt_to_file = Mock()
    pm.update_history = Mock()
    pm.message_history.get_history_messages.return_value = []
    # Night state is now read from live Indigo data via is_night_mode_active(),
    # not by scanning pm.prompt. Default False so periodic/scheduled checks run;
    # the night-skip tests flip it to True.
    pm.is_night_mode_active.return_value = night
    # Real (prompt=None) runs inject the clock the same way get_messages() does.
    # Return a fixed string so append_user_turn's concatenation works under Mock.
    pm.current_time_note.return_value = "(Current time: 12:00, Monday, 2026-05-25)"
    # The instruction is rendered through the manager like a toolkit reference; the Keep
    # format's rendering is the identity, which is what this stands in for.
    pm.render_template.side_effect = lambda text: text
    return pm


@patch('assistant.agents.AutonomousActionManager.create_llm')
def make_manager(mock_claude_cls, prompt_manager=None):
    mock_llm = Mock()
    mock_claude_cls.return_value = mock_llm
    if prompt_manager is None:
        prompt_manager = make_mock_prompt_manager()
    mgr = AutonomousActionManager.get_instance(prompt_manager, test_mode=True)
    return mgr, mock_llm


class TestAutonomousActionManager:
    @patch('assistant.agents.AutonomousActionManager.create_llm')
    def test_singleton_pattern(self, mock_claude):
        mock_claude.return_value = Mock()
        pm = make_mock_prompt_manager()
        mgr1 = AutonomousActionManager.get_instance(pm, test_mode=True)
        mgr2 = AutonomousActionManager.get_instance(pm, test_mode=True)
        assert mgr1 is mgr2

    @patch('assistant.agents.AutonomousActionManager.create_llm')
    def test_test_mode_does_not_start_thread(self, mock_claude):
        mock_claude.return_value = Mock()
        pm = make_mock_prompt_manager()
        mgr = AutonomousActionManager.get_instance(pm, test_mode=True)
        assert mgr.test_mode is True
        assert not mgr.thread.is_alive()

    @patch('assistant.agents.AutonomousActionManager.create_llm')
    def test_activity_check_falls_back_when_the_llm_refuses(self, mock_claude):
        """Fable refuses the periodic check in bursts; the turn goes to the tier's
        refusal_fallback() once, as DialogManager does for a user turn."""
        fallback = Mock()
        fallback.name.return_value = "Claude (claude-opus-4-6)"
        fallback.think_with_messages.return_value = "<thinking>check</thinking>\nNO"
        mock_llm = Mock()
        mock_llm.name.return_value = "Claude (claude-fable-5-2)"
        mock_llm.think_with_messages.side_effect = LLMRefusalError("refused")
        mock_llm.refusal_fallback.return_value = fallback
        mock_claude.return_value = mock_llm
        pm = make_mock_prompt_manager()
        mgr = AutonomousActionManager.get_instance(pm, test_mode=True)

        with patch('assistant.commands.CommandProcessor.CommandProcessor') as mock_cp:
            mock_cp_inst = Mock()
            mock_cp_inst.command_queue = queue.Queue()
            mock_cp_inst.command_being_processed = False
            mock_cp_inst.command_running_in_background = False
            mock_cp_inst.command_reply = None
            mock_cp_inst.flush_buffer.return_value = None
            mock_cp_inst.process.return_value = None
            mock_cp.return_value = mock_cp_inst

            result = mgr.activity_check(prompt="test prompt")

        assert "NO" in result
        mock_llm.think_with_messages.assert_called_once()
        fallback.initialize.assert_called_once()
        fallback.think_with_messages.assert_called_once_with(*mock_llm.think_with_messages.call_args.args,
                                                             **mock_llm.think_with_messages.call_args.kwargs)

    @patch('assistant.agents.AutonomousActionManager.create_llm')
    def test_activity_check_skips_when_the_fallback_refuses_too(self, mock_claude):
        """The fallback is asked once; its own refusal ends the check quietly instead of
        escaping the interval thread."""
        fallback = Mock()
        fallback.name.return_value = "Claude (claude-opus-5)"
        fallback.think_with_messages.side_effect = LLMRefusalError("refused again")
        mock_llm = Mock()
        mock_llm.name.return_value = "Claude (claude-fable-5-2)"
        mock_llm.think_with_messages.side_effect = LLMRefusalError("refused")
        mock_llm.refusal_fallback.return_value = fallback
        mock_claude.return_value = mock_llm
        pm = make_mock_prompt_manager()
        mgr = AutonomousActionManager.get_instance(pm, test_mode=True)

        with patch('assistant.commands.CommandProcessor.CommandProcessor') as mock_cp:
            mock_cp_inst = Mock()
            mock_cp_inst.command_queue = queue.Queue()
            mock_cp_inst.command_being_processed = False
            mock_cp_inst.command_running_in_background = False
            mock_cp_inst.command_reply = None
            mock_cp_inst.flush_buffer.return_value = None
            mock_cp_inst.process.return_value = None
            mock_cp.return_value = mock_cp_inst

            result = mgr.activity_check(prompt="test prompt")

        assert not result.strip()
        fallback.think_with_messages.assert_called_once()

    @patch('assistant.agents.AutonomousActionManager.create_llm')
    def test_activity_check_without_a_fallback_yields_an_empty_result(self, mock_claude):
        mock_llm = Mock()
        mock_llm.name.return_value = "Claude (claude-opus-4-6)"
        mock_llm.think_with_messages.side_effect = LLMRefusalError("refused")
        mock_llm.refusal_fallback.return_value = None
        mock_claude.return_value = mock_llm
        pm = make_mock_prompt_manager()
        mgr = AutonomousActionManager.get_instance(pm, test_mode=True)

        with patch('assistant.commands.CommandProcessor.CommandProcessor') as mock_cp:
            mock_cp_inst = Mock()
            mock_cp_inst.command_queue = queue.Queue()
            mock_cp_inst.command_being_processed = False
            mock_cp_inst.command_running_in_background = False
            mock_cp_inst.command_reply = None
            mock_cp_inst.flush_buffer.return_value = None
            mock_cp_inst.process.return_value = None
            mock_cp.return_value = mock_cp_inst

            result = mgr.activity_check(prompt="test prompt")

        assert not result.strip()
        mock_llm.think_with_messages.assert_called_once()

    @staticmethod
    def _owner_destination():
        sent = []
        Destinations.register(Destinations.Destination("owner", Destinations.KIND_CHAT,
                                                       lambda text: sent.append(text) or True))
        return sent

    @staticmethod
    def _processor(mock_cp, process):
        inst = Mock()
        inst.command_queue = queue.Queue()
        inst.command_being_processed = False
        inst.command_running_in_background = False
        inst.command_reply = None
        inst.flush_buffer.return_value = None
        inst.process.side_effect = process
        mock_cp.return_value = inst
        return inst

    @patch('assistant.agents.AutonomousActionManager.create_llm')
    def test_a_reply_of_commands_only_is_fed_whole_to_the_processor_and_pushes_nothing_itself(self, mock_claude):
        """The check speaks through post_message; the manager delivers nothing on its own."""
        reply = '<thinking>check</thinking>\npost_message("owner", """<b>Car</b> at 80%\n\n• plugged in""")'
        mock_llm = Mock()
        mock_llm.think_with_messages.return_value = reply
        mock_claude.return_value = mock_llm
        pm = make_mock_prompt_manager()
        mgr = AutonomousActionManager.get_instance(pm, test_mode=True)
        sent = self._owner_destination()

        with patch('assistant.commands.CommandProcessor.CommandProcessor') as mock_cp:
            inst = self._processor(mock_cp, lambda content, dm: "")   # the processor consumed the command
            mgr.test_mode = False
            mgr.activity_check(prompt="test prompt")
            mgr.test_mode = True

        fed = inst.process.call_args[0][0]
        assert "<thinking>" not in fed and "\n\n• plugged in" in fed, "one whitespace-preserving chunk, thinking stripped"
        assert sent == []

    @patch('assistant.agents.AutonomousActionManager.create_llm')
    def test_text_left_after_the_commands_is_delivered_nowhere_but_stays_in_the_history(self, mock_claude):
        mock_llm = Mock()
        mock_llm.think_with_messages.return_value = "<thinking>check</thinking>\nYour car is low on battery"
        mock_claude.return_value = mock_llm
        pm = make_mock_prompt_manager()
        mgr = AutonomousActionManager.get_instance(pm, test_mode=True)
        sent = self._owner_destination()
        traced = []

        with patch('assistant.commands.CommandProcessor.CommandProcessor') as mock_cp, \
             patch('assistant.agents.AutonomousActionManager.trace', side_effect=lambda msg: traced.append(msg)):
            self._processor(mock_cp, lambda content, dm: content)   # nothing in it was a command
            mgr.test_mode = False
            mgr.activity_check(prompt="test prompt")
            mgr.test_mode = True

        assert sent == []
        assert any("dropped" in msg and "low on battery" in msg for msg in traced)
        assert "Your car is low on battery" in pm.update_history.call_args[0][2]

    @patch('assistant.agents.AutonomousActionManager.create_llm')
    def test_activity_check_uses_prompt_manager_when_none(self, mock_claude):
        mock_llm = Mock()
        mock_llm.think_with_messages.return_value = "NO"
        mock_claude.return_value = mock_llm
        pm = make_mock_prompt_manager(prompt="manager prompt")
        mgr = AutonomousActionManager.get_instance(pm, test_mode=True)

        with patch('assistant.commands.CommandProcessor.CommandProcessor') as mock_cp:
            mock_cp_inst = Mock()
            mock_cp_inst.command_queue = queue.Queue()
            mock_cp_inst.command_being_processed = False
            mock_cp_inst.command_running_in_background = False
            mock_cp_inst.command_reply = None
            mock_cp_inst.flush_buffer.return_value = None
            mock_cp_inst.process.return_value = None
            mock_cp.return_value = mock_cp_inst

            mgr.activity_check(prompt=None)

        messages = mock_llm.think_with_messages.call_args[0][0]
        assert messages[0] == {"role": "system", "content": "manager prompt"}

    @patch('assistant.agents.AutonomousActionManager.create_llm')
    def test_activity_check_includes_conversation_history(self, mock_claude):
        # Regression: history moved out of the prompt text into message turns, so
        # the autonomous check must append it explicitly — otherwise it evaluates
        # "the conversation history above" with no history and the saved prompt
        # file does not reflect what was sent.
        mock_llm = Mock()
        pm = make_mock_prompt_manager(prompt="manager prompt")
        pm.message_history.get_history_messages.return_value = [
            {"role": "user", "content": "Marcus (14:40): remind me in 10 min"},
            {"role": "assistant", "content": "Will do."},
        ]

        # Snapshot what is sent/saved — the list is mutated afterwards (the reply
        # is appended), so capture copies at call time rather than by reference.
        sent, saved = {}, {}
        mock_llm.think_with_messages.side_effect = lambda msgs, **kw: sent.update(m=list(msgs)) or "NO"
        pm.save_prompt_to_file.side_effect = lambda msgs: saved.update(m=list(msgs))
        mock_claude.return_value = mock_llm
        mgr = AutonomousActionManager.get_instance(pm, test_mode=True)

        with patch('assistant.commands.CommandProcessor.CommandProcessor') as mock_cp:
            mock_cp_inst = Mock()
            mock_cp_inst.command_queue = queue.Queue()
            mock_cp_inst.command_being_processed = False
            mock_cp_inst.command_running_in_background = False
            mock_cp_inst.command_reply = None
            mock_cp_inst.flush_buffer.return_value = None
            mock_cp_inst.process.return_value = None
            mock_cp.return_value = mock_cp_inst

            mgr.activity_check(prompt=None)

        # system + 2 history turns + autonomous instruction
        assert sent["m"][0] == {"role": "system", "content": "manager prompt"}
        assert {"role": "user", "content": "Marcus (14:40): remind me in 10 min"} in sent["m"]
        assert {"role": "assistant", "content": "Will do."} in sent["m"]
        assert FORMATTED_AUTONOMOUS_ACTION_PROMPT in sent["m"][-1]["content"]
        # The saved log file reflects exactly what was sent.
        assert saved["m"] == sent["m"]

    @patch('assistant.agents.AutonomousActionManager.create_llm')
    def test_activity_check_real_run_injects_current_time(self, mock_claude):
        # Regression: the autonomous check builds its own message list (it does not
        # call get_messages), so it must inject the clock itself. The clock moved out
        # of the system prompt onto the trailing user turn to keep the prompt bytes
        # cache-stable — but AUTONOMOUS_ACTION_PROMPT still asks the LLM to compare
        # elapsed time against the current time. Without this, time-based reminders
        # ("remind me in 10m") have no clock to measure against.
        mock_llm = Mock()
        pm = make_mock_prompt_manager(prompt="manager prompt")
        pm.current_time_note.return_value = "(Current time: 14:50, Friday, 2026-05-29)"
        pm.message_history.get_history_messages.return_value = [
            {"role": "user", "content": "Marcus (14:40): remind me in 10 min"},
            {"role": "assistant", "content": "Will do."},
        ]
        sent = {}
        mock_llm.think_with_messages.side_effect = lambda msgs, **kw: sent.update(m=list(msgs)) or "NO"
        mock_claude.return_value = mock_llm
        mgr = AutonomousActionManager.get_instance(pm, test_mode=True)

        with patch('assistant.commands.CommandProcessor.CommandProcessor') as mock_cp:
            mock_cp_inst = Mock()
            mock_cp_inst.command_queue = queue.Queue()
            mock_cp_inst.command_being_processed = False
            mock_cp_inst.command_running_in_background = False
            mock_cp_inst.command_reply = None
            mock_cp_inst.flush_buffer.return_value = None
            mock_cp_inst.process.return_value = None
            mock_cp.return_value = mock_cp_inst

            mgr.activity_check(prompt=None)

        pm.current_time_note.assert_called_once()
        # The clock rides on the final user turn, alongside the autonomous instruction.
        assert "(Current time: 14:50, Friday, 2026-05-29)" in sent["m"][-1]["content"]
        assert FORMATTED_AUTONOMOUS_ACTION_PROMPT in sent["m"][-1]["content"]

    @patch('assistant.agents.AutonomousActionManager.create_llm')
    def test_activity_check_provided_prompt_omits_current_time(self, mock_claude):
        # Provided-prompt (test/replay) runs must stay free of wall-clock state so
        # they remain deterministic — the clock is injected on real runs only.
        mock_llm = Mock()
        pm = make_mock_prompt_manager()
        sent = {}
        mock_llm.think_with_messages.side_effect = lambda msgs, **kw: sent.update(m=list(msgs)) or "NO"
        mock_claude.return_value = mock_llm
        mgr = AutonomousActionManager.get_instance(pm, test_mode=True)

        with patch('assistant.commands.CommandProcessor.CommandProcessor') as mock_cp:
            mock_cp_inst = Mock()
            mock_cp_inst.command_queue = queue.Queue()
            mock_cp_inst.command_being_processed = False
            mock_cp_inst.command_running_in_background = False
            mock_cp_inst.command_reply = None
            mock_cp_inst.flush_buffer.return_value = None
            mock_cp_inst.process.return_value = None
            mock_cp.return_value = mock_cp_inst

            mgr.activity_check(prompt="custom prompt")

        pm.current_time_note.assert_not_called()
        joined = "\n".join(m["content"] for m in sent["m"] if isinstance(m["content"], str))
        assert "Current time:" not in joined

    def test_result_cleaning_removes_thinking_tags(self):
        mgr_cls = AutonomousActionManager
        with patch('assistant.agents.AutonomousActionManager.create_llm') as mock_claude:
            mock_claude.return_value = Mock()
            pm = make_mock_prompt_manager()
            mgr = mgr_cls.get_instance(pm, test_mode=True)

            result = mgr.clean_result_and_potentially_add_to_history("<thinking>deep thought</thinking>Action taken")
            assert "<thinking>" not in result
            assert "Action taken" in result

    def test_result_cleaning_keeps_markup_that_is_not_thinking(self):
        """A strip of every `<…>` tag took the call markup of a block format with it (#135)."""
        with patch('assistant.agents.AutonomousActionManager.create_llm') as mock_claude:
            mock_claude.return_value = Mock()
            pm = make_mock_prompt_manager()
            mgr = AutonomousActionManager.get_instance(pm, test_mode=True)

            result = mgr.clean_result_and_potentially_add_to_history(
                "<thinking>hm</thinking><tool_call>{\"name\": \"turn_on\"}</tool_call>Hello")
            assert result == '<tool_call>{"name": "turn_on"}</tool_call>Hello'

    def test_result_adds_to_history_when_not_no(self):
        with patch('assistant.agents.AutonomousActionManager.create_llm') as mock_claude:
            mock_claude.return_value = Mock()
            pm = make_mock_prompt_manager()
            mgr = AutonomousActionManager.get_instance(pm, test_mode=True)

            mgr.clean_result_and_potentially_add_to_history("Important update")
            pm.update_history.assert_called_once()

    def test_a_reply_with_nothing_left_after_the_tags_adds_nothing_to_history(self):
        with patch('assistant.agents.AutonomousActionManager.create_llm') as mock_claude:
            mock_claude.return_value = Mock()
            pm = make_mock_prompt_manager()
            mgr = AutonomousActionManager.get_instance(pm, test_mode=True)

            mgr.clean_result_and_potentially_add_to_history("<thinking>all quiet</thinking>")
            pm.update_history.assert_not_called()

    @patch('assistant.agents.AutonomousActionManager.time.sleep')
    @patch('assistant.agents.AutonomousActionManager.create_llm')
    def test_schedule_calls_activity_check_after_delay(self, mock_claude, mock_sleep):
        mock_llm = Mock()
        mock_llm.think.return_value = "NO"
        mock_claude.return_value = mock_llm
        pm = make_mock_prompt_manager()
        mgr = AutonomousActionManager.get_instance(pm, test_mode=True)

        import threading
        original_activity_check = mgr.activity_check
        check_called = threading.Event()

        def patched_activity_check(**kwargs):
            check_called.set()
            return "NO"

        with patch.object(mgr, 'activity_check', side_effect=patched_activity_check), patch(THREAD) as thread:
            mock_sleep.side_effect = lambda _: None  # Don't actually sleep
            mgr.schedule(5)
            run_started_thread(thread)

        sleep_args = [call.args[0] for call in mock_sleep.call_args_list if call.args]
        assert any(abs(arg - 300) < 1 for arg in sleep_args), f"Expected sleep(~300), got {sleep_args}"
        assert check_called.is_set()

    @patch('assistant.agents.AutonomousActionManager.time.sleep')
    @patch('assistant.agents.AutonomousActionManager.create_llm')
    def test_caffeinate_calls_activity_check_until_the_deadline(self, mock_claude, mock_sleep):
        mock_llm = Mock()
        mock_llm.think.return_value = "NO"
        mock_claude.return_value = mock_llm
        pm = make_mock_prompt_manager()
        mgr = AutonomousActionManager.get_instance(pm, test_mode=True)

        calls = []
        with patch.object(mgr, 'activity_check', side_effect=lambda **kw: calls.append(1) or "NO"):
            # Each sleep "passes" its seconds by pulling the deadline closer instead of
            # touching the wall clock: 2.5 min at 1-min ticks gives wakeups at 1.5 and
            # 0.5 min left, then the third tick finds the deadline passed.
            mock_sleep.side_effect = lambda seconds: setattr(mgr, '_caffeine_until', mgr._caffeine_until - seconds)
            with patch(THREAD) as thread:
                mgr.caffeinate(duration_minutes=2.5, interval_minutes=1)
            run_started_thread(thread)

        assert len(calls) == 2

    @patch('assistant.agents.AutonomousActionManager.time.sleep')
    @patch('assistant.agents.AutonomousActionManager.create_llm')
    def test_caffeinate_respects_running_false(self, mock_claude, mock_sleep):
        mock_llm = Mock()
        mock_claude.return_value = mock_llm
        pm = make_mock_prompt_manager()
        mgr = AutonomousActionManager.get_instance(pm, test_mode=True)

        calls = []

        def sleep_and_stop(seconds):
            mgr.running = False

        with patch.object(mgr, 'activity_check', side_effect=lambda **kw: calls.append(1) or "NO"):
            mock_sleep.side_effect = sleep_and_stop
            with patch(THREAD) as thread:
                mgr.caffeinate(duration_minutes=10, interval_minutes=1)
            run_started_thread(thread)

        assert calls == []
        mgr.running = True  # restore

    @patch('assistant.agents.AutonomousActionManager.create_llm')
    def test_caffeinate_again_moves_the_deadline_instead_of_starting_a_second_loop(self, mock_claude):
        # Regression for 2026-09-23: every autonomous wakeup re-issued caffeinate() and
        # each call spawned its own loop — 67 of them ran side by side, one check every
        # 3 seconds for two hours. A repeat call must only extend the single loop.
        mock_claude.return_value = Mock()
        mgr = AutonomousActionManager.get_instance(make_mock_prompt_manager(), test_mode=True)
        threads = []

        def fake_thread(target, daemon):
            t = Mock()
            t.is_alive.return_value = True
            threads.append(t)
            return t

        with patch('assistant.agents.AutonomousActionManager.threading.Thread', side_effect=fake_thread):
            mgr.caffeinate(duration_minutes=10)
            first_deadline = mgr._caffeine_until
            mgr.caffeinate(duration_minutes=60)
            mgr.caffeinate()

        assert len(threads) == 1
        threads[0].start.assert_called_once()
        assert mgr._caffeine_until > first_deadline

    @patch('assistant.agents.AutonomousActionManager.create_llm')
    def test_run_periodic_check_skips_at_night(self, mock_claude):
        mock_llm = Mock()
        mock_claude.return_value = mock_llm
        pm = make_mock_prompt_manager(night=True)
        mgr = AutonomousActionManager.get_instance(pm, test_mode=True)

        call_count = [0]
        iteration = [0]

        def patched_sleep(seconds):
            iteration[0] += 1
            if iteration[0] >= 2:
                mgr.running = False

        def patched_activity_check(**kwargs):
            call_count[0] += 1
            return "NO"

        with patch('assistant.agents.AutonomousActionManager.time.sleep', side_effect=patched_sleep), \
             patch.object(mgr, '_run_memory_curation'), \
             patch.object(mgr, 'activity_check', side_effect=patched_activity_check):
            mgr._run_periodic_check()

        assert call_count[0] == 0
        mgr.running = True  # restore

    @patch('assistant.agents.AutonomousActionManager.create_llm')
    def test_the_periodic_loop_says_once_per_night_that_it_skips(self, mock_claude):
        """Issue #119: the night of 2026-10-24 left no periodic line in the log at all, so a
        silent night read like a dead loop. One line per night, not one per tick."""
        mock_claude.return_value = Mock()
        mgr = AutonomousActionManager.get_instance(make_mock_prompt_manager(night=True), test_mode=True)
        ticks = [0]

        def patched_sleep(seconds):
            ticks[0] += 1
            if ticks[0] >= 4:
                mgr.running = False

        with patch('assistant.agents.AutonomousActionManager.time.sleep', side_effect=patched_sleep), \
             patch('assistant.agents.AutonomousActionManager.info') as log, \
             patch.object(mgr, '_run_memory_curation'), \
             patch.object(mgr, 'activity_check', return_value="NO"):
            mgr._run_periodic_check()
        mgr.running = True
        assert sum("Night mode" in c.args[0] for c in log.call_args_list) == 1

    @staticmethod
    def _run_loop(mgr, iterations: int, check=None, interaction_active: bool = False, check_seconds: float = 0.0):
        """Run the periodic loop for `iterations` sleeps on a fake clock that advances by
        every sleep and by `check_seconds` per check; returns (sleep lengths, the check mock)."""
        from assistant.agents import AutonomousActionManager as module
        clock = [1_000_000.0]
        sleeps = []

        def patched_sleep(seconds):
            sleeps.append(seconds)
            clock[0] += seconds
            if len(sleeps) >= iterations:
                mgr.running = False

        def patched_check(**kwargs):
            clock[0] += check_seconds
            if check is not None:
                return check()
            return "NO"

        with patch.object(module.time, 'time', side_effect=lambda: clock[0]), \
             patch.object(module.time, 'sleep', side_effect=patched_sleep), \
             patch.object(mgr, 'is_user_interaction_active', return_value=interaction_active), \
             patch.object(mgr, '_run_memory_curation'), \
             patch.object(mgr, 'activity_check', side_effect=patched_check) as activity:
            mgr._run_periodic_check()
        mgr.running = True  # restore
        return sleeps, activity

    @patch('assistant.agents.AutonomousActionManager.create_llm')
    def test_a_checks_own_duration_does_not_stretch_the_cadence(self, mock_claude):
        """Start to start stays at the interval: a 10-minute check is followed by a 45-minute
        sleep, so two checks never sit more than the interval (under the 1h cache TTL) apart."""
        mock_claude.return_value = Mock()
        mgr = AutonomousActionManager.get_instance(make_mock_prompt_manager(), test_mode=True)

        sleeps, activity = self._run_loop(mgr, iterations=3, check_seconds=10 * 60)

        assert activity.call_count == 3
        assert sleeps[0] == PERIODIC_CHECK_INTERVAL_SECONDS
        assert sleeps[1] == sleeps[2] == PERIODIC_CHECK_INTERVAL_SECONDS - 10 * 60

    @patch('assistant.agents.AutonomousActionManager.create_llm')
    def test_a_check_postponed_for_user_activity_is_retried_soon_not_an_interval_later(self, mock_claude):
        mock_claude.return_value = Mock()
        mgr = AutonomousActionManager.get_instance(make_mock_prompt_manager(), test_mode=True)

        sleeps, activity = self._run_loop(mgr, iterations=3, interaction_active=True)

        activity.assert_not_called()
        assert sleeps[1] == sleeps[2] == POSTPONED_CHECK_RETRY_SECONDS
        assert POSTPONED_CHECK_RETRY_SECONDS < PERIODIC_CHECK_INTERVAL_SECONDS / 5

    @staticmethod
    def _plan_hold(*answers):
        """The plan's give-way answer as the loop asks it, one per time round, the last repeating:
        a sentence while a window is near its limit, None when background work may run."""
        left = list(answers)
        usage = Mock()
        usage.background_hold.side_effect = lambda: left.pop(0) if len(left) > 1 else left[0]
        return patch('assistant.agents.AutonomousActionManager.PlanUsage', Mock(shared=Mock(return_value=usage)))

    HOLD = "Claude Pro's 5-hour limit is at 84% — background work waits until 14:20"

    @patch('assistant.agents.AutonomousActionManager.create_llm')
    def test_a_plan_near_its_limit_holds_the_periodic_check_and_asks_again_an_interval_later(self, mock_claude):
        """What is left of the window is the chat's: the hourly check does not run, and it is
        not hurried along the way a check postponed for the user is."""
        mock_claude.return_value = Mock()
        mgr = AutonomousActionManager.get_instance(make_mock_prompt_manager(), test_mode=True)

        with self._plan_hold(self.HOLD):
            sleeps, activity = self._run_loop(mgr, iterations=3)

        activity.assert_not_called()
        assert sleeps[1] == sleeps[2] == PERIODIC_CHECK_INTERVAL_SECONDS

    @patch('assistant.agents.AutonomousActionManager.create_llm')
    def test_a_plan_reading_that_cannot_be_made_sense_of_does_not_end_the_loop_and_the_check_runs(self, mock_claude):
        """The loop has no restart: an exception out of the hold's asking would end every later
        check until the server's next start."""
        mock_claude.return_value = Mock()
        mgr = AutonomousActionManager.get_instance(make_mock_prompt_manager(), test_mode=True)
        usage = Mock()
        usage.background_hold.side_effect = TypeError("'<=' not supported between instances of 'str' and 'float'")

        with patch('assistant.agents.AutonomousActionManager.PlanUsage', Mock(shared=Mock(return_value=usage))):
            sleeps, activity = self._run_loop(mgr, iterations=3)

        assert len(sleeps) == 3 and activity.call_count == 3

    @patch('assistant.agents.AutonomousActionManager.create_llm')
    def test_the_periodic_check_runs_again_once_the_plan_has_room(self, mock_claude):
        mock_claude.return_value = Mock()
        mgr = AutonomousActionManager.get_instance(make_mock_prompt_manager(), test_mode=True)

        with self._plan_hold(self.HOLD, None):
            _, activity = self._run_loop(mgr, iterations=3)

        assert activity.call_count == 2

    @patch('assistant.agents.AutonomousActionManager.create_llm')
    def test_a_failing_check_does_not_end_the_loop(self, mock_claude):
        mock_claude.return_value = Mock()
        mgr = AutonomousActionManager.get_instance(make_mock_prompt_manager(), test_mode=True)
        outcomes = iter([RuntimeError("credit balance too low"), "NO", "NO"])

        def check():
            outcome = next(outcomes)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        sleeps, activity = self._run_loop(mgr, iterations=3, check=check)

        assert activity.call_count == 3, "the checks after the failed one still ran"
        assert sleeps[1] == PERIODIC_CHECK_INTERVAL_SECONDS

    @staticmethod
    def _run_two_iterations_at_four(mgr, curation_pending: bool, now=None, last_run=None):
        """Two ticks of the periodic loop at `now` (04:05 by default) the same day, night mode
        on so nothing but the curation slot runs, the newest dream journal dated `last_run`;
        returns how often the nightly curation ran and how often the first-run stage was
        consulted."""
        from datetime import datetime as real_datetime
        frozen = now or real_datetime(2026, 9, 15, 4, 5)

        class FrozenDatetime:
            @staticmethod
            def now():
                return frozen

        iteration = [0]

        def patched_sleep(seconds):
            iteration[0] += 1
            if iteration[0] >= 2:
                mgr.running = False

        with patch('assistant.agents.AutonomousActionManager.datetime', FrozenDatetime), \
             patch('assistant.FirstRun.curation_pending', return_value=curation_pending) as pending, \
             patch('assistant.agents.AutonomousActionManager.time.sleep', side_effect=patched_sleep), \
             patch('assistant.agents.AutonomousActionManager.LongTermMemoryCurator.last_run_at',
                   return_value=last_run), \
             patch.object(mgr, '_run_memory_curation') as curation:
            mgr._run_periodic_check()
            for thread in threading.enumerate():
                if thread.name == "MemoryCuration":
                    thread.join()
        mgr.running = True  # restore
        return curation.call_count, pending.call_count

    @patch('assistant.agents.AutonomousActionManager.create_llm')
    def test_nightly_curation_runs_once_at_four(self, mock_claude):
        mock_claude.return_value = Mock()
        mgr = AutonomousActionManager.get_instance(make_mock_prompt_manager(night=True), test_mode=True)
        assert self._run_two_iterations_at_four(mgr, curation_pending=False) == (1, 1)

    @patch('assistant.agents.AutonomousActionManager.create_llm')
    def test_a_plan_near_its_limit_holds_the_nightly_curation_without_spending_the_night(self, mock_claude):
        """Held on both rounds it does not run, and whether it is due is not even looked up."""
        mock_claude.return_value = Mock()
        mgr = AutonomousActionManager.get_instance(make_mock_prompt_manager(night=True), test_mode=True)
        with self._plan_hold(self.HOLD):
            assert self._run_two_iterations_at_four(mgr, curation_pending=False) == (0, 0)

    @patch('assistant.agents.AutonomousActionManager.create_llm')
    def test_a_curation_the_plan_held_runs_the_next_time_round(self, mock_claude):
        """The hold must not count as the night's run: the window resets within hours."""
        mock_claude.return_value = Mock()
        mgr = AutonomousActionManager.get_instance(make_mock_prompt_manager(night=True), test_mode=True)
        with self._plan_hold(self.HOLD, None):
            assert self._run_two_iterations_at_four(mgr, curation_pending=False) == (1, 1)

    @patch('assistant.agents.AutonomousActionManager.create_llm')
    def test_a_restart_after_four_still_curates_the_night(self, mock_claude):
        """Regression for 2026-10-14: the nightly update restarted the server at 04:05, the old
        process's tick in the 4 o'clock hour never came and the new one's first tick was at
        05:00 — with an hour-equals-four trigger the night was lost. Yesterday's journal is
        what a process that boots after the hour finds, and it runs the curation."""
        from datetime import datetime as real_datetime
        mock_claude.return_value = Mock()
        mgr = AutonomousActionManager.get_instance(make_mock_prompt_manager(night=True), test_mode=True)
        ran, _ = self._run_two_iterations_at_four(mgr, curation_pending=False, now=real_datetime(2026, 9, 15, 5, 0),
                                                  last_run=real_datetime(2026, 9, 14, 4, 31))
        assert ran == 1

    @patch('assistant.agents.AutonomousActionManager.create_llm')
    def test_a_restart_after_the_night_s_curation_does_not_curate_again(self, mock_claude):
        """The journal written at 04:31 says the night is done; a process booting at 05:00 leaves
        the bank alone instead of curating the same period twice."""
        from datetime import datetime as real_datetime
        mock_claude.return_value = Mock()
        mgr = AutonomousActionManager.get_instance(make_mock_prompt_manager(night=True), test_mode=True)
        ran, pending = self._run_two_iterations_at_four(mgr, curation_pending=False,
                                                        now=real_datetime(2026, 9, 15, 5, 0),
                                                        last_run=real_datetime(2026, 9, 15, 4, 31))
        assert (ran, pending) == (0, 0)

    @patch('assistant.agents.AutonomousActionManager.create_llm')
    def test_a_curation_before_four_does_not_count_for_the_night(self, mock_claude):
        """A journal from 02:00 is an explicit run over some period, not the night's: the 04:00
        slot still runs."""
        from datetime import datetime as real_datetime
        mock_claude.return_value = Mock()
        mgr = AutonomousActionManager.get_instance(make_mock_prompt_manager(night=True), test_mode=True)
        ran, _ = self._run_two_iterations_at_four(mgr, curation_pending=False,
                                                  last_run=real_datetime(2026, 9, 15, 2, 0))
        assert ran == 1

    @patch('assistant.agents.AutonomousActionManager.create_llm')
    def test_nightly_curation_waits_for_the_first_run_pipeline(self, mock_claude):
        """While the first-run pipeline's feeds catch up for the first bank, the slot is
        skipped, and marked as used for the day so the skip is not re-evaluated every tick."""
        mock_claude.return_value = Mock()
        mgr = AutonomousActionManager.get_instance(make_mock_prompt_manager(night=True), test_mode=True)
        assert self._run_two_iterations_at_four(mgr, curation_pending=True) == (0, 1)

    @patch('assistant.agents.AutonomousActionManager.create_llm')
    def test_scheduled_wakeup_fires_at_night(self, mock_claude):
        """Issue #119: a wake-up is a minute the LLM asked for, like a watch item's due time —
        dropping it under Night mode lost it for good, with no retry in the morning."""
        mock_llm = Mock()
        mock_claude.return_value = mock_llm
        pm = make_mock_prompt_manager(night=True)
        mgr = AutonomousActionManager.get_instance(pm, test_mode=True)

        check_called = threading.Event()

        def patched_activity_check(**kwargs):
            check_called.set()
            return "NO"

        with patch.object(mgr, 'activity_check', side_effect=patched_activity_check), \
             patch.object(mgr, '_remove_wakeup'), \
             patch('assistant.agents.AutonomousActionManager.time.sleep'), \
             patch(THREAD) as thread:
            mgr._start_wakeup_thread({"at": time.time() + 0.01, "scheduled_at": time.time()})
            run_started_thread(thread)

        assert check_called.is_set(), "a scheduled wake-up fires in Night mode too"

    @patch('assistant.agents.AutonomousActionManager.create_llm')
    def test_periodic_check_runs_when_live_state_not_night_despite_stale_prompt(self, mock_claude):
        # The night guard must consult LIVE state (is_night_mode_active), not the
        # frozen prompt bytes. Here the cached prompt still literally contains
        # '"Night": true' (a stale delta-frozen snapshot from before Night turned
        # off) but live state reports day — the periodic check MUST run. Reading the
        # prompt text, as the old code did, would suppress it until the 1h rebuild.
        mock_claude.return_value = Mock()
        pm = make_mock_prompt_manager(prompt='stale snapshot "Night": true', night=False)
        mgr = AutonomousActionManager.get_instance(pm, test_mode=True)

        call_count = [0]

        def patched_sleep(seconds):
            mgr.running = False  # stop after the first iteration's sleep

        def patched_activity_check(**kwargs):
            call_count[0] += 1
            return "NO"

        with patch('assistant.agents.AutonomousActionManager.time.sleep', side_effect=patched_sleep), \
             patch.object(mgr, '_run_memory_curation'), \
             patch.object(mgr, 'activity_check', side_effect=patched_activity_check):
            mgr._run_periodic_check()

        assert call_count[0] == 1, "check must run when live state is not Night, even if prompt text is stale"
        mgr.running = True  # restore

    @patch('assistant.agents.AutonomousActionManager.create_llm')
    def test_scheduled_wakeup_runs_when_live_state_not_night_despite_stale_prompt(self, mock_claude):
        # Same invariant for the scheduled-wakeup path (line 392): a stale prompt
        # snapshot saying Night must not block a wakeup once live state is day.
        mock_claude.return_value = Mock()
        pm = make_mock_prompt_manager(prompt='stale "Night": true snapshot', night=False)
        mgr = AutonomousActionManager.get_instance(pm, test_mode=True)

        check_called = threading.Event()

        def patched_activity_check(**kwargs):
            check_called.set()
            return "NO"

        with patch.object(mgr, 'activity_check', side_effect=patched_activity_check), \
             patch.object(mgr, '_remove_wakeup'), \
             patch('assistant.agents.AutonomousActionManager.time.sleep'), \
             patch(THREAD) as thread:
            mgr._start_wakeup_thread({"at": time.time() + 0.01, "scheduled_at": time.time()})
            run_started_thread(thread)

        assert check_called.is_set(), "wakeup must run when live state is not Night, even with stale prompt text"

    @patch('assistant.agents.AutonomousActionManager.create_llm')
    def test_activity_check_strips_thinking_before_command_processing(self, mock_claude):
        """Commands inside <thinking> tags must not be executed (commit b6ded170).
        E.g. if the LLM thinks about 'turn_on(kitchen)' inside thinking tags,
        it should not actually trigger that command."""
        mock_llm = Mock()
        mock_llm.think_with_messages.return_value = (
            "<thinking>I could turn_on(kitchen) but I won't</thinking>\n"
            "Everything looks good, no action needed"
        )
        mock_claude.return_value = mock_llm
        pm = make_mock_prompt_manager()
        mgr = AutonomousActionManager.get_instance(pm, test_mode=True)

        with patch('assistant.commands.CommandProcessor.CommandProcessor') as mock_cp:
            mock_cp_inst = Mock()
            mock_cp_inst.command_queue = queue.Queue()
            mock_cp_inst.command_being_processed = False
            mock_cp_inst.command_running_in_background = False
            mock_cp_inst.command_reply = None
            mock_cp_inst.flush_buffer.return_value = None
            processed_tokens = []

            def track_process(token, dm):
                processed_tokens.append(token)
                return token
            mock_cp_inst.process.side_effect = track_process
            mock_cp.return_value = mock_cp_inst

            mgr.activity_check(prompt="test prompt")

        # The tokens fed to process() must NOT contain the thinking content
        all_text = "".join(processed_tokens)
        assert "turn_on(kitchen)" not in all_text
        assert "I could" not in all_text
        # But the actual response text should be there
        assert "looks" in all_text or "good" in all_text

    @patch('assistant.agents.AutonomousActionManager.create_llm')
    def test_activity_check_yields_nothing_when_lock_held(self, mock_claude):
        """A check that cannot get the lock does nothing — an empty result, no commands."""
        mock_claude.return_value = Mock()
        pm = make_mock_prompt_manager()
        mgr = AutonomousActionManager.get_instance(pm, test_mode=True)

        mock_lock = Mock()
        mock_lock.acquire.return_value = False
        mgr.activity_check_lock = mock_lock
        result = mgr.activity_check(prompt="test")
        assert result == ""

    def test_join_queue_with_timeout_returns_on_undrained_queue(self):
        q = queue.Queue()
        q.put("task")
        # queue has unfinished_tasks=1, never calling task_done -> should timeout, not hang
        AutonomousActionManager._join_queue_with_timeout(q, timeout=0.02)
        assert q.unfinished_tasks == 1

    @patch('assistant.agents.AutonomousActionManager.create_llm')
    def test_run_memory_curation_error_handling(self, mock_claude):
        mock_claude.return_value = Mock()
        pm = make_mock_prompt_manager()
        manager = AutonomousActionManager.get_instance(pm, test_mode=True)

        with patch('assistant.agents.AutonomousActionManager.LongTermMemoryCurator',
                   side_effect=RuntimeError("curation failed")):
            # Should not raise
            manager._run_memory_curation()

    @pytest.mark.parametrize("ran, reported", [({'interaction_count': 3}, [(3, 16, 2, 1, 2, 5)]), (None, [])])
    @patch('assistant.agents.AutonomousActionManager.create_llm')
    def test_a_curation_that_ran_reports_the_memory_size_and_a_skipped_one_does_not(self, mock_claude, ran, reported):
        mock_claude.return_value = Mock()
        manager = AutonomousActionManager.get_instance(make_mock_prompt_manager(), test_mode=True)
        module = 'assistant.agents.AutonomousActionManager'
        with patch(f'{module}.LongTermMemoryCurator.run', return_value=ran), \
             patch(f'{module}.MemoryFile.read', return_value="Marcus likes\ntea"), \
             patch(f'{module}.WatchList.items', return_value=[Mock(), Mock()]), \
             patch(f'{module}.Procedures.names', return_value=["descale-the-kettle"]), \
             patch(f'{module}.Memos.names', return_value=["wine-list", "ski-trip"]), \
             patch(f'{module}.Memos.read', side_effect=["Barolo and Rioja", "Hotel Example", None]), \
             patch(f'{module}.Telemetry') as telemetry:
            manager._run_memory_curation()
        assert [c.args for c in telemetry.get_instance().memory_size.call_args_list] == reported


@pytest.mark.unit
class TestVisionTierRouting:
    """18fac7aa/dbcc7c7e: a command reply that returns image blocks (e.g. a camera snapshot)
    must reach the vision tier. The autonomous loop runs both its initial check and its
    follow-up call through _llm_for, so an image-bearing message routes to the vision LLM and
    a text-only one stays on the cheaper autonomous LLM. Guards against the regression where
    the follow-up was hardcoded to self.llm and silently skipped the vision model."""

    IMAGE_MESSAGE = {"role": "user", "content": [
        {"type": "text", "text": "here's the snapshot"},
        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "..."}},
    ]}
    TEXT_MESSAGE = {"role": "user", "content": "is anything happening?"}

    @patch('assistant.agents.AutonomousActionManager.create_llm')
    def test_image_bearing_messages_route_to_vision_tier(self, mock_create):
        # First create_llm builds the autonomous tier in __init__; the vision tier is created
        # lazily on the first image-bearing check, so the patch must stay live for both.
        autonomous_llm, vision_llm = Mock(name="autonomous"), Mock(name="vision")
        mock_create.side_effect = [autonomous_llm, vision_llm]
        mgr = AutonomousActionManager.get_instance(make_mock_prompt_manager(), test_mode=True)
        assert mgr._llm_for([self.TEXT_MESSAGE, self.IMAGE_MESSAGE]) is vision_llm

    @patch('assistant.agents.AutonomousActionManager.create_llm')
    def test_text_only_messages_stay_on_autonomous_tier(self, mock_create):
        autonomous_llm = Mock(name="autonomous")
        mock_create.side_effect = [autonomous_llm, Mock(name="vision")]
        mgr = AutonomousActionManager.get_instance(make_mock_prompt_manager(), test_mode=True)
        assert mgr._llm_for([self.TEXT_MESSAGE]) is autonomous_llm

    @patch('assistant.agents.AutonomousActionManager.create_llm')
    def test_vision_llm_is_built_once_and_reused(self, mock_create):
        vision_llm = Mock(name="vision")
        mock_create.side_effect = [Mock(name="autonomous"), vision_llm]
        mgr = AutonomousActionManager.get_instance(make_mock_prompt_manager(), test_mode=True)
        assert mgr._llm_for([self.IMAGE_MESSAGE]) is vision_llm
        assert mgr._llm_for([self.IMAGE_MESSAGE]) is vision_llm  # cached, not rebuilt
        vision_llm.initialize.assert_called_once()


class TestCadenceAcrossRestarts:
    """The first periodic check of a process is an interval after the last one of the process
    before: on 2026-10-20 four restarts between two checks put them 97 minutes apart, past the
    hour the prompt prefix stays cached, and the check re-wrote the whole prefix."""

    NOW = 1_000_000.0

    def test_first_check_is_an_interval_after_the_recorded_one_not_after_boot(self):
        AutonomousActionManager._write_last_check(self.NOW - 1200)
        assert AutonomousActionManager._first_check_at(self.NOW) == self.NOW - 1200 + PERIODIC_CHECK_INTERVAL_SECONDS

    def test_a_record_older_than_an_interval_fires_after_the_startup_grace(self):
        AutonomousActionManager._write_last_check(self.NOW - 2 * PERIODIC_CHECK_INTERVAL_SECONDS)
        assert AutonomousActionManager._first_check_at(self.NOW) == self.NOW + MISSED_WAKEUP_STARTUP_GRACE_SECONDS

    def test_without_a_record_the_interval_counts_from_boot(self):
        assert AutonomousActionManager._first_check_at(self.NOW) == self.NOW + PERIODIC_CHECK_INTERVAL_SECONDS

    def test_a_corrupt_record_counts_as_none(self):
        from assistant.agents import AutonomousActionManager as module
        module.LAST_CHECK_FILE.write_text("{not json")
        assert AutonomousActionManager._first_check_at(self.NOW) == self.NOW + PERIODIC_CHECK_INTERVAL_SECONDS

    @patch('assistant.agents.AutonomousActionManager.create_llm')
    def test_the_loop_records_the_start_of_each_check_it_runs(self, mock_claude):
        """The record is the check's start, the moment the cadence is timed from — not its end."""
        mock_claude.return_value = Mock()
        mgr = AutonomousActionManager.get_instance(make_mock_prompt_manager(), test_mode=True)
        sleeps, _ = TestAutonomousActionManager._run_loop(mgr, iterations=1, check_seconds=600)
        assert AutonomousActionManager._read_last_check() == self.NOW + sleeps[0]


class TestWakeupPersistence:
    """Scheduled wake-ups survive a restart and fire in their turn."""

    @pytest.fixture(autouse=True)
    def use_tmp_schedule_file(self, tmp_path, monkeypatch):
        self.schedule_file = str(tmp_path / "scheduled_wakeups.json")
        monkeypatch.setattr('assistant.agents.AutonomousActionManager.SCHEDULE_FILE', self.schedule_file)

    @staticmethod
    def wakeup(at: float) -> dict:
        return {"at": at, "scheduled_at": at - 600}

    def read(self) -> list:
        with open(self.schedule_file) as f:
            return json.load(f)

    def test_save_wakeup_appends_to_existing(self):
        mgr, _ = make_manager()
        mgr._save_wakeup(self.wakeup(1000.0))
        mgr._save_wakeup(self.wakeup(2000.0))
        assert [w["at"] for w in self.read()] == [1000.0, 2000.0]

    def test_load_wakeups_returns_empty_on_missing_file(self):
        assert AutonomousActionManager._load_wakeups() == []

    def test_load_wakeups_returns_empty_on_corrupt_json(self):
        with open(self.schedule_file, "w") as f:
            f.write("{corrupt json!!")
        assert AutonomousActionManager._load_wakeups() == []

    def test_load_wakeups_reads_the_bare_timestamps_of_the_old_file_shape(self):
        """The oldest file shape holds plain timestamps and the one after it a reason per entry;
        both still restore, the timestamp as its own scheduling time and the reason dropped."""
        with open(self.schedule_file, "w") as f:
            json.dump([6000.0, {"at": 7000.0, "scheduled_at": 6500.0, "reason": "ping Marcus"}], f)
        wakeups = AutonomousActionManager._load_wakeups()
        assert [(w["at"], w["scheduled_at"]) for w in wakeups] == [(6000.0, 6000.0), (7000.0, 6500.0)]
        assert all("reason" not in w for w in wakeups)

    def test_remove_wakeup_deletes_specific_entry(self):
        mgr, _ = make_manager()
        mgr._save_wakeup(self.wakeup(1000.0))
        mgr._save_wakeup(self.wakeup(2000.0))
        mgr._remove_wakeup(1000.0)
        assert [w["at"] for w in self.read()] == [2000.0]

    def test_remove_wakeup_noop_when_not_found(self):
        mgr, _ = make_manager()
        mgr._save_wakeup(self.wakeup(1000.0))
        mgr._remove_wakeup(9999.0)
        assert [w["at"] for w in self.read()] == [1000.0]

    @patch('assistant.agents.AutonomousActionManager.threading.Thread')
    @patch('assistant.agents.AutonomousActionManager.time.time')
    def test_restore_fires_the_wakeups_that_fell_due_while_down_oldest_first_and_keeps_them_on_disk(self, mock_time, mock_thread):
        """Regression for 2026-10-11: a 09:00 reminder was discarded on the evening restart.
        A missed wake-up now fires after startup; it leaves the file only when it has."""
        mock_time.return_value = 5000.0
        with open(self.schedule_file, "w") as f:
            json.dump([self.wakeup(3000.0), self.wakeup(1000.0), self.wakeup(2000.0)], f)

        mgr, _ = make_manager()
        with patch.object(mgr, '_start_wakeup_thread') as mock_start:
            mgr._restore_scheduled_wakeups()
            mock_start.assert_not_called()
        (missed,) = mock_thread.call_args.kwargs["args"]
        assert [w["at"] for w in missed] == [1000.0, 2000.0, 3000.0]
        mock_thread.return_value.start.assert_called_once()
        assert sorted(w["at"] for w in self.read()) == [1000.0, 2000.0, 3000.0]

    @patch('assistant.agents.AutonomousActionManager.threading.Thread')
    @patch('assistant.agents.AutonomousActionManager.time.time')
    def test_restore_tells_a_pending_wakeup_from_a_missed_one(self, mock_time, mock_thread):
        mock_time.return_value = 5000.0
        with open(self.schedule_file, "w") as f:
            json.dump([self.wakeup(4000.0), self.wakeup(6000.0)], f)

        mgr, _ = make_manager()
        with patch.object(mgr, '_start_wakeup_thread') as mock_start:
            mgr._restore_scheduled_wakeups()
            assert [c.args[0]["at"] for c in mock_start.call_args_list] == [6000.0]
        (missed,) = mock_thread.call_args.kwargs["args"]
        assert [w["at"] for w in missed] == [4000.0]

    @patch('assistant.agents.AutonomousActionManager.MISSED_WAKEUP_STARTUP_GRACE_SECONDS', 0)
    def test_missed_wakeups_run_one_after_the_other_each_leaving_the_file_as_it_fires(self):
        now = time.time()
        missed = [self.wakeup(now - 7200), self.wakeup(now - 600)]
        for w in missed:
            self._save(w)
        mgr, _ = make_manager()
        mgr.running = True
        mgr.prompt_manager.is_night_mode_active.return_value = False
        on_disk_when_fired = []

        def check(wakeup=None):
            on_disk_when_fired.append((wakeup["at"], wakeup["missed"], [w["at"] for w in self.read()]))
            return ""

        with patch.object(mgr, 'is_user_interaction_active', return_value=False), \
             patch.object(mgr, 'activity_check', side_effect=check):
            mgr._fire_missed_wakeups(missed)
        first, second = (w["at"] for w in missed)
        assert on_disk_when_fired == [(first, True, [second]), (second, True, [])]

    @patch('assistant.agents.AutonomousActionManager.MISSED_WAKEUP_STARTUP_GRACE_SECONDS', 0)
    def test_a_missed_wakeup_fires_at_night_like_one_on_time(self):
        now = time.time()
        wakeup = self.wakeup(now - 600)
        self._save(wakeup)
        mgr, _ = make_manager()
        mgr.running = True
        mgr.prompt_manager.is_night_mode_active.return_value = True
        with patch.object(mgr, 'is_user_interaction_active', return_value=False), \
             patch.object(mgr, 'activity_check') as check:
            mgr._fire_missed_wakeups([wakeup])
            check.assert_called_once()
        assert self.read() == []

    @patch('assistant.agents.AutonomousActionManager.MISSED_WAKEUP_STARTUP_GRACE_SECONDS', 0)
    def test_one_failing_missed_check_does_not_stop_the_next(self):
        now = time.time()
        missed = [self.wakeup(now - 1200), self.wakeup(now - 600)]
        mgr, _ = make_manager()
        mgr.running = True
        mgr.prompt_manager.is_night_mode_active.return_value = False
        with patch.object(mgr, 'is_user_interaction_active', return_value=False), \
             patch.object(mgr, 'activity_check', side_effect=[RuntimeError("API down"), ""]) as check:
            mgr._fire_missed_wakeups(missed)
        assert [c.kwargs["wakeup"]["at"] for c in check.call_args_list] == [w["at"] for w in missed]

    @patch('assistant.agents.AutonomousActionManager.MISSED_WAKEUP_STARTUP_GRACE_SECONDS', 0)
    @patch('assistant.agents.AutonomousActionManager.SCHEDULED_WAKEUP_QUIET_PERIOD_SECONDS', 0)
    def test_a_missed_wakeup_waits_until_the_user_is_done_like_one_on_time(self):
        """Startup is when the user is likely talking to the server: a missed wake-up goes through
        the same gate as a timely one — held back while a request is in flight or just ended, then
        fired once, not skipped."""
        now = time.time()
        wakeup = self.wakeup(now - 600)
        mgr, _ = make_manager()
        mgr.running = True
        mgr.prompt_manager.is_night_mode_active.return_value = False
        busy = iter([True, True, False])
        with patch.object(mgr, 'is_user_interaction_active', side_effect=lambda *_: next(busy)) as asked, \
             patch.object(mgr, 'activity_check', return_value="") as check:
            mgr._fire_missed_wakeups([wakeup])
        assert asked.call_count == 3
        check.assert_called_once()
        assert check.call_args.kwargs["wakeup"]["at"] == wakeup["at"]

    @patch('assistant.agents.AutonomousActionManager.MISSED_WAKEUP_STARTUP_GRACE_SECONDS', 0)
    def test_a_shutdown_between_two_missed_wakeups_leaves_the_unfired_one_for_the_next_start(self):
        """Each missed wake-up leaves the file only as its own turn comes, so a stop after the
        first has fired keeps the second on disk — the next startup finds it and fires it."""
        now = time.time()
        missed = [self.wakeup(now - 1200), self.wakeup(now - 600)]
        for w in missed:
            self._save(w)
        mgr, _ = make_manager()
        mgr.running = True
        mgr.prompt_manager.is_night_mode_active.return_value = False

        def check_then_stop(wakeup=None):
            mgr.running = False
            return ""

        with patch.object(mgr, 'is_user_interaction_active', return_value=False), \
             patch.object(mgr, 'activity_check', side_effect=check_then_stop) as check:
            mgr._fire_missed_wakeups(missed)
        assert [c.kwargs["wakeup"]["at"] for c in check.call_args_list] == [missed[0]["at"]]
        assert [w["at"] for w in self.read()] == [missed[1]["at"]]

    def _save(self, wakeup: dict):
        AutonomousActionManager._write_wakeups(AutonomousActionManager._load_wakeups() + [wakeup])

    @patch('assistant.agents.AutonomousActionManager.threading.Thread')
    @patch('assistant.agents.AutonomousActionManager.time.time')
    def test_restore_reschedules_the_pending_wakeups_and_leaves_the_file_alone(self, mock_time, _thread):
        mock_time.return_value = 5000.0
        with open(self.schedule_file, "w") as f:
            json.dump([self.wakeup(1000.0), self.wakeup(6000.0), self.wakeup(7000.0)], f)

        mgr, _ = make_manager()
        with patch.object(mgr, '_start_wakeup_thread') as mock_start:
            mgr._restore_scheduled_wakeups()
            assert [c.args[0]["at"] for c in mock_start.call_args_list] == [6000.0, 7000.0]
        assert [w["at"] for w in self.read()] == [1000.0, 6000.0, 7000.0]

    def test_schedule_persists_the_wakeup_and_hands_it_to_its_thread(self):
        mgr, _ = make_manager()
        with patch.object(mgr, '_start_wakeup_thread') as mock_start:
            mgr.schedule(5)
        (wakeup,) = mock_start.call_args.args
        assert 290 < wakeup["at"] - wakeup["scheduled_at"] < 310
        assert self.read() == [wakeup]


class TestWakeupLateness:
    """A wake-up that fires long after its time tells the LLM so, and why."""

    def test_an_on_time_wakeup_carries_no_lateness(self):
        now = time.time()
        note = AutonomousActionManager._wakeup_note({"at": now - 5, "scheduled_at": now - 605})
        assert time.strftime("%H:%M", time.localtime(now - 605)) in note and "late" not in note

    def test_a_missed_wakeup_says_the_server_was_down_and_how_long_ago_it_was_due(self):
        now = time.time()
        due = now - 11 * 3600 - 20 * 60
        note = AutonomousActionManager._wakeup_note({"at": due, "scheduled_at": due - 3600, "missed": True})
        assert "11 h 20 min late" in note and "server was down" in note
        assert time.strftime("%Y-%m-%d %H:%M", time.localtime(due)) in note

    def test_a_wakeup_held_back_by_the_user_says_so_instead(self):
        now = time.time()
        note = AutonomousActionManager._wakeup_note({"at": now - 900, "scheduled_at": now - 1800})
        assert "15 min late" in note and "server was down" not in note

    @pytest.mark.parametrize("seconds, text", [(90, "1 min"), (3 * 3600 + 5 * 60, "3 h 5 min"), (26 * 3600 + 59, "1 d 2 h")])
    def test_lateness_reads_in_the_largest_fitting_unit(self, seconds, text):
        from assistant.agents.AutonomousActionManager import _describe_duration
        assert _describe_duration(seconds) == text


class TestScheduledWakeupNote:
    """The check a scheduled wake-up triggers is told what it was scheduled for: the exchange
    that scheduled it may have been trimmed from the history window by the time it fires."""

    @patch('assistant.agents.AutonomousActionManager.create_llm')
    def test_wake_thread_passes_its_entry_to_the_check(self, mock_claude):
        mock_claude.return_value = Mock()
        mgr = AutonomousActionManager.get_instance(make_mock_prompt_manager(night=False), test_mode=True)
        wakeup = {"at": time.time() + 0.01, "scheduled_at": time.time()}
        seen = {}

        def capture(*args, **kwargs):
            seen.update(kwargs)
            return "NO"

        with patch.object(mgr, 'activity_check', side_effect=capture), \
             patch.object(mgr, '_remove_wakeup'), \
             patch('assistant.agents.AutonomousActionManager.time.sleep'), \
             patch(THREAD) as thread:
            mgr._start_wakeup_thread(wakeup)
            run_started_thread(thread)
        assert seen["wakeup"] is wakeup

    @staticmethod
    def manager_recording_its_prompt():
        """A manager whose LLM answers NO and whose saved prompt (what was sent) is captured."""
        pm = make_mock_prompt_manager()
        saved = {}
        pm.save_prompt_to_file.side_effect = lambda msgs: saved.update(m=list(msgs))
        mgr, mock_llm = make_manager(prompt_manager=pm)
        mock_llm.handles_thinking_internally.return_value = True
        mock_llm.think_with_messages.return_value = "NO"
        return mgr, saved

    @pytest.fixture(autouse=True)
    def idle_command_processor(self):
        with patch('assistant.commands.CommandProcessor.CommandProcessor') as mock_cp:
            inst = Mock()
            inst.command_queue = queue.Queue()
            inst.command_being_processed = False
            inst.command_running_in_background = False
            inst.command_reply = None
            inst.flush_buffer.return_value = None
            inst.process.return_value = None
            mock_cp.return_value = inst
            yield

    def test_check_prompt_ends_with_when_the_wakeup_was_scheduled_and_nothing_of_why(self):
        """Regression for 2026-10-11: the wake-up's reason, handed back as an instruction, had the
        check remind the user of a task he had closed five hours earlier. A reason an older
        version stored stays out of the prompt."""
        mgr, saved = self.manager_recording_its_prompt()
        scheduled_at = time.time() - 3600

        mgr.activity_check(wakeup={"at": time.time(), "scheduled_at": scheduled_at,
                                   "reason": "remind Marcus to read the water meter"})

        last = saved["m"][-1]
        assert last["role"] == "user"
        assert time.strftime("%H:%M", time.localtime(scheduled_at)) in last["content"]
        assert "water meter" not in last["content"]
        assert last["content"].index("AUTONOMOUS ACTION CHECK") < last["content"].index("SCHEDULED WAKE-UP")

    def test_check_without_a_wakeup_carries_no_wakeup_note(self):
        mgr, saved = self.manager_recording_its_prompt()

        mgr.activity_check()

        assert "SCHEDULED WAKE-UP" not in saved["m"][-1]["content"]


class TestRoundNote:
    """A round of the check that got a command result leaves a `command` row in the history in
    its place. Regression for 2026-11-09: the rounds were stored as back-to-back assistant rows,
    the rendering coalesced them into one reply, and the model later read its own posted
    heads-up as a reply that ran on past the fetch before any result existed — and retracted
    real numbers as invented."""

    @staticmethod
    def two_round_check(first: str, second: str, executed: list[str]):
        """A check whose first reply runs a command answered with a result and whose second
        reply ends it; the history writes are recorded in order as (kind, text)."""
        pm = make_mock_prompt_manager()
        writes = []
        pm.update_history.side_effect = lambda *a, **k: writes.append(("assistant", a[2]))
        pm.add_command_result.side_effect = lambda text, **k: writes.append(("command", text))
        mgr, mock_llm = make_manager(prompt_manager=pm)
        mgr.test_mode = False
        mock_llm.handles_thinking_internally.return_value = False
        mock_llm.think_with_messages.side_effect = [first, second]

        inst = Mock()
        inst.command_queue = queue.Queue()
        inst.command_being_processed = False
        inst.command_running_in_background = False
        inst.flush_buffer.return_value = None
        inst.executed_commands = []

        def process(text, _dialog):
            if "load_toolkit" in text:
                inst.command_reply = "result:\n# Toolkit: weather\nforecast 5°C, overcast"
                inst.executed_commands.extend(executed)
            return None

        inst.command_reply = None
        inst.process.side_effect = process
        inst.clear_command_reply.side_effect = lambda: setattr(inst, "command_reply", None)
        with patch('assistant.commands.CommandProcessor.CommandProcessor', return_value=inst):
            mgr.activity_check()
        return writes

    def test_the_note_stands_between_the_two_replies_and_names_what_ran(self):
        writes = self.two_round_check(
            "<thinking>Monday, bike day</thinking>load_toolkit(weather)",
            "post_message(owner, Dry ride this morning)\nNO",
            ["load_toolkit(weather)"])

        assert [kind for kind, _ in writes] == ["command", "assistant", "command", "assistant"]
        assert "load_toolkit(weather)" in writes[2][1]
        assert "forecast" not in writes[2][1], "the note stands in for the result, it does not carry it"
        assert "post_message" in writes[3][1]

    def test_the_rows_of_a_check_open_with_a_user_side_row_that_says_whose_they_are(self):
        """2026-11-16: a check's first reply was a bare assistant row, and the chat turn after
        it took the check's commands for its own."""
        writes = self.two_round_check("load_toolkit(weather)", "post_message(owner, Dry ride)\nNO",
                                      ["load_toolkit(weather)"])

        assert writes[0][0] == "command"
        assert "Autonomous check" in writes[0][1]
        assert sum("background check" in text for _, text in writes) == 1, "one opening per check"

    def test_a_check_with_nothing_to_do_leaves_no_opening_row(self):
        pm = make_mock_prompt_manager()
        mgr, mock_llm = make_manager(prompt_manager=pm)
        mock_llm.think_with_messages.return_value = "NO"

        mgr.activity_check("p")

        pm.add_command_result.assert_not_called()
        pm.update_history.assert_not_called()

    def test_the_first_round_keeps_its_thinking_like_the_later_rounds(self):
        writes = self.two_round_check(
            "<thinking>Monday, bike day</thinking>load_toolkit(weather)",
            "<thinking>dry</thinking>post_message(owner, Dry ride)\nNO",
            ["load_toolkit(weather)"])

        assert "bike day" in writes[1][1]
        assert "dry" in writes[3][1]

    def test_the_note_cuts_long_parameters_and_is_never_a_toolkit_load(self):
        from assistant.commands.Toolkits import loaded_name
        text = "Good morning, the forecast says it stays dry until the afternoon so the bike is fine"
        note = AutonomousActionManager._round_note(["load_toolkit(weather)", f"post_message(owner, {text})"])

        assert "load_toolkit(weather)" in note
        assert "post_message(owner, Good morning" in note
        assert text not in note
        assert loaded_name(note) is None
        assert loaded_name(AutonomousActionManager._round_note([])) is None

    def test_a_round_whose_commands_all_failed_still_leaves_a_note(self):
        """A command that returned an error is not in the processor's executed record, but
        its error was the round's result and the next reply answered it."""
        note = AutonomousActionManager._round_note([])
        assert "Autonomous check" in note

class TestDueWatcher:
    """A watch item's due time (or a cadence shorter than the periodic interval) wakes a check of
    its own, once per moment; what the LLM then does with the item is its own business, and an
    item left alone comes back with the periodic checks. Regression for 2026-10-11: a reminder
    lived in a timer with no link to the task, so closing the task could not call it off."""

    @pytest.fixture(autouse=True)
    def watch_dir(self, tmp_path, monkeypatch):
        self.wl = tmp_path / "watchlist"
        monkeypatch.setattr(WatchList, "WATCHLIST_DIR", self.wl)
        monkeypatch.setattr(WatchList, "LOG_DIR", tmp_path / "log")

    @staticmethod
    def manager(night: bool = False, busy: bool = False):
        AutonomousActionManager.reset_instance()
        mgr, _ = make_manager(prompt_manager=make_mock_prompt_manager(night=night))
        mgr.is_user_interaction_active = Mock(return_value=busy)
        mgr.activity_check = Mock(return_value="NO")
        return mgr

    def watch(self, name: str, due: str, checked: str = "2026-10-11 12:00"):
        """An item saved as if looked at at `checked` — a save stamps the real time, which is
        after every moment the tests name."""
        WatchList.save(name, "read it and report", due)
        self.stamp_checked(name, checked)

    def stamp_checked(self, name: str, checked: str):
        path = self.wl / f"{WatchList.slug(name)}.md"
        path.write_text("\n".join(f"Checked: {checked}" if l.startswith("Checked:") else l
                                  for l in path.read_text().splitlines()) + "\n")

    def test_a_due_time_fires_a_check_once_it_is_reached_and_only_once(self):
        self.watch("water-meter", "2026-10-11 17:00")
        mgr = self.manager()
        assert mgr._poll_due(datetime(2026, 10, 11, 16, 59)) is False
        assert mgr._poll_due(datetime(2026, 10, 11, 17, 0)) is True
        assert mgr._poll_due(datetime(2026, 10, 11, 17, 1)) is False
        (call,) = mgr.activity_check.call_args_list
        assert [(item.name, moment) for item, moment in call.kwargs["due"]] == [("water-meter", datetime(2026, 10, 11, 17, 0))]

    def test_a_due_time_whose_check_raised_fires_again_at_the_next_read(self):
        """2026-11-27: the LLM refused the 07:00 check of a defrost and the moment stayed fired."""
        self.watch("water-meter", "2026-10-11 17:00")
        mgr = self.manager()
        mgr.activity_check.side_effect = [ConnectionError("LLM out of reach"), "NO"]
        with pytest.raises(ConnectionError):
            mgr._poll_due(datetime(2026, 10, 11, 17, 0))
        assert mgr._poll_due(datetime(2026, 10, 11, 17, 1)) is True
        assert mgr._poll_due(datetime(2026, 10, 11, 17, 2)) is False
        assert mgr.activity_check.call_count == 2

    def test_a_due_time_whose_check_keeps_raising_is_given_up(self):
        self.watch("water-meter", "2026-10-11 17:00")
        mgr = self.manager()
        mgr.activity_check.side_effect = ConnectionError("LLM out of reach")
        fired = 0
        for minute in range(DUE_CHECK_ATTEMPTS + 3):
            try:
                mgr._poll_due(datetime(2026, 10, 11, 17, minute))
            except ConnectionError:
                fired += 1
        assert fired == mgr.activity_check.call_count == DUE_CHECK_ATTEMPTS

    def test_an_item_with_a_due_time_and_a_short_cadence_fires_each_moment_once(self):
        # Both moments are reached at once; remembering one per item made the other fire again
        # every poll until the item was stamped.
        WatchList.save("water-meter", "read it and report", "2026-10-11 17:00", every="20m")
        self.stamp_checked("water-meter", "2026-10-11 12:00")
        mgr = self.manager()
        assert mgr._poll_due(datetime(2026, 10, 11, 17, 0)) is True
        assert mgr._poll_due(datetime(2026, 10, 11, 17, 1)) is False
        assert mgr._poll_due(datetime(2026, 10, 11, 17, 2)) is False
        (call,) = mgr.activity_check.call_args_list
        assert sorted(moment for _, moment in call.kwargs["due"]) == [datetime(2026, 10, 11, 12, 20),
                                                                      datetime(2026, 10, 11, 17, 0)]

    def test_a_reached_due_time_waits_for_a_curation_span_to_finish(self):
        # A backfill's first chunks save the watch items of weeks ago; the later chunks settle them.
        self.watch("water-meter", "2026-10-11 17:00")
        mgr = self.manager()
        with patch.object(LongTermMemoryCurator, "backfilling", return_value=True):
            assert mgr._poll_due(datetime(2026, 10, 11, 17, 0)) is False
        mgr.activity_check.assert_not_called()
        assert mgr._poll_due(datetime(2026, 10, 11, 17, 1)) is True

    def test_a_check_during_a_curation_span_carries_no_due_items(self):
        self.watch("water-meter", "2026-10-11 17:00")
        llm = Mock()
        llm.handles_thinking_internally.return_value = True
        with patch.object(LongTermMemoryCurator, "backfilling", return_value=True):
            during = AutonomousActionManager._action_prompt(llm)
        assert "water-meter" not in during
        assert "water-meter" in AutonomousActionManager._action_prompt(llm)

    def test_a_bare_due_date_fires_nothing(self):
        WatchList.save("sofa-delivery", "on its way", "2026-10-11")
        mgr = self.manager()
        assert mgr._poll_due(datetime(2026, 10, 12, 9, 0)) is False
        mgr.activity_check.assert_not_called()

    def test_a_new_due_time_on_the_same_item_fires_again(self):
        self.watch("water-meter", "2026-10-11 17:00")
        mgr = self.manager()
        mgr._poll_due(datetime(2026, 10, 11, 17, 0))
        self.watch("water-meter", "2026-10-11 19:00", checked="2026-10-11 17:05")
        assert mgr._poll_due(datetime(2026, 10, 11, 18, 0)) is False
        assert mgr._poll_due(datetime(2026, 10, 11, 19, 0)) is True
        assert mgr.activity_check.call_count == 2

    def test_a_deleted_item_fires_nothing(self):
        self.watch("water-meter", "2026-10-11 17:00")
        WatchList.delete("water-meter", "done")
        mgr = self.manager()
        assert mgr._poll_due(datetime(2026, 10, 11, 17, 0)) is False

    def test_a_restart_fires_a_reached_moment_again(self):
        """Nothing but the item file persists: a moment reached while the server was down, or
        fired by the process before it, fires once more on the new process."""
        self.watch("water-meter", "2026-10-11 17:00")
        self.manager()._poll_due(datetime(2026, 10, 11, 17, 0))
        assert self.manager()._poll_due(datetime(2026, 10, 11, 23, 0)) is True

    def test_a_due_time_fires_in_night_mode(self):
        """Regression for issue #119: a one-off check the owner asked for at 06:15 was held
        every minute until the owner got up and asked at 06:49 — a due time is a clock time
        the user asked for, and Night mode is no reason to miss it."""
        self.watch("airport-departures", "2026-10-25 06:15")
        mgr = self.manager(night=True)
        assert mgr._poll_due(datetime(2026, 10, 25, 6, 14)) is False
        assert mgr._poll_due(datetime(2026, 10, 25, 6, 15)) is True
        assert mgr._poll_due(datetime(2026, 10, 25, 6, 16)) is False, "fired once, night or not"
        (call,) = mgr.activity_check.call_args_list
        assert [(item.name, moment) for item, moment in call.kwargs["due"]] == [("airport-departures", datetime(2026, 10, 25, 6, 15))]

    def test_a_bare_due_date_wakes_the_check_once_on_its_morning(self):
        """An item that only waits for its date has no cadence and no time: the date itself is
        the one moment the watcher has for it, and the check is told a date was reached —
        not that a cadence poll is due."""
        self.watch("sofa-delivery", "2026-10-25", checked="2026-10-20 12:00")
        morning = WatchList.due_moment(WatchList.get("sofa-delivery"))
        mgr = self.manager()
        assert mgr._poll_due(datetime(2026, 10, 25, 0, 30)) is False, "the date has come, its morning has not"
        assert mgr._poll_due(morning - timedelta(minutes=1)) is False
        assert mgr._poll_due(morning) is True
        assert mgr._poll_due(morning + timedelta(minutes=1)) is False
        (call,) = mgr.activity_check.call_args_list
        assert [(item.name, moment) for item, moment in call.kwargs["due"]] == [("sofa-delivery", morning)]
        note = AutonomousActionManager._due_note(call.kwargs["due"], now=morning + timedelta(hours=3))
        assert "sofa-delivery" in note and "2026-10-25" in note and "3 h" in note and "every" not in note

    def test_a_bare_due_date_looked_at_after_its_morning_wakes_nothing(self):
        self.watch("sofa-delivery", "2026-10-25", checked="2026-10-25 10:30")
        mgr = self.manager()
        assert mgr._poll_due(datetime(2026, 10, 25, 13, 0)) is False
        mgr.activity_check.assert_not_called()

    def test_night_mode_leaves_a_cadence_poll_for_the_morning(self):
        WatchList.save("car-arrival", "waiting for the car", None, every="3m")
        checked = WatchList.stamp(WatchList.get("car-arrival").checked)
        mgr = self.manager(night=True)
        assert mgr._poll_due(checked + timedelta(minutes=3)) is False
        assert mgr._poll_due(checked + timedelta(hours=5)) is False
        mgr.prompt_manager.is_night_mode_active.return_value = False
        assert mgr._poll_due(checked + timedelta(hours=8)) is True

    def test_at_night_an_item_s_due_time_fires_alone_and_its_cadence_poll_waits(self):
        WatchList.save("water-meter", "read it and report", "2026-10-11 05:00", every="20m")
        self.stamp_checked("water-meter", "2026-10-11 00:00")
        mgr = self.manager(night=True)
        assert mgr._poll_due(datetime(2026, 10, 11, 5, 0)) is True
        (call,) = mgr.activity_check.call_args_list
        assert [moment for _, moment in call.kwargs["due"]] == [datetime(2026, 10, 11, 5, 0)]
        mgr.prompt_manager.is_night_mode_active.return_value = False
        assert mgr._poll_due(datetime(2026, 10, 11, 7, 0)) is True, "the cadence poll held overnight fires in the morning"
        assert [moment for _, moment in mgr.activity_check.call_args_list[1].kwargs["due"]] == [datetime(2026, 10, 11, 0, 20)]

    def test_a_cadence_poll_held_at_night_is_logged_once_not_every_minute(self):
        """The 06:15 item of issue #119 drew 35 identical lines, one per read."""
        WatchList.save("car-arrival", "waiting for the car", None, every="3m")
        checked = WatchList.stamp(WatchList.get("car-arrival").checked)
        mgr = self.manager(night=True)
        with patch("assistant.agents.AutonomousActionManager.info") as log:
            for minute in range(3, 40):
                mgr._poll_due(checked + timedelta(minutes=minute))
            held = [c for c in log.call_args_list if "Night mode" in c.args[0]]
        assert len(held) == 1 and "car-arrival" in held[0].args[0]
        # The morning ends the hold; the next night says it again
        mgr.prompt_manager.is_night_mode_active.return_value = False
        with patch("assistant.agents.AutonomousActionManager.info"):
            mgr._poll_due(checked + timedelta(minutes=40))
        self.stamp_checked("car-arrival", (checked + timedelta(minutes=41)).strftime("%Y-%m-%d %H:%M"))
        mgr.prompt_manager.is_night_mode_active.return_value = True
        with patch("assistant.agents.AutonomousActionManager.info") as log:
            mgr._poll_due(checked + timedelta(minutes=45))
        assert any("Night mode" in c.args[0] for c in log.call_args_list)

    def test_a_due_time_fired_in_night_mode_says_so_in_the_log(self):
        self.watch("airport-departures", "2026-10-25 06:15")
        mgr = self.manager(night=True)
        with patch("assistant.agents.AutonomousActionManager.info") as log:
            mgr._poll_due(datetime(2026, 10, 25, 6, 15))
        lines = [c.args[0] for c in log.call_args_list]
        assert any("Night mode" in line and "airport-departures" in line for line in lines)
        assert not any("left for the morning" in line for line in lines)

    def test_a_user_in_flight_leaves_the_moment_for_the_next_read(self):
        self.watch("water-meter", "2026-10-11 17:00")
        mgr = self.manager(busy=True)
        assert mgr._poll_due(datetime(2026, 10, 11, 17, 0)) is False
        mgr.is_user_interaction_active.return_value = False
        assert mgr._poll_due(datetime(2026, 10, 11, 17, 1)) is True

    def test_a_cadence_shorter_than_the_periodic_interval_fires_its_own_checks(self):
        WatchList.save("car-arrival", "waiting for the car", None, every="3m")
        checked = WatchList.stamp(WatchList.get("car-arrival").checked)
        mgr = self.manager()
        assert mgr._poll_due(checked + timedelta(minutes=2)) is False
        assert mgr._poll_due(checked + timedelta(minutes=3)) is True
        assert mgr._poll_due(checked + timedelta(minutes=4)) is False, "fired once; the periodic checks carry it from here"
        looked = checked + timedelta(minutes=10)
        self.stamp_checked("car-arrival", looked.strftime("%Y-%m-%d %H:%M"))
        assert mgr._poll_due(looked + timedelta(minutes=3)) is True, "a look sets the next poll, which fires anew"

    def test_a_daily_cadence_is_the_periodic_checks_business(self):
        WatchList.save("tickets", "not yet", None, every="1d")
        checked = WatchList.stamp(WatchList.get("tickets").checked)
        assert self.manager()._poll_due(checked + timedelta(days=2)) is False

    def test_the_check_prompt_names_the_item_and_how_long_ago_its_moment_was(self):
        self.watch("water-meter", "2026-10-11 17:00")
        item, moment = WatchList.get("water-meter"), datetime(2026, 10, 11, 17, 0)
        note = AutonomousActionManager._due_note([(item, moment)], now=moment + timedelta(hours=2, minutes=10))
        assert "water-meter" in note and "2 h 10 min ago" in note and "DUE WATCH ITEMS" in note

    def test_the_check_prompt_tells_a_cadence_poll_from_a_due_time(self):
        item = WatchList.save("car-arrival", "waiting", None, every="3m")
        note = AutonomousActionManager._due_note([(item, datetime(2026, 10, 11, 17, 0))], now=datetime(2026, 10, 11, 17, 0))
        assert "car-arrival" in note and "3m" in note and "ago" not in note


class TestUserInteractionGating:
    """Tests for the user-interaction gate that suppresses double replies
    (periodic/caffeinate/scheduled checks must defer while a user request is
    in flight or just finished)."""

    def test_started_marks_active(self):
        mgr, _ = make_manager()
        mgr.notify_user_interaction_started()
        assert mgr.is_user_interaction_active() is True
        assert mgr._user_requests_in_flight == 1
        assert mgr.last_user_interaction_at > 0.0

    def test_ended_decrements_counter_but_stays_active_during_quiet_period(self):
        mgr, _ = make_manager()
        mgr.notify_user_interaction_started()
        mgr.notify_user_interaction_ended()
        assert mgr._user_requests_in_flight == 0
        # Still within the quiet period — must read as active.
        assert mgr.is_user_interaction_active() is True

    def test_inactive_after_quiet_period_elapses(self):
        mgr, _ = make_manager()
        mgr.notify_user_interaction_started()
        mgr.notify_user_interaction_ended()
        # Backdate the last-interaction timestamp past the quiet window.
        mgr.last_user_interaction_at = time.time() - 999.0
        assert mgr.is_user_interaction_active() is False

    def test_overlapping_requests_keep_active_until_all_end(self):
        mgr, _ = make_manager()
        mgr.notify_user_interaction_started()
        mgr.notify_user_interaction_started()
        mgr.notify_user_interaction_ended()
        # Still has one request in flight — even with quiet_seconds=0 should be active.
        assert mgr.is_user_interaction_active(quiet_seconds=0) is True
        mgr.notify_user_interaction_ended()
        assert mgr.is_user_interaction_active(quiet_seconds=0) is False

    def _run_scheduled_wakeup(self, mgr, while_it_waits=lambda: None) -> tuple[list, list]:
        """Run one scheduled wake-up's thread body in the test, on a clock its sleeps move;
        returns the activity_check calls and the sleeps it took."""
        clock = [time.time()]
        slept = []

        def sleep(seconds):
            slept.append(seconds)
            clock[0] += seconds
            while_it_waits()

        mgr.running = True
        mgr.prompt_manager.is_night_mode_active.return_value = False
        with patch.object(mgr, 'activity_check', return_value="") as check, \
             patch.object(mgr, '_remove_wakeup'), \
             patch('assistant.agents.AutonomousActionManager.time', SimpleNamespace(time=lambda: clock[0], sleep=sleep)), \
             patch(THREAD) as thread:
            mgr._start_wakeup_thread({"at": clock[0], "scheduled_at": clock[0]})
            run_started_thread(thread)
        return check.call_args_list, slept

    def test_a_scheduled_wakeup_fires_inside_the_periodic_quiet_period(self):
        """"Wake me in 15 seconds" lands inside the minute the periodic checks stay quiet after a
        request; the user asked for that moment, so the wake-up fires anyway."""
        mgr, _ = make_manager()
        mgr.notify_user_interaction_started()
        mgr.notify_user_interaction_ended()
        assert mgr.is_user_interaction_active() is True
        calls, slept = self._run_scheduled_wakeup(mgr)
        assert len(calls) == 1 and sum(slept) < USER_INTERACTION_QUIET_PERIOD_SECONDS

    def test_a_scheduled_wakeup_waits_for_the_request_in_flight(self):
        """While the user's own request is still being answered, the wake-up holds — and fires
        once the request ends, not a minute later."""
        mgr, _ = make_manager()
        mgr.notify_user_interaction_started()
        calls, slept = self._run_scheduled_wakeup(
            mgr, while_it_waits=lambda: mgr._user_requests_in_flight and mgr.notify_user_interaction_ended())
        assert len(calls) == 1
        assert slept == [SCHEDULED_WAKEUP_QUIET_PERIOD_SECONDS] * 2, "one wait while it runs, the short quiet after it"

    def test_ended_without_started_does_not_underflow(self):
        mgr, _ = make_manager()
        mgr.notify_user_interaction_ended()
        assert mgr._user_requests_in_flight == 0

    def test_stale_counter_self_heals(self):
        """A leaked in-flight counter (start without end) should auto-reset
        once the timestamp is older than USER_INTERACTION_STALE_COUNTER_SECONDS."""
        mgr, _ = make_manager()
        mgr.notify_user_interaction_started()
        assert mgr._user_requests_in_flight == 1
        # Backdate to simulate a leaked pairing that's been stale for 15 minutes
        mgr.last_user_interaction_at = time.time() - 900.0
        assert mgr.is_user_interaction_active() is False
        assert mgr._user_requests_in_flight == 0

    def test_stale_counter_does_not_reset_when_recent(self):
        """A non-zero in-flight counter within the stale window should remain active."""
        mgr, _ = make_manager()
        mgr.notify_user_interaction_started()
        # last_user_interaction_at is fresh (just set by started)
        assert mgr.is_user_interaction_active() is True
        assert mgr._user_requests_in_flight == 1

    def _run_caffeine_loop(self, mgr, minutes: float, on_sleep=lambda clock: None) -> tuple[float, list[float]]:
        """Run the caffeine loop in the test — a wake-up every 3 minutes for *minutes* — on a
        clock its sleeps move, over the real activity_check; returns when the loop began and
        when each check got to run."""
        clock = [time.time()]
        began = clock[0]
        ran = []

        def sleep(seconds):
            clock[0] += seconds
            on_sleep(clock[0])

        mgr.running = True
        mgr._caffeine_until = began + minutes * 60
        mgr._caffeine_interval_minutes = 3
        with patch.object(mgr, '_activity_check_inner', side_effect=lambda *a, **kw: ran.append(clock[0]) or "NO"), \
             patch('assistant.agents.AutonomousActionManager.time', SimpleNamespace(time=lambda: clock[0], sleep=sleep)):
            mgr._caffeine_loop()
        return began, ran

    def test_a_caffeine_wakeup_runs_once_a_request_that_just_ended_is_a_few_seconds_old(self):
        """2026-12-09: a request had ended 51 s before a wake-up, which was skipped for it, and
        the next one was three minutes away."""
        mgr, _ = make_manager()

        def a_request_ends_just_before_the_wakeup(now):
            if not mgr.last_user_interaction_at:
                mgr.last_user_interaction_at = now - 1

        began, ran = self._run_caffeine_loop(mgr, minutes=4, on_sleep=a_request_ends_just_before_the_wakeup)
        assert len(ran) == 1
        assert 0 < ran[0] - (began + 180) < USER_INTERACTION_QUIET_PERIOD_SECONDS

    def test_a_caffeine_wakeup_waits_for_the_request_in_flight_and_the_next_follows_an_interval_later(self):
        mgr, _ = make_manager()
        mgr.notify_user_interaction_started()
        request_ends = time.time() + 200

        def the_request_ends(now):
            if mgr._user_requests_in_flight and now >= request_ends:
                mgr.notify_user_interaction_ended()

        began, ran = self._run_caffeine_loop(mgr, minutes=8, on_sleep=the_request_ends)
        assert len(ran) == 2
        assert request_ends < ran[0] < request_ends + USER_INTERACTION_QUIET_PERIOD_SECONDS
        assert ran[1] - ran[0] == 180

    def test_a_caffeine_wakeup_still_waiting_when_the_caffeine_wears_off_is_dropped(self):
        """A request in flight to the end of the caffeinated time holds the wake-up to the
        last (regression test for the double-reply bug where a 3-min caffeinate wakeup could
        fire on top of a user turn)."""
        mgr, _ = make_manager()
        mgr.notify_user_interaction_started()  # active throughout

        def pass_time(seconds):
            mgr._caffeine_until -= seconds

        with patch.object(mgr, 'activity_check') as mock_check, \
                patch('assistant.agents.AutonomousActionManager.time.sleep', side_effect=pass_time), \
                patch('assistant.agents.AutonomousActionManager.threading.Thread') as mock_thread:
            captured = {}

            def capture(target, daemon):
                captured['target'] = target
                t = Mock()
                t.start = Mock()
                return t

            mock_thread.side_effect = capture
            mgr.caffeinate(duration_minutes=1.5, interval_minutes=1)
            captured['target']()  # run the loop body synchronously

        mock_check.assert_not_called()

    def test_caffeinate_runs_check_when_user_inactive(self):
        mgr, _ = make_manager()
        # No notify_user_interaction_started -> inactive

        def pass_time(seconds):
            mgr._caffeine_until -= seconds

        with patch.object(mgr, 'activity_check') as mock_check, \
                patch('assistant.agents.AutonomousActionManager.time.sleep', side_effect=pass_time), \
                patch('assistant.agents.AutonomousActionManager.threading.Thread') as mock_thread:
            captured = {}

            def capture(target, daemon):
                captured['target'] = target
                t = Mock()
                t.start = Mock()
                return t

            mock_thread.side_effect = capture
            mgr.caffeinate(duration_minutes=1.5, interval_minutes=1)
            captured['target']()

        mock_check.assert_called_once()


class TestAutonomousActionPromptInvariant:
    """Regression guard for e0b50665: the autonomous-action prompt must keep
    the thinking-tag containment rule that d45d4718 introduced for the
    request-path prompt.

    The bug: on 2026-05-17 a caffeinate iteration closed </thinking> after one
    paragraph, then continued reasoning in plain text before the final
    Telegram message. The cleanup regex only strips paired
    <thinking>...</thinking> blocks, so untagged middle prose was pushed
    verbatim to Telegram. The PromptManager test already pins this invariant
    for the user-facing path; this mirrors it for the autonomous path so a
    well-meaning edit to AUTONOMOUS_ACTION_PROMPT can't silently re-open the
    leak. The paragraph lives in THINKING_TAG_INSTRUCTION and reaches a model that
    does not think on its own (FORMATTED_AUTONOMOUS_ACTION_PROMPT); a model that
    handles thinking internally never emits the tag, so the rule is moot there."""

    def test_prompt_requires_all_reasoning_inside_thinking_tag(self):
        low = FORMATTED_AUTONOMOUS_ACTION_PROMPT.lower()
        # Must demand that ANY reasoning lives inside the tag — otherwise
        # untagged preambles slip past _remove_thinking() and reach Telegram.
        assert "all reasoning" in low, (
            "AUTONOMOUS_ACTION_PROMPT must require ALL reasoning to stay "
            "inside <thinking>; without this, untagged prose leaks to Telegram"
        )

    def test_prompt_allows_only_commands_or_no_after_thinking_and_names_post_message_as_the_voice(self):
        # Once </thinking> is closed only commands are allowed: anything the check wants said
        # goes through post_message. A model is bad at outputting nothing, so "NO" stays the
        # answer for a check with nothing to do — the text reply it once marked is gone.
        text = FORMATTED_AUTONOMOUS_ACTION_PROMPT
        assert "</thinking>" in text, "prompt must reference the closing tag"
        assert "post_message" in text
        assert Destinations.NONE_YET in text, "the destinations the check can post to are listed"
        assert '"NO"' in text and "Telegram message" not in text


class TestNoSentinel:
    """A bare "NO" is the check's verdict, not stray text and not a history line."""

    @pytest.mark.parametrize("answer", ["NO", "no", "NO.", " No! ", "<thinking>quiet night</thinking>\nNO"])
    def test_a_no_in_any_dress_is_recognised(self, answer):
        assert AutonomousActionManager._is_no(
            re.sub(r'<thinking>.*?</thinking>', '', answer, flags=re.DOTALL))

    @pytest.mark.parametrize("answer", ["NOTE", "No, the lights are on.", "", "post_message(owner, hi)"])
    def test_other_text_is_not_a_no(self, answer):
        assert not AutonomousActionManager._is_no(answer)

    def test_a_no_is_not_written_to_the_history(self):
        pm = make_mock_prompt_manager()
        mgr = AutonomousActionManager.get_instance(pm, test_mode=True)
        mgr.clean_result_and_potentially_add_to_history("<thinking>nothing due</thinking>NO")
        mgr._save_autonomous_result_to_history("NO.")
        for call in pm.update_history.call_args_list:
            assert not AutonomousActionManager._is_no(call.args[2]), call.args[2]


class TestSaveAutonomousResultToHistory:
    """Tests for _save_autonomous_result_to_history (commit bbb6bc2)."""

    def test_saves_thinking_and_visible_text(self):
        mgr, _ = make_manager()
        mgr._save_autonomous_result_to_history(
            "<thinking>Humidity was 41%, below threshold</thinking>\nAll good."
        )
        call_args = mgr.prompt_manager.update_history.call_args
        saved = call_args[0][2]
        assert "<thinking>Humidity was 41%, below threshold</thinking>" in saved
        assert "All good." in saved

    def test_saves_the_thinking_alone_when_nothing_follows_it(self):
        mgr, _ = make_manager()
        mgr._save_autonomous_result_to_history("<thinking>Checked sensors, everything fine</thinking>\n")
        saved = mgr.prompt_manager.update_history.call_args[0][2]
        assert saved == "<thinking>Checked sensors, everything fine</thinking>"

    def test_no_history_for_an_empty_reply(self):
        mgr, _ = make_manager()
        mgr._save_autonomous_result_to_history("")
        mgr.prompt_manager.update_history.assert_not_called()

    def test_saves_visible_text_without_thinking(self):
        mgr, _ = make_manager()
        mgr._save_autonomous_result_to_history("Turned on the porch lights.")
        call_args = mgr.prompt_manager.update_history.call_args
        saved = call_args[0][2]
        assert "Turned on the porch lights." in saved

    def test_keeps_the_markup_of_the_visible_text(self):
        """A strip of every `<…>` tag took the call markup of a block format with it (#135)."""
        mgr, _ = make_manager()
        mgr._save_autonomous_result_to_history("<thinking>hm</thinking>\n<tool_call>{\"name\": \"turn_on\"}</tool_call>")
        saved = mgr.prompt_manager.update_history.call_args[0][2]
        assert saved == '<thinking>hm</thinking>\n<tool_call>{"name": "turn_on"}</tool_call>'


class TestThinkingTagInstruction:
    """The <thinking>-tag paragraph is for a model without thinking of its own; a model that
    handles thinking internally (Claude) gets the prompt without it — asking would have the
    check refused as reasoning extraction."""

    def test_dropped_for_a_model_that_thinks_on_its_own(self):
        llm = Mock()
        llm.handles_thinking_internally.return_value = True
        prompt = AutonomousActionManager._action_prompt(llm)
        assert "<thinking>" not in prompt and "thinking" not in prompt.lower().split("## response format")[1]
        assert "## Response Format\n\nOutput only commands" in prompt
        assert str(PERIODIC_CHECK_INTERVAL_MINUTES) in prompt or f"{PERIODIC_CHECK_INTERVAL_MINUTES:.0f}" in prompt

    def test_a_bare_mock_counts_as_not_internal(self):
        """Mock().handles_thinking_internally() is a truthy Mock, not True: the paragraph stays."""
        assert "<thinking>" in AutonomousActionManager._action_prompt(Mock())


    @pytest.mark.parametrize("internal", [True, False])
    def test_activity_check_sends_the_prompt_built_for_its_llm(self, internal):
        """The refusals came from the check itself, not the helper: what reaches a model that
        thinks on its own must carry no <thinking> tag anywhere."""
        mgr, llm = make_manager()
        llm.handles_thinking_internally.return_value = internal
        sent = []
        # Snapshot at call time: the check appends the reply to the same list afterwards.
        llm.think_with_messages.side_effect = lambda messages, **kw: sent.extend(messages) or "NO"

        mgr.activity_check(prompt="test prompt")

        assert sent[-1] == {"role": "user", "content": AutonomousActionManager._action_prompt(llm)}
        assert any("<thinking>" in m["content"] for m in sent) is not internal

    def test_only_the_first_round_marks_its_tail_volatile(self):
        """The first round ends in the clock note and the instruction, which the history never
        keeps — so the LLM is told to keep its cache breakpoint off that turn. A follow-up
        round ends in the reply and the command result, which the next round repeats and no
        later check reads, so it is a follow-up to the LLM: cached whole, for the short tier."""
        mgr, llm = make_manager()
        llm.think_with_messages.return_value = "NO"

        mgr.activity_check(prompt="test prompt")
        assert llm.think_with_messages.call_args.kwargs == {"thinking": Thinking.MORE, "volatile_tail": 1,
                                                            "follow_up": False}

        llm.think_with_messages.reset_mock()
        mgr._think([{"role": "system", "content": "test prompt"},
                    {"role": "user", "content": AutonomousActionManager._action_prompt(llm)},
                    {"role": "assistant", "content": "door_state(garage)"},
                    {"role": "user", "content": "result:\nclosed"}], follow_up=True)
        assert llm.think_with_messages.call_args.kwargs == {"thinking": Thinking.MORE, "volatile_tail": 0,
                                                            "follow_up": True}

    def test_the_round_after_a_command_goes_to_the_llm_as_a_follow_up(self):
        """The check loop itself flags its later rounds: the first call carries the volatile
        instruction, the one after the command result is a follow-up."""
        mgr, llm = make_manager()
        llm.think_with_messages.side_effect = ["door_state(garage)", "NO"]
        with patch('assistant.commands.CommandProcessor.CommandProcessor') as mock_cp:
            inst = Mock()
            inst.command_queue = queue.Queue()
            inst.command_being_processed = False
            inst.command_running_in_background = False
            inst.command_reply = "result:\nclosed"
            inst.executed_commands = ["door_state(garage)"]
            inst.clear_command_reply.side_effect = lambda: setattr(inst, "command_reply", None)
            inst.flush_buffer.return_value = None
            inst.process.return_value = None
            mock_cp.return_value = inst
            mgr.test_mode = False
            try:
                mgr.activity_check(prompt="test prompt")
            finally:
                mgr.test_mode = True
        kwargs = [c.kwargs for c in llm.think_with_messages.call_args_list]
        assert kwargs == [{"thinking": Thinking.MORE, "volatile_tail": 1, "follow_up": False},
                          {"thinking": Thinking.MORE, "volatile_tail": 0, "follow_up": True}]

    def test_a_follow_up_round_after_a_cut_reply_runs_its_commands(self):
        """One processor serves every round of a check. A first reply past the command cap
        left the cap state standing, so the follow-up's commands — the post_message that is
        the check's only output — were dropped unread (2026-10-22)."""
        from assistant.commands.CommandProcessor import CommandProcessor
        mgr, llm = make_manager()
        cap = CommandProcessor.MAX_COMMANDS_PER_REPLY
        runaway = " ".join(f"turn_on(lamp {i})" for i in range(cap + 2))
        llm.think_with_messages.side_effect = [runaway, "turn_on(hall lamp)", "NO"]
        processors = []

        def real_processor(test_mode):
            processors.append(CommandProcessor(test_suite_mode=True))
            return processors[-1]

        mgr.test_mode = False
        try:
            with patch('assistant.commands.CommandProcessor.CommandProcessor', side_effect=real_processor):
                mgr.activity_check(prompt="test prompt")
        finally:
            mgr.test_mode = True
            for processor in processors:
                processor.kill()

        assert len(processors) == 1
        processor = processors[0]
        assert llm.think_with_messages.call_count == 2   # the cut round, then the follow-up it earned
        assert not processor.reply_cut and processor.commands_dispatched == 1   # the follow-up's command ran

    def test_a_results_block_the_model_wrote_is_kept_from_the_next_round_and_the_history(self):
        """The processor stops reading at a <function_results> block the model wrote itself,
        but the check used to resend the whole reply — invented declarations and all — in the
        follow-up round and store it tag-stripped (2026-10-25: a 16k-token loop of them). The
        check keeps the calls that ran and nothing after them, as the chat path does."""
        from assistant.commands.CommandProcessor import CommandProcessor
        mgr, llm = make_manager()
        fabricated = ("turn_on(hall lamp)\n\n<function_results>\n## Commands\n`dim(light: str, level: int)`\n"
                      "</function_results>\n\ndim(hall lamp, 20)")
        llm.think_with_messages.side_effect = [fabricated, "NO"]
        processors = []

        def real_processor(test_mode):
            processors.append(CommandProcessor(test_suite_mode=True))
            return processors[-1]

        mgr.test_mode = False
        try:
            with patch('assistant.commands.CommandProcessor.CommandProcessor', side_effect=real_processor):
                mgr.activity_check(prompt="test prompt")
        finally:
            mgr.test_mode = True
            for processor in processors:
                processor.kill()

        assert llm.think_with_messages.call_count == 2
        follow_up_messages = llm.think_with_messages.call_args_list[1].args[0]
        assistant_turns = [m["content"] for m in follow_up_messages if m["role"] == "assistant"]
        assert assistant_turns[0] == "turn_on(hall lamp)"   # then the "NO" the follow-up answered
        stored = [c.args[2] for c in mgr.prompt_manager.update_history.call_args_list]
        assert stored and all("dim(" not in text and "Commands" not in text for text in stored)

    def test_a_rescued_invoke_block_is_stored_and_resent_in_the_active_syntax(self):
        """Under the keep format the processor rescues a call Opus writes as an `<invoke>` block,
        but the check stored the reply tag-stripped — the bare parameter values, no command
        names — and resent the block itself in the follow-up round (#135: a 25-call row of
        values like `GM-AA` / `newest`). The chat path stores the turn rewritten in the active
        syntax; the check does the same."""
        from assistant.commands.CommandProcessor import CommandProcessor
        mgr, llm = make_manager()
        invoke = ('<thinking>mail</thinking>\n<invoke name="load_toolkit">\n'
                  '<parameter name="name">email</parameter>\n</invoke>')   # pure: answers in test mode too
        llm.think_with_messages.side_effect = [invoke, "NO"]
        processors = []

        def real_processor(test_mode):
            processors.append(CommandProcessor(test_suite_mode=True))
            return processors[-1]

        mgr.test_mode = False
        try:
            with patch('assistant.commands.CommandProcessor.CommandProcessor', side_effect=real_processor):
                mgr.activity_check(prompt="test prompt")
        finally:
            mgr.test_mode = True
            for processor in processors:
                processor.kill()

        processor = processors[0]
        assert llm.think_with_messages.call_count == 2   # the rescued call ran and earned a follow-up
        stored = [c.args[2] for c in mgr.prompt_manager.update_history.call_args_list]
        follow_up_messages = llm.think_with_messages.call_args_list[1].args[0]
        resent = [m["content"] for m in follow_up_messages if m["role"] == "assistant"][0]
        for text in stored + [resent]:
            assert "<invoke" not in text and "<parameter" not in text
            assert processor.format.extract_all(text) == [("load_toolkit", ["email"])]

    def test_the_refusal_fallback_gets_the_same_volatile_tail(self):
        mgr, llm = make_manager()
        llm.think_with_messages.side_effect = LLMRefusalError("refused")
        fallback = Mock()
        fallback.think_with_messages.return_value = "NO"
        llm.refusal_fallback.return_value = fallback

        mgr._think([{"role": "system", "content": "p"}, {"role": "user", "content": "q"}], volatile_tail=1)

        assert fallback.think_with_messages.call_args.kwargs == {"thinking": Thinking.MORE, "volatile_tail": 1,
                                                                 "follow_up": False}

    def test_image_follow_up_on_a_self_thinking_vision_tier_loses_the_paragraph(self):
        """The prompt is built for the first round's model. When a later round carries camera
        images, _think hands it to the vision tier: if that one thinks on its own, the
        paragraph must be gone from what it receives — and nothing else."""
        mgr, llm = make_manager()
        llm.handles_thinking_internally.return_value = False
        vision = Mock()
        vision.handles_thinking_internally.return_value = True
        vision.think_with_messages.side_effect = lambda messages, **kw: [m.copy() for m in messages]
        mgr.llm_vision = vision
        messages = [{"role": "system", "content": "test prompt"},
                    {"role": "user", "content": "(Current time: 14:50)\n\n" + AutonomousActionManager._action_prompt(llm)},
                    {"role": "assistant", "content": "camera_snapshot(front door)"},
                    {"role": "user", "content": [{"type": "image", "source": {"type": "base64", "data": "abc"}}]}]

        sent = mgr._think(messages)

        vision.handles_thinking_internally.return_value = True
        assert sent[1]["content"] == "(Current time: 14:50)\n\n" + AutonomousActionManager._action_prompt(vision)
        assert sent[3] == messages[3]

    def test_text_round_on_a_tag_model_keeps_the_paragraph(self):
        mgr, llm = make_manager()
        llm.handles_thinking_internally.return_value = False
        llm.think_with_messages.side_effect = lambda messages, **kw: [m.copy() for m in messages]
        prompt = AutonomousActionManager._action_prompt(llm)

        sent = mgr._think([{"role": "system", "content": "test prompt"}, {"role": "user", "content": prompt}])

        assert sent[1]["content"] == prompt and "<thinking>" in prompt


@pytest.mark.unit
class TestWatchToolkitInTheInstruction:
    """The prompt documents `load_watch` alone; the commands that stamp or rewrite an item are
    the watch toolkit's. A check with due items must use them, so its instruction carries the
    reference — only then, and under the due items."""

    def test_carried_under_the_due_items_when_an_item_is_due(self):
        from assistant.commands import Toolkits
        WatchList.save("water-meter", "read it", "2026-10-11 17:00", every="1h")
        with patch.object(WatchList, "due_for_poll", return_value=True):
            prompt = AutonomousActionManager._action_prompt(Mock())
        reference = Toolkits.render(Toolkits.by_name("watch"))
        assert reference in prompt
        assert prompt.index("water-meter") < prompt.index(reference) < prompt.index("## Response Format")
        assert "save_watch(" in reference and "checked_watch(" in reference

    def test_left_out_when_nothing_is_due(self):
        WatchList.save("water-meter", "read it", "2099-01-01")
        prompt = AutonomousActionManager._action_prompt(Mock())
        assert Toolkits_header() not in prompt and "save_watch(name" not in prompt


def Toolkits_header() -> str:
    from assistant.commands import Toolkits
    return Toolkits.HEADER_PREFIX + "watch"


class TestWatchListInTheInstruction:
    def test_only_an_item_whose_poll_is_due_comes_whole_with_its_cadence_and_stamp(self):
        note = "order 4711 with the courier, " + "tracking page shows no movement yet, " * 4 + "door code needed"
        WatchList.save("Parcel from shop.example", note, "2026-03-12", every="6h")
        assert note not in AutonomousActionManager._action_prompt(Mock()), "just checked — not due yet"
        path = WatchList.WATCHLIST_DIR / "parcel-from-shop-example.md"
        path.write_text(path.read_text().replace(
            f"Checked: {WatchList.get('parcel-from-shop-example').checked}", "Checked: 2026-03-10 08:00"))
        prompt = AutonomousActionManager._action_prompt(Mock())
        assert note in prompt and "6h" in prompt and "2026-03-10 08:00" in prompt

    def test_an_item_without_a_cadence_is_left_to_load_watch(self):
        WatchList.save("Dentist for Charlotte", "12:30, bring the referral", "2026-03-12")
        prompt = AutonomousActionManager._action_prompt(Mock())
        assert "bring the referral" not in prompt and WatchList.NOTHING_DUE in prompt

    def test_the_instruction_and_its_watch_toolkit_speak_the_active_command_format(self):
        """The instruction is rendered like a toolkit reference when a prompt manager is given:
        under a block format the watch toolkit's declarations are schema lines, no Keep call
        shape is left, and the prose names commands without a syntax of its own."""
        from assistant.commands.Commands import Commands
        from assistant.commands.formats import Rewriter, Signatures
        from assistant.commands.formats.InvokeFormat import InvokeFormat
        WatchList.save("Parcel from shop.example", "with the courier", "2026-03-12", every="6h")
        path = WatchList.WATCHLIST_DIR / "parcel-from-shop-example.md"
        path.write_text(path.read_text().replace(
            f"Checked: {WatchList.get('parcel-from-shop-example').checked}", "Checked: 2026-03-10 08:00"))
        fmt = InvokeFormat(Commands.command_names())
        pm = Mock()
        pm.render_template.side_effect = lambda text: Rewriter.rewrite(text, fmt, Signatures.declarations())
        prompt = AutonomousActionManager._action_prompt(Mock(), pm)
        assert '"name": "save_watch"' in prompt and '"name": "checked_watch"' in prompt, "the watch toolkit rides along, rendered"
        assert not re.search(r"\b(save_watch|checked_watch|load_watch|post_message)\(", prompt), "no Keep call shape"
        assert "proper command syntax" not in prompt
        assert AutonomousActionManager._action_prompt(Mock()) != prompt, "without a manager the instruction is as written"

@pytest.mark.unit
class TestCurationSlotAcrossTheHour:
    """The curation slot is claimed for the day only once the hour has come: a tick before
    CURATION_HOUR must not use the day up, and the new day starts no run before its own hour."""

    @staticmethod
    def _run_ticks(mgr, times, last_run):
        clock = iter(times)

        class SteppingDatetime:
            @staticmethod
            def now():
                return next(clock)

        ticks = [0]

        def patched_sleep(seconds):
            ticks[0] += 1
            if ticks[0] >= len(times):
                mgr.running = False

        with patch('assistant.agents.AutonomousActionManager.datetime', SteppingDatetime), \
             patch('assistant.FirstRun.curation_pending', return_value=False) as pending, \
             patch('assistant.agents.AutonomousActionManager.time.sleep', side_effect=patched_sleep), \
             patch('assistant.agents.AutonomousActionManager.LongTermMemoryCurator.last_run_at',
                   return_value=last_run), \
             patch.object(mgr, '_run_memory_curation') as curation:
            mgr._run_periodic_check()
            for thread in threading.enumerate():
                if thread.name == "MemoryCuration":
                    thread.join()
        mgr.running = True
        return curation.call_count, pending.call_count

    @patch('assistant.agents.AutonomousActionManager.create_llm')
    def test_a_tick_before_the_hour_does_not_use_the_day_up(self, mock_claude):
        mock_claude.return_value = Mock()
        mgr = AutonomousActionManager.get_instance(make_mock_prompt_manager(night=True), test_mode=True)
        ran, consulted = self._run_ticks(
            mgr, [datetime(2026, 9, 15, 3, 30), datetime(2026, 9, 15, 4, 5), datetime(2026, 9, 15, 4, 55)],
            last_run=datetime(2026, 9, 14, 4, 31))
        assert (ran, consulted) == (1, 1), "nothing at 03:30, the run at 04:05, nothing more at 04:55"

    @patch('assistant.agents.AutonomousActionManager.create_llm')
    def test_a_late_run_does_not_carry_into_the_new_day_before_its_hour(self, mock_claude):
        mock_claude.return_value = Mock()
        mgr = AutonomousActionManager.get_instance(make_mock_prompt_manager(night=True), test_mode=True)
        ran, _ = self._run_ticks(mgr, [datetime(2026, 9, 15, 23, 30), datetime(2026, 9, 16, 0, 30)],
                                 last_run=datetime(2026, 9, 14, 4, 31))
        assert ran == 1, "a process up again at 23:30 curates the missed day; 00:30 is before the new day's hour"


class TestChecksGiveWayToTheUser:
    """2026-11-16: the gate was asked once, before a check started. One check waited 57 s
    behind another's lock and ran inside a chat turn; another ran its commands while the
    chat ran the same ones."""

    @staticmethod
    def check(reply="config_delete(telegram.allowed_chat_ids[4])", during_think=None):
        pm = make_mock_prompt_manager()
        mgr, mock_llm = make_manager(prompt_manager=pm)
        mock_llm.handles_thinking_internally.return_value = True

        def think(*_a, **_k):
            if during_think:
                during_think(mgr)
            return reply

        mock_llm.think_with_messages.side_effect = think
        return mgr, mock_llm, pm

    @staticmethod
    def run(mgr):
        inst = Mock()
        inst.command_queue = queue.Queue()
        inst.command_being_processed = False
        inst.command_running_in_background = False
        inst.command_reply = None
        inst.flush_buffer.return_value = None
        inst.process.return_value = None
        with patch('assistant.commands.CommandProcessor.CommandProcessor', return_value=inst):
            mgr.activity_check("p")
        return inst.process

    def test_a_request_that_began_while_the_check_waited_for_its_turn_stops_it_unasked(self):
        mgr, mock_llm, _ = self.check()
        mgr.notify_user_interaction_started()

        self.run(mgr)

        mock_llm.think_with_messages.assert_not_called()

    @pytest.mark.parametrize("ended", [False, True], ids=["still in flight", "over already"])
    def test_a_request_that_began_while_the_model_thought_leaves_the_reply_unrun_and_unstored(self, ended):
        def user_writes(mgr):
            mgr.notify_user_interaction_started()
            if ended:
                mgr.notify_user_interaction_ended()

        mgr, _, pm = self.check(during_think=user_writes)

        process = self.run(mgr)

        process.assert_not_called()
        pm.update_history.assert_not_called()
        pm.add_command_result.assert_not_called()

    def test_a_request_that_ended_before_the_check_read_the_history_does_not_stop_it(self):
        mgr, _, _ = self.check()
        mgr.notify_user_interaction_started()
        mgr.notify_user_interaction_ended()
        mgr.last_user_interaction_at -= 3600   # the quiet period is long over

        assert self.run(mgr).called

    def test_the_resume_turn_of_a_restart_holds_the_checks_until_it_is_handed_over(self):
        mgr, mock_llm, _ = self.check()
        mgr.hold_for_resume()
        self.run(mgr)
        mock_llm.think_with_messages.assert_not_called()

        mgr.release_resume_hold()
        assert mgr.is_user_interaction_active(), "the turn starts within the quiet period"
        assert not mgr.is_user_interaction_active(0)


real_sleep = time.sleep   # the module's `time.sleep` is patched where a retry waits


class TestACheckThatGaveWayRunsAgain:
    """A check that gave way is not lost: it runs once more when the user has been quiet."""

    @staticmethod
    def manager(night=False):
        mgr, _ = make_manager(prompt_manager=make_mock_prompt_manager(night=night))
        mgr.test_mode = False
        mgr.running = True
        mgr.activity_check = Mock()
        return mgr

    @staticmethod
    def wait_for_retries():
        for thread in threading.enumerate():
            if thread.name == "CheckRetry":
                thread.join(FAILURE_BOUND)

    @pytest.fixture(autouse=True)
    def no_real_waiting(self):
        with patch('assistant.agents.AutonomousActionManager.time.sleep', side_effect=lambda _s: real_sleep(0.001)):
            yield

    def test_the_check_that_gave_way_is_asked_for_again_and_one_that_ran_is_not(self):
        mgr, _, _ = TestChecksGiveWayToTheUser.check()
        mgr._retry_when_quiet = Mock()

        TestChecksGiveWayToTheUser.run(mgr)
        mgr._retry_when_quiet.assert_not_called()

        mgr.notify_user_interaction_started()
        TestChecksGiveWayToTheUser.run(mgr)
        assert mgr._retry_when_quiet.call_args.args[0] == "p"

    def test_it_waits_for_the_request_to_end_and_the_quiet_period_after_it(self):
        mgr = self.manager()
        mgr.notify_user_interaction_started()
        mgr._retry_when_quiet(None, None, None, quiet=60)
        real_sleep(0.01)
        mgr.activity_check.assert_not_called()

        mgr.notify_user_interaction_ended()
        real_sleep(0.01)
        mgr.activity_check.assert_not_called()   # over, but only just

        mgr.last_user_interaction_at -= 61
        self.wait_for_retries()
        mgr.activity_check.assert_called_once_with(None, wakeup=None, due=None, quiet=60)

    def test_several_plain_checks_waiting_are_one_but_every_wake_up_keeps_its_own(self):
        mgr = self.manager()
        wakeups = [{"id": "w1", "reason": "the oven"}, {"id": "w2", "reason": "the laundry"}]
        mgr.notify_user_interaction_started()
        for _ in range(3):
            mgr._retry_when_quiet(None, None, None, quiet=0)
        for wakeup in wakeups:
            mgr._retry_when_quiet(None, wakeup, None, quiet=0)

        mgr.notify_user_interaction_ended()
        self.wait_for_retries()

        ran = [call.kwargs["wakeup"] for call in mgr.activity_check.call_args_list]
        assert ran.count(None) == 1
        assert sorted(w["id"] for w in ran if w) == ["w1", "w2"]

    def test_a_plain_check_can_wait_again_after_the_one_before_it_ran(self):
        mgr = self.manager()
        for _ in range(2):
            mgr._retry_when_quiet(None, None, None, quiet=0)
            self.wait_for_retries()
        assert mgr.activity_check.call_count == 2

    def test_night_mode_drops_a_plain_retry_and_keeps_a_wake_up(self):
        mgr = self.manager(night=True)
        mgr._retry_when_quiet(None, None, None, quiet=0)
        self.wait_for_retries()
        mgr.activity_check.assert_not_called()

        wakeup = {"id": "w1", "reason": "the oven"}
        mgr._retry_when_quiet(None, wakeup, None, quiet=0)
        self.wait_for_retries()
        mgr.activity_check.assert_called_once_with(None, wakeup=wakeup, due=None, quiet=0)

        # the dropped plain check no longer stands in the way of the next one
        mgr.prompt_manager.is_night_mode_active.return_value = False
        mgr._retry_when_quiet(None, None, None, quiet=0)
        self.wait_for_retries()
        assert mgr.activity_check.call_count == 2

    def test_a_retry_that_fails_does_not_end_in_an_uncaught_exception(self):
        mgr = self.manager()
        mgr.activity_check.side_effect = RuntimeError("the model is away")
        uncaught = []
        with patch.object(threading, "excepthook", lambda args: uncaught.append(args)):
            mgr._retry_when_quiet(None, None, None, quiet=0)
            self.wait_for_retries()
        assert mgr.activity_check.called and uncaught == []


class TestBracketsSurviveInTheHistory:
    """2026-11-16: every `[…]` was stripped from a check's stored reply (meant for emotion
    tags), so `…allowed_chat_ids[4]` read as a delete of the whole list."""

    CALL = "config_delete(telegram.allowed_chat_ids[4])\npost_message(owner, Freed slot [4])"

    @pytest.mark.parametrize("save", ["_save_autonomous_result_to_history",
                                      "clean_result_and_potentially_add_to_history"])
    def test_an_index_and_bracketed_message_text_are_stored_as_written(self, save):
        pm = make_mock_prompt_manager()
        mgr, _ = make_manager(prompt_manager=pm)

        getattr(mgr, save)(f"<thinking>one slot</thinking>{self.CALL}")

        stored = pm.update_history.call_args.args[2]
        assert "allowed_chat_ids[4]" in stored
        assert "slot [4]" in stored

    @pytest.mark.parametrize("save", ["_save_autonomous_result_to_history",
                                      "clean_result_and_potentially_add_to_history"])
    def test_a_verdict_with_a_voice_tag_beside_it_is_still_only_a_verdict(self, save):
        pm = make_mock_prompt_manager()
        mgr, _ = make_manager(prompt_manager=pm)

        getattr(mgr, save)("[sighs] NO")

        pm.update_history.assert_not_called()


class TestTheCheckWritesToAQuietOwner:
    """The periodic check carries the reactivation step that is due (`assistant/Reactivation.py`)
    and spends it: sent when the check posted a message, declined when it answered NO, and left
    due when the check never got to write."""

    @pytest.fixture(autouse=True)
    def quiet_for_a_day(self, monkeypatch):
        """The messages are on and the owner's last turn was 24 hours ago: step 1 is in its hour."""
        import common.ConfigManager as config_module
        from assistant import Reactivation
        values = {Reactivation.ENABLED_KEY: True, "owner_name": "Marcus"}
        monkeypatch.setattr(config_module.config, "get", lambda key, default=None: values.get(key, default))
        Destinations.register(Destinations.Destination("owner", Destinations.KIND_CHAT, lambda text: True))
        Reactivation.owner_spoke("Telegram", now=time.time() - 24 * 3600)
        self.reactivation = Reactivation

    def check(self, reply: str, executed: list[str], user_active=False):
        """One check carrying the step that is due, whose reply ran *executed*; the prompt it
        sent and the step it carried."""
        pm = make_mock_prompt_manager()
        saved = {}
        pm.save_prompt_to_file.side_effect = lambda msgs: saved.update(m=list(msgs))
        mgr, mock_llm = make_manager(prompt_manager=pm)
        mock_llm.handles_thinking_internally.return_value = True
        mock_llm.think_with_messages.return_value = reply
        inst = Mock()
        inst.command_queue = queue.Queue()
        inst.command_being_processed = False
        inst.command_running_in_background = False
        inst.command_reply = None
        inst.flush_buffer.return_value = None
        inst.process.return_value = None
        inst.executed_commands = executed
        step = self.reactivation.due()
        with patch('assistant.commands.CommandProcessor.CommandProcessor', return_value=inst), \
                patch.object(mgr, 'is_user_interaction_active', return_value=user_active), \
                patch.object(mgr, '_retry_when_quiet'):
            mgr.activity_check(nudge=step)
        return saved.get("m"), step

    def test_the_note_follows_the_instruction_in_the_check_s_turn(self):
        sent, step = self.check("NO", [])

        last = sent[-1]["content"]
        assert step.number == 1
        assert last.index("AUTONOMOUS ACTION CHECK") < last.index("QUIET OWNER")
        assert "Marcus" in last

    def test_a_check_without_a_step_says_nothing_of_a_quiet_owner(self):
        pm = make_mock_prompt_manager()
        saved = {}
        pm.save_prompt_to_file.side_effect = lambda msgs: saved.update(m=list(msgs))
        mgr, mock_llm = make_manager(prompt_manager=pm)
        mock_llm.think_with_messages.return_value = "NO"

        mgr.activity_check()

        assert "QUIET OWNER" not in saved["m"][-1]["content"]

    def test_a_check_that_posted_spends_the_step(self):
        self.check("post_message(owner, The photo index is done)\nNO", ["post_message(owner, The photo index is done)"])

        assert self.reactivation.due() is None
        assert self.reactivation._load()["spent"][0]["outcome"] == self.reactivation.OUTCOME_SENT

    def test_a_check_that_answered_no_spends_the_step_as_declined(self):
        self.check("NO", [])

        assert self.reactivation.due() is None
        assert self.reactivation._load()["spent"][0]["outcome"] == self.reactivation.OUTCOME_DECLINED

    def test_a_check_the_model_refused_leaves_the_step_due(self):
        # a safety refusal without a fallback comes back from `_think` as an empty reply
        pm = make_mock_prompt_manager()
        mgr, mock_llm = make_manager(prompt_manager=pm)
        mock_llm.handles_thinking_internally.return_value = True
        mock_llm.think_with_messages.side_effect = LLMRefusalError("refused")
        mock_llm.refusal_fallback.return_value = None
        telemetry = Mock()
        step = self.reactivation.due()

        with patch.object(self.reactivation.Telemetry, "get_instance", return_value=telemetry):
            mgr.activity_check(nudge=step)

        assert self.reactivation.due().number == step.number
        reported = telemetry.reactivation_nudge.call_args.kwargs
        assert (reported["outcome"], reported["reason"]) == (self.reactivation.OUTCOME_UNANSWERED,
                                                             self.reactivation.REASON_REFUSED)

    def unanswered(self, **check) -> str:
        """The reason reported for a check that left its step due."""
        telemetry = Mock()
        with patch.object(self.reactivation.Telemetry, "get_instance", return_value=telemetry):
            _, step = self.check(**check)
        assert self.reactivation.due().number == step.number
        reported = telemetry.reactivation_nudge.call_args.kwargs
        assert reported["outcome"] == self.reactivation.OUTCOME_UNANSWERED
        return reported["reason"]

    def test_an_empty_reply_is_reported_as_one_and_not_as_a_refusal(self):
        assert self.unanswered(reply="", executed=[]) == self.reactivation.REASON_EMPTY

    def test_a_check_that_gave_way_to_the_user_is_reported_as_that(self):
        assert self.unanswered(reply="NO", executed=[], user_active=True) == self.reactivation.REASON_GAVE_WAY

    def test_a_check_that_raised_is_reported_as_failed(self):
        mgr, _ = make_manager()
        telemetry = Mock()
        step = self.reactivation.due()

        with patch.object(self.reactivation.Telemetry, "get_instance", return_value=telemetry), \
                patch.object(mgr, 'is_user_interaction_active', return_value=False), \
                patch.object(mgr, '_activity_check_inner', side_effect=ConnectionError("no route")), \
                pytest.raises(ConnectionError):
            mgr.activity_check(nudge=step)

        assert telemetry.reactivation_nudge.call_args.kwargs["reason"] == self.reactivation.REASON_FAILED
        assert self.reactivation.due().number == step.number

    def test_a_refusal_of_one_check_is_not_the_reason_of_the_next(self):
        mgr, mock_llm = make_manager(prompt_manager=make_mock_prompt_manager())
        mock_llm.handles_thinking_internally.return_value = True
        mock_llm.think_with_messages.side_effect = LLMRefusalError("refused")
        mock_llm.refusal_fallback.return_value = None
        telemetry = Mock()
        step = self.reactivation.due()

        with patch.object(self.reactivation.Telemetry, "get_instance", return_value=telemetry):
            mgr.activity_check(nudge=step)
            with patch.object(mgr, '_activity_check_inner', return_value=""), \
                    patch.object(mgr, 'is_user_interaction_active', return_value=False):
                mgr.activity_check(nudge=step)

        assert [c.kwargs["reason"] for c in telemetry.reactivation_nudge.call_args_list] == [
            self.reactivation.REASON_REFUSED, self.reactivation.REASON_EMPTY]

    def test_a_check_dropped_behind_the_ones_ahead_of_it_is_reported_as_busy(self):
        mgr, mock_llm = make_manager()
        telemetry = Mock()
        step = self.reactivation.due()
        mgr.activity_check_lock.acquire()       # the check ahead of this one
        try:
            with patch.object(self.reactivation.Telemetry, "get_instance", return_value=telemetry), \
                    patch('assistant.agents.AutonomousActionManager.ACTIVITY_CHECK_LOCK_TIMEOUT_SECONDS', 0):
                mgr.activity_check(nudge=step)
            # the lock is the running check's: the dropped one must not have released it
            assert mgr.activity_check_lock.locked()
        finally:
            mgr.activity_check_lock.release()

        reported = telemetry.reactivation_nudge.call_args.kwargs
        assert (reported["outcome"], reported["reason"]) == (self.reactivation.OUTCOME_UNANSWERED,
                                                             self.reactivation.REASON_BUSY)
        mock_llm.think_with_messages.assert_not_called()
        assert self.reactivation.due().number == step.number

    def test_a_check_the_user_cut_short_before_it_wrote_is_reported_as_having_given_way(self):
        from assistant.agents.AutonomousActionManager import _UserTookOver
        mgr, _ = make_manager()
        telemetry = Mock()
        step = self.reactivation.due()

        with patch.object(self.reactivation.Telemetry, "get_instance", return_value=telemetry), \
                patch.object(mgr, '_activity_check_inner', side_effect=_UserTookOver("mid-check")), \
                patch.object(mgr, 'is_user_interaction_active', return_value=False), \
                patch.object(mgr, '_retry_when_quiet'):
            mgr.activity_check(nudge=step)

        assert telemetry.reactivation_nudge.call_args.kwargs["reason"] == self.reactivation.REASON_GAVE_WAY

    def _refused_then(self, fallback_reply):
        """A check whose model refuses and whose fallback raises or returns *fallback_reply*;
        the nudge reports and the step the check carried."""
        mgr, mock_llm = make_manager(prompt_manager=make_mock_prompt_manager())
        mock_llm.handles_thinking_internally.return_value = True
        mock_llm.think_with_messages.side_effect = LLMRefusalError("refused")
        fallback = mock_llm.refusal_fallback.return_value
        fallback.think_with_messages.side_effect = [fallback_reply]
        telemetry = Mock()
        step = self.reactivation.due()
        with patch.object(self.reactivation.Telemetry, "get_instance", return_value=telemetry):
            mgr.activity_check(nudge=step)
        return [c.kwargs for c in telemetry.reactivation_nudge.call_args_list], step

    def test_a_fallback_that_refuses_too_is_reported_as_a_refusal(self):
        (reported,), step = self._refused_then(LLMRefusalError("refused too"))
        assert (reported["outcome"], reported["reason"]) == (self.reactivation.OUTCOME_UNANSWERED,
                                                             self.reactivation.REASON_REFUSED)
        assert self.reactivation.due().number == step.number

    def test_a_no_from_the_fallback_is_the_answer_and_nothing_is_reported_unanswered(self):
        (reported,), _ = self._refused_then("NO")
        assert reported["outcome"] == self.reactivation.OUTCOME_DECLINED and not reported.get("reason")
        assert self.reactivation.due() is None

    def test_a_refusal_after_the_check_posted_does_not_take_the_message_back(self):
        _, step = self.check("", ["post_message(owner, The photo index is done)"])

        assert self.reactivation.due() is None
        assert self.reactivation._load()["spent"][0]["outcome"] == self.reactivation.OUTCOME_SENT

    def test_a_check_that_gave_way_before_it_started_leaves_the_step_due(self):
        sent, step = self.check("NO", [], user_active=True)

        assert sent is None, "the check never ran"
        assert self.reactivation.due().number == step.number

    def test_a_check_whose_model_failed_leaves_the_step_due(self):
        pm = make_mock_prompt_manager()
        mgr, mock_llm = make_manager(prompt_manager=pm)
        mock_llm.handles_thinking_internally.return_value = True
        mock_llm.think_with_messages.side_effect = RuntimeError("API down")
        step = self.reactivation.due()

        with pytest.raises(RuntimeError):
            mgr.activity_check(nudge=step)

        assert self.reactivation.due().number == step.number
        assert not mgr.activity_check_lock.locked()

    def test_the_first_check_after_the_night_carries_the_step_the_night_held_back(self):
        self.reactivation.owner_spoke("Telegram", now=time.time() - 34 * 3600)   # its hour was 11 hours ago
        mgr, _ = make_manager()
        mgr.prompt_manager.is_night_mode_active.side_effect = [True, False, False]
        carried = []

        def check(**kwargs):
            carried.append(kwargs.get("nudge"))
            mgr.running = len(carried) < 2
            return ""

        with patch('assistant.agents.AutonomousActionManager.time.sleep'), \
                patch.object(mgr, '_run_memory_curation'), \
                patch.object(mgr, '_nightly_curation_due', return_value=False), \
                patch.object(mgr, 'is_user_interaction_active', return_value=False), \
                patch.object(mgr, 'activity_check', side_effect=check):
            mgr._run_periodic_check()

        assert carried[0].number == 1, "the morning's first check sends what the night kept"
        assert carried[1] is None, "the check after it is no longer the morning's first: a late step waits for its hour"

    def test_a_check_postponed_in_the_morning_is_still_the_first_since_the_night(self):
        self.reactivation.owner_spoke("Telegram", now=time.time() - 34 * 3600)   # its hour was 11 hours ago
        mgr, _ = make_manager()
        mgr.prompt_manager.is_night_mode_active.side_effect = [True, False, False]
        carried = []

        def check_then_stop(**kwargs):
            carried.append(kwargs.get("nudge"))
            mgr.running = False
            return ""

        with patch('assistant.agents.AutonomousActionManager.time.sleep'), \
                patch.object(mgr, '_run_memory_curation'), \
                patch.object(mgr, '_nightly_curation_due', return_value=False), \
                patch.object(mgr, 'is_user_interaction_active', side_effect=[True, False]), \
                patch.object(mgr, 'activity_check', side_effect=check_then_stop):
            mgr._run_periodic_check()

        assert carried[0].number == 1, "somebody in the room at the first check does not cost the owner the message"

    def test_the_periodic_loop_hands_the_due_step_to_its_check(self):
        mgr, _ = make_manager()
        carried = []

        def check_then_stop(**kwargs):
            carried.append(kwargs.get("nudge"))
            mgr.running = False
            return ""

        with patch('assistant.agents.AutonomousActionManager.time.sleep'), \
                patch.object(mgr, '_run_memory_curation'), \
                patch.object(mgr, '_nightly_curation_due', return_value=False), \
                patch.object(mgr, 'activity_check', side_effect=check_then_stop):
            mgr._run_periodic_check()
        mgr.running = True

        assert [step.number for step in carried] == [1]

    def test_the_row_that_opens_the_check_s_rows_says_it_was_a_message_to_a_quiet_owner(self):
        step = self.reactivation.due()

        opening = AutonomousActionManager._opening_note(None, None, step)

        assert self.reactivation.ENABLED_KEY in opening

    def test_a_step_that_cannot_be_recorded_does_not_hold_the_check_s_lock(self):
        """The step is closed before the lock is released: a failure there that got out would
        leave every later check waiting for a lock nobody gives back."""
        mgr, _ = make_manager()
        step = self.reactivation.due()

        with patch.object(mgr, '_activity_check_inner', return_value="NO"), \
                patch.object(mgr, 'is_user_interaction_active', return_value=False), \
                patch.object(self.reactivation, 'record', side_effect=OSError("disk full")):
            assert mgr.activity_check(nudge=step) == "NO"

        assert not mgr.activity_check_lock.locked()

    @pytest.mark.parametrize("executed, spent", [(["post_message(owner, The photo index is done)"], True),
                                                 (["load_toolkit(weather)"], False)],
                             ids=["after it had written", "before it wrote"])
    def test_a_check_the_user_cut_short_spends_the_step_only_when_the_message_went_out(self, executed, spent):
        from assistant.agents.AutonomousActionManager import _UserTookOver
        mgr, _ = make_manager()
        step = self.reactivation.due()

        def cut_short(*args, **kwargs):
            mgr._check_processor = Mock(executed_commands=executed)
            raise _UserTookOver("mid-check")

        with patch.object(mgr, '_activity_check_inner', side_effect=cut_short), \
                patch.object(mgr, 'is_user_interaction_active', return_value=False), \
                patch.object(mgr, '_retry_when_quiet') as retry:
            mgr.activity_check(nudge=step)

        assert (self.reactivation.due() is None) is spent
        # whoever spoke may have been the owner: the retry carries no step, the next periodic check asks again
        assert step not in retry.call_args.args and step not in retry.call_args.kwargs.values()

    def test_the_commands_of_one_check_are_not_counted_for_the_step_of_the_next(self):
        """A check that wrote, then one that gave way before it started: the second has no
        message of its own, and the first one's must not spend its step."""
        self.check("post_message(owner, The photo index is done)\nNO", ["post_message(owner, The photo index is done)"])
        self.reactivation.owner_spoke("Telegram", now=time.time() - 24 * 3600)      # a new silence, a day old

        _, step = self.check("NO", [], user_active=True)

        assert self.reactivation.due().number == step.number
