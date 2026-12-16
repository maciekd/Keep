"""A subscription's limits as the vendors report them: the four readers, the merge of a call's
event into a whole reading, the refresh of a stale one, and what the callers are told."""
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from assistant import PlanUsage as module
from assistant.PlanUsage import CHATGPT_PLAN, CLAUDE_PLAN, FIVE_HOUR, WEEK, PlanUsage, reset_words

NOW = datetime(2026, 12, 14, 12, 0).timestamp()        # a Monday noon, the server's own time
LATER_TODAY = datetime(2026, 12, 14, 14, 20).timestamp()
NEXT_MONDAY = datetime(2026, 12, 21, 9, 0).timestamp()


class Clock:
    """The module's `time`, standing still until a test moves it."""

    def __init__(self, now: float = NOW):
        self.now = now

    def time(self) -> float:
        return self.now


@pytest.fixture
def clock():
    clock = Clock()
    with patch.object(module, "time", clock):
        yield clock


@pytest.fixture
def fetches(clock):
    """The fetch threads `reading()` would start, held instead of run: (target, args) each."""
    started = []

    def thread(target, args=(), **_):
        started.append((target, args))
        return SimpleNamespace(start=lambda: None)
    with patch.object(module.threading, "Thread", side_effect=thread):
        yield started


def usage(route=CLAUDE_PLAN, fetch=lambda: None) -> PlanUsage:
    return PlanUsage(route=lambda: route, fetchers={route: fetch} if route else {})


def claude_answer(five_hour=None, week=None, plan="pro") -> dict:
    """Claude Code's `get_usage` answer: a window is (percent, reset as epoch) or None."""
    def window(value):
        if value is None:
            return None
        percent, resets = value
        return {"utilization": round(percent), "utilization_precise": percent, "limit_dollars": None,
                "resets_at": datetime.fromtimestamp(resets, timezone.utc).isoformat()}
    return {"subscription_type": plan, "rate_limits_available": True,
            "rate_limits": {"five_hour": window(five_hour), "seven_day": window(week), "seven_day_opus": None,
                            "extra_usage": {"is_enabled": True}}}


def event(windows: dict, status="allowed", limited="five_hour", overage=False, resets=None) -> dict:
    """A `rate_limit_event`'s info: `windows` is field -> (share 0..1, reset)."""
    return {"status": status, "rateLimitType": limited, "isUsingOverage": overage, "resetsAt": resets,
            "unifiedWindows": {field: {"utilization": share, "resetsAt": reset, "status": "allowed"}
                               for field, (share, reset) in windows.items()}}


def codex_answer(primary=None, secondary=None, plan="plus", allowed=True) -> dict:
    """ChatGPT's usage answer: a window is (percent, seconds long, reset)."""
    def window(value):
        if value is None:
            return None
        percent, seconds, resets = value
        return {"used_percent": percent, "limit_window_seconds": seconds, "reset_at": resets}
    return {"plan_type": plan, "rate_limit": {"allowed": allowed, "primary_window": window(primary),
                                              "secondary_window": window(secondary)}, "credits": {"balance": "0"}}


def percents(reading) -> dict:
    return {w.key: w.percent for w in reading.windows}


@pytest.mark.unit
class TestClaudeUsageAnswer:
    def test_a_plan_without_a_five_hour_window_has_the_week_alone_at_its_precise_percent(self, fetches):
        plan = usage()
        plan.note_claude_usage(claude_answer(week=(12.1, NEXT_MONDAY), plan="max"))
        reading = plan.reading()
        assert reading.plan == "Claude Max"
        assert percents(reading) == {WEEK: 12.1}
        assert reading.window(WEEK).resets_at == NEXT_MONDAY, "the ISO reset, zone and all, is that moment"

    def test_both_windows_stand_the_shortest_first(self, fetches):
        plan = usage()
        plan.note_claude_usage(claude_answer(five_hour=(62.0, LATER_TODAY), week=(30.6, NEXT_MONDAY)))
        assert [w.key for w in plan.reading().windows] == [FIVE_HOUR, WEEK]

    def test_a_window_without_the_precise_figure_is_read_from_the_rounded_one(self, fetches):
        answer = claude_answer(five_hour=(62.0, LATER_TODAY))
        del answer["rate_limits"]["five_hour"]["utilization_precise"]
        plan = usage()
        plan.note_claude_usage(answer)
        assert percents(plan.reading()) == {FIVE_HOUR: 62.0}

    @pytest.mark.parametrize("answer", [{}, {"subscription_type": "pro", "rate_limits": None}, None, "busy"])
    def test_an_answer_that_names_no_limits_leaves_the_last_reading_standing(self, fetches, answer):
        plan = usage()
        plan.note_claude_usage(claude_answer(week=(40.0, NEXT_MONDAY)))
        plan.note_claude_usage(answer)
        assert percents(plan.reading()) == {WEEK: 40.0}


@pytest.mark.unit
class TestClaudeEvent:
    def test_an_events_share_is_a_fraction_of_the_window(self, fetches):
        plan = usage()
        plan.note_claude_event(event({"seven_day": (0.12, NEXT_MONDAY)}, limited="seven_day"))
        assert percents(plan.reading()) == {WEEK: pytest.approx(12.0)}

    def test_an_event_replaces_the_window_it_names_and_the_other_stays_as_last_read(self, fetches):
        plan = usage()
        plan.note_claude_usage(claude_answer(five_hour=(62.0, LATER_TODAY), week=(30.6, NEXT_MONDAY)))
        plan.note_claude_event(event({"five_hour": (0.84, LATER_TODAY)}))
        reading = plan.reading()
        assert percents(reading) == {FIVE_HOUR: pytest.approx(84.0), WEEK: 30.6}
        assert reading.plan == "Claude Pro", "an event names no plan: the one last read stands"

    def test_a_whole_reading_drops_a_window_the_plan_no_longer_has(self, fetches):
        plan = usage()
        plan.note_claude_event(event({"five_hour": (0.5, LATER_TODAY)}))
        plan.note_claude_usage(claude_answer(week=(10.0, NEXT_MONDAY)))
        assert percents(plan.reading()) == {WEEK: 10.0}

    def test_paid_usage_is_what_the_last_event_said_and_a_usage_answer_does_not_clear_it(self, fetches):
        plan = usage()
        plan.note_claude_event(event({"five_hour": (1.0, LATER_TODAY)}, overage=True))
        assert plan.reading().paid
        plan.note_claude_usage(claude_answer(five_hour=(100.0, LATER_TODAY)))
        assert plan.reading().paid, "the usage answer says whether credits are on, not whether they were drawn"
        plan.note_claude_event(event({"five_hour": (0.02, LATER_TODAY)}))
        assert not plan.reading().paid

    def test_a_refusal_marks_the_window_it_is_for_and_no_other(self, fetches):
        plan = usage()
        plan.note_claude_event(event({"five_hour": (0.97, LATER_TODAY), "seven_day": (0.4, NEXT_MONDAY)},
                                     status="rejected", limited="five_hour"))
        reading = plan.reading()
        assert reading.window(FIVE_HOUR).full and not reading.window(WEEK).full

    def test_a_refusal_that_carries_no_windows_still_fills_the_one_it_names(self, fetches):
        plan = usage()
        plan.note_claude_usage(claude_answer(five_hour=(91.0, LATER_TODAY), week=(40.0, NEXT_MONDAY)))
        refusal = event({}, status="rejected", limited="seven_day", resets=NEXT_MONDAY)
        plan.note_claude_event(refusal)
        reading = plan.reading()
        assert reading.window(WEEK).full and reading.window(WEEK).resets_at == NEXT_MONDAY
        assert not reading.window(FIVE_HOUR).full

    def test_a_window_of_a_kind_keep_does_not_show_is_left_out(self, fetches):
        plan = usage()
        plan.note_claude_event(event({"seven_day_opus": (0.9, NEXT_MONDAY), "seven_day": (0.2, NEXT_MONDAY)}))
        assert percents(plan.reading()) == {WEEK: pytest.approx(20.0)}


@pytest.mark.unit
class TestCodex:
    def test_the_usage_answer_gives_both_windows_and_the_plan(self, fetches):
        plan = usage(CHATGPT_PLAN)
        plan.note_codex_usage(codex_answer(primary=(1, 18000, LATER_TODAY), secondary=(2, 604800, NEXT_MONDAY),
                                           plan="team"))
        reading = plan.reading()
        assert reading.plan == "ChatGPT Team"
        assert percents(reading) == {FIVE_HOUR: 1.0, WEEK: 2.0}
        assert reading.window(FIVE_HOUR).resets_at == LATER_TODAY

    def test_a_plan_whose_first_window_is_a_week_long_shows_it_as_the_week(self, fetches):
        plan = usage(CHATGPT_PLAN)
        plan.note_codex_usage(codex_answer(primary=(35, 604800, NEXT_MONDAY), plan="go"))
        assert percents(plan.reading()) == {WEEK: 35.0}

    def test_a_window_that_does_not_say_its_length_is_told_by_its_place(self, fetches):
        plan = usage(CHATGPT_PLAN)
        plan.note_codex_usage(codex_answer(primary=(5, None, LATER_TODAY), secondary=(6, None, NEXT_MONDAY)))
        assert percents(plan.reading()) == {FIVE_HOUR: 5.0, WEEK: 6.0}

    def test_a_full_window_of_an_account_that_is_not_allowed_is_refusing(self, fetches):
        plan = usage(CHATGPT_PLAN)
        plan.note_codex_usage(codex_answer(primary=(100, 18000, LATER_TODAY), secondary=(50, 604800, NEXT_MONDAY),
                                           allowed=False))
        reading = plan.reading()
        assert reading.window(FIVE_HOUR).refused and not reading.window(WEEK).refused

    def test_the_headers_of_an_answer_carry_the_same_as_text(self, fetches):
        plan = usage(CHATGPT_PLAN)
        plan.note_codex_headers({"x-codex-plan-type": "plus", "x-codex-primary-used-percent": "41",
                                 "x-codex-primary-window-minutes": "300",
                                 "x-codex-primary-reset-at": str(int(LATER_TODAY)),
                                 "x-codex-secondary-used-percent": "7",
                                 "x-codex-secondary-window-minutes": "10080",
                                 "x-codex-secondary-reset-at": str(int(NEXT_MONDAY)),
                                 "x-codex-credits-balance": ""})
        reading = plan.reading()
        assert (reading.plan, percents(reading)) == ("ChatGPT Plus", {FIVE_HOUR: 41.0, WEEK: 7.0})
        assert reading.window(WEEK).resets_at == int(NEXT_MONDAY)

    def test_an_answer_whose_headers_name_no_window_leaves_the_last_reading_standing(self, fetches):
        """An error page, or an answer of another address: it says nothing about the limits."""
        plan = usage(CHATGPT_PLAN)
        plan.note_codex_usage(codex_answer(primary=(41, 18000, LATER_TODAY), secondary=(7, 604800, NEXT_MONDAY)))
        plan.note_codex_headers({"content-type": "application/json"})
        assert percents(plan.reading()) == {FIVE_HOUR: 41.0, WEEK: 7.0}


@pytest.mark.unit
class TestResetInMilliseconds:
    """A reset a vendor writes in milliseconds would read as a day tens of thousands of years off:
    no window would ever be past its reset, and its words could not be worked out."""

    def test_the_usage_answer_in_milliseconds_is_the_same_moment(self, fetches):
        plan = usage(CHATGPT_PLAN)
        plan.note_codex_usage(codex_answer(primary=(41, 18000, int(LATER_TODAY * 1000))))
        assert plan.reading().window(FIVE_HOUR).resets_at == pytest.approx(LATER_TODAY)

    def test_a_header_and_an_event_in_milliseconds_are_too(self, fetches):
        plan = usage(CHATGPT_PLAN)
        plan.note_codex_headers({"x-codex-primary-used-percent": "41", "x-codex-primary-window-minutes": "300",
                                 "x-codex-primary-reset-at": str(int(LATER_TODAY * 1000))})
        claude = usage()
        claude.note_claude_event(event({"seven_day": (0.2, NEXT_MONDAY * 1000)}))
        assert plan.reading().window(FIVE_HOUR).resets_at == pytest.approx(LATER_TODAY)
        assert claude.reading().window(WEEK).resets_at == pytest.approx(NEXT_MONDAY)

    def test_a_window_in_milliseconds_stops_holding_once_its_reset_has_passed(self, fetches):
        plan = usage(CHATGPT_PLAN)
        plan.note_codex_usage(codex_answer(primary=(95, 18000, int(LATER_TODAY * 1000))))
        assert plan.background_hold(now=LATER_TODAY - 1) and plan.background_hold(now=LATER_TODAY + 1) is None


@pytest.mark.unit
class TestReading:
    def test_on_no_plan_route_there_is_nothing_to_read_and_nothing_is_fetched(self, fetches):
        plan = usage(None)
        plan.note_claude_usage(claude_answer(week=(10.0, NEXT_MONDAY)))
        assert plan.reading() is None and fetches == []

    def test_the_reading_of_another_route_is_not_this_ones(self, fetches):
        """The install moved from one subscription to the other: the old plan's windows are gone."""
        route = [CLAUDE_PLAN]
        plan = PlanUsage(route=lambda: route[0], fetchers={})
        plan.note_claude_usage(claude_answer(week=(10.0, NEXT_MONDAY)))
        route[0] = CHATGPT_PLAN
        assert plan.reading() is None

    def test_the_first_asking_fetches_once_however_often_it_is_asked_meanwhile(self, fetches):
        plan = usage()
        assert plan.reading() is None
        plan.reading()
        plan.reading()
        assert [args for _, args in fetches] == [(CLAUDE_PLAN,)]

    def test_what_the_fetch_brings_is_the_reading_and_stands_until_it_is_stale(self, fetches, clock):
        plan = usage(fetch=lambda: claude_answer(five_hour=(62.0, LATER_TODAY), week=(31.0, NEXT_MONDAY)))
        plan.reading()
        target, args = fetches.pop()
        target(*args)
        clock.now += PlanUsage.STALE_SECONDS - 1
        assert percents(plan.reading()) == {FIVE_HOUR: 62.0, WEEK: 31.0}
        assert fetches == []
        clock.now += 2
        assert plan.reading() is not None, "a stale reading is still shown while the new one is fetched"
        assert len(fetches) == 1

    def test_the_chatgpt_route_reads_its_own_answer(self, fetches):
        plan = usage(CHATGPT_PLAN, fetch=lambda: codex_answer(primary=(3, 18000, LATER_TODAY)))
        plan.refresh()
        assert percents(plan.reading()) == {FIVE_HOUR: 3.0}

    def test_what_a_backend_hands_over_counts_as_a_reading_no_fetch_follows_it(self, fetches, clock):
        plan = usage()
        plan.note_claude_event(event({"five_hour": (0.3, LATER_TODAY)}))
        clock.now += PlanUsage.STALE_SECONDS - 1
        plan.reading()
        assert fetches == []

    @pytest.mark.parametrize("fetch", [lambda: None, lambda: 1 / 0])
    def test_a_fetch_that_brings_nothing_keeps_the_reading_and_is_tried_again_when_stale(self, fetches, clock, fetch):
        plan = usage(fetch=fetch)
        plan.note_claude_usage(claude_answer(week=(40.0, NEXT_MONDAY)))
        clock.now += PlanUsage.STALE_SECONDS + 1
        plan.reading()
        target, args = fetches.pop()
        target(*args)
        assert percents(plan.reading()) == {WEEK: 40.0}
        assert fetches == [], "not asked again at once"
        clock.now += PlanUsage.STALE_SECONDS + 1
        plan.reading()
        assert len(fetches) == 1


@pytest.mark.unit
class TestBackgroundHold:
    def held(self, five_hour, week=10.0, **kwargs):
        plan = usage()
        plan.note_claude_usage(claude_answer(five_hour=(five_hour, LATER_TODAY), week=(week, NEXT_MONDAY)))
        return plan.background_hold(**kwargs)

    def test_under_the_mark_background_work_runs(self, fetches):
        assert self.held(PlanUsage.GIVE_WAY_PERCENT - 1) is None

    def test_at_the_mark_it_waits_and_the_reason_names_the_plan_the_window_and_the_reset(self, fetches):
        reason = self.held(PlanUsage.GIVE_WAY_PERCENT)
        assert "Claude Pro" in reason and "5-hour" in reason and "14:20" in reason

    def test_the_week_holds_it_as_well(self, fetches):
        assert "weekly" in self.held(10.0, week=95.0)

    def test_a_window_whose_reset_has_passed_holds_nothing(self, fetches):
        assert self.held(99.0, now=LATER_TODAY + 1) is None

    def test_a_refused_window_holds_whatever_its_percent(self, fetches):
        plan = usage()
        plan.note_claude_usage(claude_answer(five_hour=(20.0, LATER_TODAY)))
        plan.mark_refused(CLAUDE_PLAN)
        assert plan.background_hold() is not None

    def test_before_the_first_reading_nothing_is_held(self, fetches):
        assert usage().background_hold() is None

    def test_a_hold_is_logged_when_it_begins_and_when_it_ends_not_at_every_asking(self, fetches):
        plan = usage()
        with patch.object(module, "info") as log:
            plan.note_claude_usage(claude_answer(five_hour=(90.0, LATER_TODAY)))
            plan.background_hold()
            plan.background_hold()
            assert log.call_count == 1
            plan.note_claude_usage(claude_answer(five_hour=(5.0, LATER_TODAY)))
            plan.background_hold()
            plan.background_hold()
            assert log.call_count == 2


@pytest.mark.unit
class TestRefusal:
    def test_nothing_full_is_no_sentence(self, fetches):
        plan = usage()
        plan.note_claude_usage(claude_answer(five_hour=(99.0, LATER_TODAY)))
        assert plan.refusal() is None

    def test_a_full_window_is_named_with_its_reset(self, fetches):
        plan = usage()
        plan.note_claude_usage(claude_answer(five_hour=(40.0, LATER_TODAY), week=(100.0, NEXT_MONDAY), plan="max"))
        sentence = plan.refusal()
        assert "Claude Max" in sentence and "weekly" in sentence and "Mon 09:00" in sentence

    def test_a_full_window_whose_reset_has_passed_is_not_the_one_that_blocks(self, fetches):
        """The 5-hour window filled, reset, and now the week is what the vendor refuses for."""
        plan = usage()
        plan.note_claude_usage(claude_answer(five_hour=(100.0, LATER_TODAY), week=(100.0, NEXT_MONDAY)))
        assert "5-hour" in plan.refusal(now=LATER_TODAY - 1)
        after = plan.refusal(now=LATER_TODAY + 1)
        assert "weekly" in after and "5-hour" not in after
        assert plan.refusal(now=NEXT_MONDAY + 1) is None, "both have reset: nothing is known to block"

    def test_a_refusal_that_names_no_window_is_laid_on_the_fullest(self, fetches):
        plan = usage(CHATGPT_PLAN)
        plan.note_codex_usage(codex_answer(primary=(30, 18000, LATER_TODAY), secondary=(88, 604800, NEXT_MONDAY)))
        plan.mark_refused(CHATGPT_PLAN)
        reading = plan.reading()
        assert reading.window(WEEK).refused and not reading.window(FIVE_HOUR).refused
        assert "weekly" in plan.refusal()

    def test_a_backend_that_knows_the_window_names_it(self, fetches):
        plan = usage(CHATGPT_PLAN)
        plan.note_codex_usage(codex_answer(primary=(30, 18000, LATER_TODAY), secondary=(88, 604800, NEXT_MONDAY)))
        plan.mark_refused(CHATGPT_PLAN, FIVE_HOUR)
        assert "5-hour" in plan.refusal()

    def test_another_routes_refusal_marks_nothing_here(self, fetches):
        plan = usage()
        plan.note_claude_usage(claude_answer(five_hour=(30.0, LATER_TODAY)))
        plan.mark_refused(CHATGPT_PLAN)
        assert plan.refusal() is None


@pytest.mark.unit
class TestResetWords:
    def test_a_reset_today_is_its_time(self):
        assert reset_words(LATER_TODAY, NOW) == "14:20"

    def test_a_reset_another_day_names_the_day(self):
        assert reset_words(NEXT_MONDAY, NOW) == "Mon 09:00"

    def test_a_window_without_a_reset_has_no_words(self):
        assert reset_words(None, NOW) == ""

    @pytest.mark.parametrize("unreadable", [1e18, float("inf"), float("nan"), -1e18])
    def test_a_reset_no_clock_can_read_has_no_words_either(self, unreadable):
        """The Dashboard asks once a frame: a vendor's odd value must not take the tab down."""
        assert reset_words(unreadable, NOW) == ""

    def test_a_refusal_with_an_unreadable_reset_is_still_a_sentence(self, fetches):
        plan = usage()
        plan.note_claude_event(event({}, status="rejected", limited="five_hour", resets=float("inf")))
        assert "5-hour" in plan.refusal()


class TestWhoIsAsked:
    """With no fetchers handed in, a route's limits are asked of its own vendor's probe."""

    @pytest.mark.parametrize("route, plan", [(CLAUDE_PLAN, "Claude Max"), (CHATGPT_PLAN, "ChatGPT Team")])
    def test_each_route_asks_its_own_vendor(self, fetches, monkeypatch, route, plan):
        from common import ChatGPTLogin, ClaudeCli
        monkeypatch.setattr(ClaudeCli, "usage", lambda: {
            "subscription_type": "max", "rate_limits": {"seven_day": {"utilization": 12, "resets_at": NEXT_MONDAY}}})
        monkeypatch.setattr(ChatGPTLogin, "usage", lambda: {
            "plan_type": "team", "rate_limit": {"primary_window": {"used_percent": 30, "limit_window_seconds": 18000}}})
        usage = PlanUsage(route=lambda: route)
        usage.refresh()
        assert usage.reading().plan == plan
