"""assistant.Dashboard: what the dashboards' boxes say — the console's tab and the app's draw
them, each in its own colours."""
import json
import re
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from assistant import Dashboard
from assistant import PlanUsage as plan_module
from assistant.PlanUsage import CHATGPT_PLAN, CLAUDE_PLAN, PlanUsage
from assistant.integration.Integration import IntegrationState
from assistant.integration.IntegrationMonitor import DisabledIntegration

from common import Platform
from common.AnthropicCost import AnthropicCost, Reading as CostReading

from .dashboard_fakes import GB, OvenIntegration, install, needs_mac, prompt_manager, reading, status

NOW = 1_800_000_000.0


@pytest.mark.unit
class TestMachine:
    def test_a_mac_goes_by_its_chip_and_says_its_cores_and_memory(self, monkeypatch):
        install(monkeypatch, machine=reading("Apple M4 Max", gpu_cores=32, cpu_cores=14, memory_gb=36))
        box = Dashboard.machine()
        assert box.name == "Apple M4 Max"
        assert all(fact in box.detail for fact in ("32-core GPU", "14-core CPU", "36GB"))

    def test_its_rows_are_the_cpu_the_gpu_and_the_gpus_memory_each_with_its_bar(self, monkeypatch):
        install(monkeypatch, machine=reading(cpu=12.4, gpu=42, gpu_memory=9 * GB, gpu_memory_share=0.25))
        rows = Dashboard.machine().rows
        assert [(row.name, row.value) for row in rows] == [("CPU", "12%"), ("GPU", "42%"), ("GPU memory", "9.0 GB")]
        assert [row.share for row in rows] == pytest.approx([0.124, 0.42, 0.25])

    def test_a_machine_with_no_gpu_to_read_goes_by_its_system_and_shows_the_cpu_alone(self, monkeypatch):
        monkeypatch.setattr(Platform, "current", lambda: Platform.LINUX)
        install(monkeypatch, machine=reading(model="", cpu_cores=8, memory_gb=16, cpu=37.0, gpu=None))
        box = Dashboard.machine()
        assert box.name == Platform.label() and "GPU" not in box.detail
        assert all(fact in box.detail for fact in ("8-core CPU", "16GB"))
        assert [(row.name, row.value, row.share) for row in box.rows] == [("CPU", "37%", 0.37)]

    def test_a_temperature_that_was_read_is_the_last_row_its_bar_against_the_scale(self, monkeypatch):
        install(monkeypatch, machine=reading(cpu_temperature=54.6))
        rows = Dashboard.machine().rows
        assert [row.name for row in rows] == ["CPU", "GPU", "GPU memory", "CPU temp"]
        assert (rows[-1].value, rows[-1].state) == ("55°C", "ok")
        assert rows[-1].share == pytest.approx(54.6 / Dashboard.TEMP_SCALE_MAX_C)

    def test_without_a_temperature_there_is_no_such_row(self, monkeypatch):
        install(monkeypatch, machine=reading(cpu_temperature=None))
        assert "CPU temp" not in [row.name for row in Dashboard.machine().rows]

    @pytest.mark.parametrize("celsius, state", [(74.9, "ok"), (75.0, "warm"), (94.9, "warm"), (95.0, "hot"), (140.0, "hot")])
    def test_a_temperature_is_warm_and_hot_from_the_thresholds_on(self, monkeypatch, celsius, state):
        install(monkeypatch, machine=reading(cpu_temperature=celsius))
        row = Dashboard.machine().rows[-1]
        assert row.state == state and 0.0 <= row.share <= 1.0, "a reading over the scale fills the bar and no more"

    def test_the_other_rows_have_no_zones(self, monkeypatch):
        install(monkeypatch, machine=reading(cpu=99.0, gpu=100))
        assert {row.state for row in Dashboard.machine().rows} == {"ok"}

    def test_memory_that_could_not_be_read_is_left_out_of_the_words(self, monkeypatch):
        install(monkeypatch, machine=reading(memory_gb=0))
        assert "GB" not in Dashboard.machine().detail

    @pytest.mark.parametrize("size, text", [(0, "0 B"), (512, "512 B"), (1536, "1.5 KB"), (5 * 1024 ** 2, "5.0 MB"),
                                            (GB - 1, "1024.0 MB"), (9 * GB + GB // 2, "9.5 GB")])
    def test_a_size_reads_in_its_largest_unit(self, size, text):
        assert Dashboard.format_bytes(size) == text


@pytest.mark.unit
class TestFeedRow:
    def test_live_is_a_full_bar_with_the_count_and_the_feeds_noun(self):
        row = Dashboard.feed_row("iMessage", status(items="messages"))
        assert (row.state, row.paused, row.progress, row.text) == ("live", False, 1.0, "23 436 messages")
        assert Dashboard.feed_row("Indigo", status(stored=512, items="events")).text == "512 events", \
            "an uncountable feed shows its rows"

    def test_a_catch_up_whose_counts_meet_shows_the_count_once(self):
        assert Dashboard.feed_row("Photos", status("catching_up", stored=10, total=10, remaining=0)).text == "10 items"

    def test_catching_up_with_a_count_shows_done_over_total_split_by_thousands(self):
        row = Dashboard.feed_row("iCloud Photos", status("catching_up", progress=0.34, stored=1234, total=23356, remaining=22122))
        assert (row.state, row.name, row.progress, row.text) == ("catching_up", "Photos", 0.34, "1 234 / 23 356 items")
        assert (row.count, row.detail) == ("1 234", "/ 23 356 items"), "the count stands alone: the screens line it up"

    def test_catching_up_with_an_eta_appends_it_in_one_rounded_unit(self):
        def text(eta):
            return Dashboard.feed_row("Photos", status("catching_up", stored=1234, total=22313, remaining=21079, eta_seconds=eta)).text
        assert text(13 * 3600) == "1 234 / 22 313 items ETA: 13h"
        assert text(13 * 60 + 20) == "1 234 / 22 313 items ETA: 13m"
        assert text(45) == "1 234 / 22 313 items ETA: 45s"
        assert text(3 * 86400) == "1 234 / 22 313 items ETA: 3d"
        assert text(47 * 3600) == "1 234 / 22 313 items ETA: 47h", "days only from two days up"
        assert text(None) == "1 234 / 22 313 items"

    def test_catching_up_without_a_count_is_indeterminate_and_shows_its_rows(self):
        row = Dashboard.feed_row("Indigo", status("catching_up", stored=1345))
        assert (row.progress, row.text) == (None, "1 345 items")

    def test_paused_says_only_that_and_keeps_how_far_it_came(self):
        row = Dashboard.feed_row("Indigo", status("catching_up", progress=0.5, stored=5, total=10, remaining=5, paused=True))
        assert (row.paused, row.text, row.count, row.progress) == (True, "paused", "", 0.5)

    def test_stopped_and_failed_are_empty_bars_saying_only_that(self):
        row = Dashboard.feed_row("Telegram", status("stopped", last_error="no session file"))
        assert (row.state, row.progress, row.text) == ("stopped", 0.0, "stopped")
        failed = Dashboard.feed_row("Telegram", status("failed", paused=True))
        assert (failed.paused, failed.text) == (False, "failed"), "a dead feed is never shown as paused"

    def test_starting_is_an_empty_bar(self):
        row = Dashboard.feed_row("iMessage", status("starting"))
        assert (row.state, row.progress, row.text) == ("starting", 0.0, "starting")


@pytest.mark.unit
class TestFeeds:
    def test_a_row_per_running_feed_in_the_order_they_were_started(self, monkeypatch):
        install(monkeypatch, feeds={"Telegram": status(), "iCloud Photos": status("catching_up"), "iMessage": status("starting")})
        assert [row.name for row in Dashboard.feeds().rows] == ["Telegram", "Photos", "iMessage"]

    def test_the_total_sums_every_feeds_rows_whatever_their_nouns(self, monkeypatch):
        install(monkeypatch, feeds={"a": status(stored=1000, items="messages"), "b": status("catching_up", stored=500)})
        assert Dashboard.feeds().total == "1 500"

    def test_a_feed_with_no_count_yet_adds_nothing_and_a_thousand_is_split(self, monkeypatch):
        # A stopped feed that never stored a row reports stored=None: it counts as nothing,
        # and exactly 1000 is the first count the thousands split touches.
        install(monkeypatch, feeds={"a": status(stored=1000), "b": status("stopped", stored=None)})
        box = Dashboard.feeds()
        assert box.rows[1].text == "stopped" and box.total == "1 000"

    def test_a_paused_feeds_rows_still_count_in_the_total(self, monkeypatch):
        install(monkeypatch, feeds={"a": status(stored=1000), "b": status("catching_up", stored=500, total=900,
                                                                        remaining=400, progress=0.5, paused=True)})
        box = Dashboard.feeds()
        assert box.rows[1].text == "paused" and box.total == "1 500"

    def test_a_feed_that_went_between_the_listing_and_its_status_is_left_out(self, monkeypatch):
        install(monkeypatch, feeds={"a": status(stored=7), "gone": None})
        box = Dashboard.feeds()
        assert [row.name for row in box.rows] == ["a"] and box.total == "7"

    def test_no_feeds_is_an_empty_box(self, monkeypatch):
        install(monkeypatch)
        assert Dashboard.feeds().rows == []


@pytest.mark.unit
class TestIntegrations:
    """Every integration is a row: the enabled ones first, the disabled ones after them."""

    def test_enabled_come_first_and_each_group_is_sorted_by_name(self, monkeypatch):
        install(monkeypatch, integrations=[("Ring", "disabled"), ("iMessage", "ok"), ("Arlo", "disabled"), ("Gmail", "error")])
        assert [row.name for row in Dashboard.integrations().rows] == ["Gmail", "iMessage", "Arlo", "Ring"]

    def test_the_order_by_name_ignores_case(self, monkeypatch):
        install(monkeypatch, integrations=[("iCloud", "ok"), ("Tesla", "ok"), ("arlo", "ok")])
        assert [row.name for row in Dashboard.integrations().rows] == ["arlo", "iCloud", "Tesla"]

    def test_disabled_integrations_are_not_dropped(self, monkeypatch):
        install(monkeypatch, integrations=[("Arlo", "disabled")])
        assert [row.name for row in Dashboard.integrations().rows] == ["Arlo"]

    def test_the_counts_are_the_working_ones_of_the_enabled_ones(self, monkeypatch):
        install(monkeypatch, integrations=[("Arlo", "disabled"), ("Gmail", "error"), ("iMessage", "ok"), ("Ring", "needs_2fa"),
                                           ("Tesla", "ok"), ("Volvo", "unknown")])
        box = Dashboard.integrations()
        assert (box.ok, box.enabled) == (2, 5)

    def test_an_enabled_one_that_is_not_working_asks_for_attention(self, monkeypatch):
        states = [state for state in IntegrationState]
        install(monkeypatch, integrations=[(f"I{i}", state.value) for i, state in enumerate(states)])
        attention = {row.state for row in Dashboard.integrations().rows if row.attention}
        assert attention == {"warning", "error", "not_configured", "needs_2fa", "rate_limited"}, \
            "not one that works, is still starting or is off"

    def test_every_state_reads_as_words_of_its_own(self, monkeypatch):
        install(monkeypatch, integrations=[(f"I{i}", state.value) for i, state in enumerate(IntegrationState)])
        words = [row.status for row in Dashboard.integrations().rows]
        assert all(words) and len(set(words)) == len(words)

    def test_one_that_needs_macos_says_so_instead_of_disabled(self, monkeypatch):
        install(monkeypatch, integrations=[("Ring", "disabled"), needs_mac()])
        oven, ring = Dashboard.integrations().rows
        assert (oven.name, oven.state, oven.attention) == ("Oven", "disabled", False)
        assert oven.status != ring.status and "macOS" in oven.status

    def test_a_row_says_what_the_integration_is_behind_a_stand_in_too(self, monkeypatch):
        install(monkeypatch, integrations=[DisabledIntegration(OvenIntegration), ("Ring", "ok")])
        oven, ring = sorted(Dashboard.integrations().rows, key=lambda row: row.name)
        assert oven.description == "Bakes", "the class's own first paragraph, without its full stop"
        assert ring.description == "", "a class that says nothing of itself"

    @pytest.mark.parametrize("state", [IntegrationState.DISABLED, IntegrationState.NOT_CONFIGURED, IntegrationState.NEEDS_2FA])
    def test_a_state_the_owner_can_do_something_about_has_a_question_naming_the_integration(self, monkeypatch, state):
        install(monkeypatch, integrations=[("Ring", state.value)])
        assert "Ring" in Dashboard.integrations().rows[0].ask

    def test_each_of_those_states_asks_something_else(self, monkeypatch):
        install(monkeypatch, integrations=[(f"I{i}", state.value) for i, state in enumerate(Dashboard.ASKS)])
        rows = Dashboard.integrations().rows
        assert len({row.ask.replace(row.name, "") for row in rows}) == len(rows) == len(Dashboard.ASKS)

    @pytest.mark.parametrize("state", sorted(set(IntegrationState) - set(Dashboard.ASKS), key=lambda state: state.value))
    def test_any_other_state_has_nothing_to_ask(self, monkeypatch, state):
        install(monkeypatch, integrations=[("Ring", state.value)])
        assert Dashboard.integrations().rows[0].ask == ""

    def test_one_that_needs_macos_cannot_be_turned_on_and_has_nothing_to_ask(self, monkeypatch):
        install(monkeypatch, integrations=[needs_mac()])
        oven = Dashboard.integrations().rows[0]
        assert oven.ask == "" and oven.description == "Bakes"


@pytest.mark.unit
class TestPrompt:
    STATS = [("home_devices", 2048, NOW - 12), ("calendar", 0, NOW - 90), ("history", 1024, NOW - 3600), ("static", 4096, 0.0)]

    def rows(self, stats=None, **manager):
        return Dashboard.prompt(prompt_manager(stats or self.STATS, **manager), now=NOW).rows

    def test_a_row_per_section_in_the_managers_order_named_as_words(self):
        assert [row.name for row in self.rows()] == ["Home devices", "Calendar", "History", "Static"]

    def test_a_row_says_its_size_in_kilobytes_and_its_share_of_the_largest(self):
        home, calendar, history, static = self.rows()
        assert (home.bytes, home.size, home.share) == (2048, "2.0 KB", 0.5)
        assert (calendar.size, calendar.share) == ("0.0 KB", 0.0)
        assert (history.share, static.share) == (0.25, 1.0)

    def test_sections_that_are_all_empty_have_no_share_and_do_not_divide_by_zero(self):
        assert [row.share for row in self.rows([("calendar", 0, 0.0), ("static", 0, 0.0)])] == [0.0, 0.0]

    def test_the_age_is_seconds_under_a_minute_then_whole_minutes(self):
        ages = [row.age for row in self.rows([("a", 1, NOW - 12), ("b", 1, NOW - 59.9), ("c", 1, NOW - 60), ("d", 1, NOW - 3599)])]
        assert ages == ["12s", "59s", "1m", "59m"]

    def test_a_section_that_never_changed_or_changed_just_now_has_no_age(self):
        assert [row.age for row in self.rows([("static", 1, 0.0), ("home", 1, NOW - 0.4)])] == ["", ""]

    def test_recent_is_a_change_within_the_last_half_minute(self):
        recent = [row.recent for row in self.rows([("a", 1, NOW - 1), ("b", 1, NOW - 29), ("c", 1, NOW - 30),
                                                   ("d", 1, NOW - 0.4), ("e", 1, 0.0)])]
        assert recent == [True, True, False, False, False], "not one that changed this very second, nor one that never did"

    def test_the_total_is_the_prompt_and_the_history_in_bytes(self):
        box = Dashboard.prompt(prompt_manager(self.STATS, prompt="å" * 1024), now=NOW)      # two bytes each
        assert box.total == "3.0 KB" and not box.over_budget

    def test_over_budget_is_a_total_past_the_budget(self):
        budget = Dashboard.PROMPT_BUDGET_BYTES
        at = Dashboard.prompt(prompt_manager([("history", 1024, 0.0)], prompt="x" * (budget - 1024)), now=NOW)
        over = Dashboard.prompt(prompt_manager([("history", 1024, 0.0)], prompt="x" * (budget - 1023)), now=NOW)
        assert (at.over_budget, over.over_budget) == (False, True)

    def test_before_the_first_prompt_is_built_the_rows_stand_without_a_total(self):
        box = Dashboard.prompt(prompt_manager(self.STATS, prompt=""), now=NOW)
        assert len(box.rows) == 4 and (box.total, box.over_budget) == ("", False)

    @pytest.mark.parametrize("manager", [None, prompt_manager([])])
    def test_no_manager_or_no_sections_is_an_empty_box(self, manager):
        box = Dashboard.prompt(manager, now=NOW)
        assert (box.rows, box.total, box.over_budget) == ([], "", False)


@pytest.fixture
def plan_usage(monkeypatch):
    """`plan_usage(route)` → the limits of an install on that route (None: on no subscription),
    which asks no vendor; it is the one `Dashboard.snapshot` reads as well."""
    monkeypatch.setattr(plan_module.threading, "Thread", lambda **_: SimpleNamespace(start=lambda: None))

    def build(route):
        usage = PlanUsage(route=lambda: route, fetchers={})
        monkeypatch.setattr(PlanUsage, "_shared", usage)
        return usage
    return build


SOON, NEXT_WEEK = NOW + 3600, NOW + 6 * 86400


def claude_limits(usage: PlanUsage, five_hour: float, week: float, plan: str = "pro"):
    """Claude Code's usage answer for a plan this full, its short window resetting within the hour."""
    def window(percent, resets):
        return {"utilization_precise": percent, "resets_at": datetime.fromtimestamp(resets, timezone.utc).isoformat()}
    usage.note_claude_usage({"subscription_type": plan, "rate_limits": {"five_hour": window(five_hour, SOON),
                                                                        "seven_day": window(week, NEXT_WEEK)}})


@pytest.mark.unit
class TestPlan:
    def test_on_an_api_key_or_a_local_model_the_box_has_no_name(self, plan_usage):
        assert Dashboard.plan(plan_usage(None), NOW) == Dashboard.PlanBox("", [], "")

    @pytest.mark.parametrize("route, vendor", [(CLAUDE_PLAN, "Claude"), (CHATGPT_PLAN, "ChatGPT")])
    def test_before_the_first_reading_the_box_stands_under_the_vendors_name_and_says_it_is_reading(
            self, plan_usage, route, vendor):
        box = Dashboard.plan(plan_usage(route), NOW)
        assert (box.name, box.rows) == (vendor, []) and box.note

    def test_a_row_per_window_the_shortest_first_with_its_percent_and_reset(self, plan_usage):
        usage = plan_usage(CLAUDE_PLAN)
        claude_limits(usage, 62.4, 31.0)
        box = Dashboard.plan(usage, NOW)
        assert box.name == "Claude Pro" and box.note == ""
        assert [(row.name, row.value, row.state) for row in box.rows] == [("5 h", "62%", "ok"), ("Week", "31%", "ok")]
        assert [row.share for row in box.rows] == [pytest.approx(0.624), pytest.approx(0.31)]
        short, week = (row.resets for row in box.rows)
        assert re.fullmatch(r"\d\d:\d\d", short), "a reset today is a time"
        assert re.fullmatch(r"[A-Z][a-z]{2} \d\d:\d\d", week), "another day's names the day"

    def test_a_window_turns_warm_where_background_work_gives_way_and_the_box_says_it_waits(self, plan_usage):
        usage = plan_usage(CLAUDE_PLAN)
        claude_limits(usage, PlanUsage.GIVE_WAY_PERCENT - 1, 10.0)
        calm = Dashboard.plan(usage, NOW)
        claude_limits(usage, PlanUsage.GIVE_WAY_PERCENT, 10.0)
        held = Dashboard.plan(usage, NOW)
        assert ([row.state for row in calm.rows], calm.note) == (["ok", "ok"], "")
        assert [row.state for row in held.rows] == ["warm", "ok"] and held.note

    def test_a_window_the_vendor_refuses_for_is_hot_and_its_bar_is_never_longer_than_full(self, plan_usage):
        usage = plan_usage(CLAUDE_PLAN)
        claude_limits(usage, 104.0, 10.0)
        usage.mark_refused(CLAUDE_PLAN)
        [short, week] = Dashboard.plan(usage, NOW).rows
        assert (short.state, short.share, week.state) == ("hot", 1.0, "ok")

    def test_paid_usage_is_what_the_note_says_first(self, plan_usage):
        usage = plan_usage(CLAUDE_PLAN)
        claude_limits(usage, 100.0, 10.0)
        waiting = Dashboard.plan(usage, NOW).note
        usage.note_claude_event({"status": "allowed", "isUsingOverage": True, "unifiedWindows": {}})
        paid = Dashboard.plan(usage, NOW).note
        assert "paid" in paid and paid != waiting


@pytest.mark.unit
class TestCost:
    DAYS = tuple(date(2026, 12, 14) - timedelta(days=ago) for ago in range(59, -1, -1))     # as they are read: two months

    def box(self, plan_usage, daily, keys, error=""):
        return Dashboard.cost(CostReading(self.DAYS, keys, daily, error), plan_usage(None))

    def test_the_box_is_the_last_month_with_a_row_per_key_whose_amounts_stand_under_the_days(self, plan_usage):
        box = self.box(plan_usage, {"2026-12-14": {"keep": 4.0}, "2026-12-13": {"keep": 12.404, "marcus-dev": 3.2},
                                    "2026-11-15": {"keep": 1.0}, "2026-11-14": {"keep": 500.0}}, ("keep", "marcus-dev"))
        assert (len(box.days), box.days[0], box.days[-1]) == (30, "2026-11-15", "2026-12-14")
        keep, dev = box.rows
        assert (keep.name, keep.total, keep.amounts[0], keep.amounts[-2:]) == ("keep", "$17", 1.0, [12.4, 4.0])
        assert (dev.name, dev.total, len(dev.amounts), sum(dev.amounts)) == ("marcus-dev", "$3.20", 30, 3.2)
        assert (box.total, box.yesterday, box.note) == ("$21", "$16", ""), "the $500 of 31 days ago is no part of it"
        assert box.ceiling == 20.0, "the round figure over the $15.60 the keys spent together on the 13th"

    def test_a_key_that_spent_nothing_this_month_keeps_its_place_so_the_others_keep_their_colours(self, plan_usage):
        box = self.box(plan_usage, {"2026-10-20": {"charlotte": 9.0}, "2026-12-14": {"keep": 4.0}}, ("charlotte", "keep"))
        assert [row.name for row in box.rows] == ["charlotte", "keep"] and not any(box.rows[0].amounts)

    def test_a_month_without_spending_still_has_an_axis(self, plan_usage):
        box = self.box(plan_usage, {}, ())
        assert box.rows == [] and box.total == "$0.00" and box.ceiling > 0

    def test_before_the_first_reading_the_box_has_its_name_and_says_why_it_is_empty(self, plan_usage):
        reading = Dashboard.cost(CostReading(), plan_usage(None))
        refused = Dashboard.cost(CostReading(error="refused"), plan_usage(None))
        assert reading.name and reading.note and not reading.days and not reading.total
        assert refused.note == "refused"

    def test_old_figures_stand_beside_the_reason_there_are_no_newer_ones(self, plan_usage):
        box = self.box(plan_usage, {"2026-12-14": {"keep": 4.0}}, ("keep",), error="offline")
        assert box.rows and box.note == "offline"

    def test_on_a_subscription_the_box_has_no_name_and_the_bill_is_not_asked_for(self, plan_usage, monkeypatch):
        monkeypatch.setattr(AnthropicCost, "shared", classmethod(lambda cls: pytest.fail("the bill was asked for")))
        assert Dashboard.cost(usage=plan_usage(CLAUDE_PLAN)) == Dashboard.NO_COST

    def test_with_no_admin_key_the_box_has_no_name(self, plan_usage):
        assert Dashboard.cost(usage=plan_usage(None)) == Dashboard.NO_COST


@pytest.mark.unit
class TestSnapshot:
    def test_the_plan_boxs_fields_are_a_contract_with_the_apps(self, monkeypatch, plan_usage):
        install(monkeypatch)
        claude_limits(plan_usage(CLAUDE_PLAN), 62.0, 31.0, plan="max")
        plan = json.loads(json.dumps(Dashboard.snapshot(prompt_manager([]))))["plan"]
        assert set(plan) == {"name", "rows", "note"} and plan["name"] == "Claude Max"
        assert [set(row) for row in plan["rows"]] == [{"name", "value", "share", "resets", "state"}] * 2

    def test_on_no_subscription_the_plan_box_is_there_and_empty(self, monkeypatch, plan_usage):
        """An app tells "no plan" by the empty name, not by a missing key."""
        install(monkeypatch)
        plan_usage(None)
        assert Dashboard.snapshot(prompt_manager([]))["plan"] == {"name": "", "rows": [], "note": ""}

    def test_the_boxes_as_json_say_what_the_boxes_say(self, monkeypatch):
        install(monkeypatch, feeds={"iMessage": status(items="messages")}, integrations=[("Tesla", "ok"), ("Ring", "disabled")])
        boxes = json.loads(json.dumps(Dashboard.snapshot(prompt_manager([("history", 1024, 0.0)]))))
        assert list(boxes)[0] == "machine", "the machine stands on top"
        assert (boxes["machine"]["name"], [row["name"] for row in boxes["machine"]["rows"]]) == \
            ("Apple M4 Max", ["CPU", "GPU", "GPU memory"])
        assert [row["name"] for row in boxes["feeds"]["rows"]] == ["iMessage"]
        assert [row["name"] for row in boxes["integrations"]["rows"]] == ["Tesla", "Ring"]
        assert [row["name"] for row in boxes["prompt"]["rows"]] == ["History"]
        assert (boxes["integrations"]["ok"], boxes["integrations"]["enabled"]) == (1, 1)
