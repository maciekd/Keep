import re
import threading
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from assistant import Dashboard
from common import AnthropicCost as module
from common.AnthropicCost import AnthropicCost, Reading
from interfaces.console.framework.TUIScreen import TUIScreen
from interfaces.console.tabs.DashboardTab import DashboardTab


def _day(days_ago=0):
    return (datetime.now(timezone.utc).date() - timedelta(days=days_ago)).strftime("%Y-%m-%d")


def _row(date_str, key_id, cents):
    """One row of the cost analytics: a day, a key (None: spend made without one), cents."""
    return {"starting_at": f"{date_str}T00:00:00Z", "group": {"api_key_id": key_id},
            "cost": {"amount": str(cents)}}


class _Api:
    """A requests.get standing in for the two endpoints: the key list by URL, and the cost
    rows whose day lies in the span a request asks for, `page_size` rows to a page."""

    def __init__(self, rows, keys=None, keys_status=200, page_size=None):
        self.rows, self.keys, self.keys_status, self.page_size = rows, keys or [], keys_status, page_size
        self.calls = []

    def __call__(self, url, headers=None, params=None, **kwargs):
        self.calls.append((url, dict(headers or {}), dict(params or {})))
        if url == AnthropicCost.KEYS_URL:
            resp = MagicMock(status_code=self.keys_status, json=lambda: {"data": self.keys, "has_more": False})
            if self.keys_status >= 400:
                resp.raise_for_status.side_effect = Exception(f"HTTP {self.keys_status}")
            return resp
        in_span = [r for r in self.rows if params["starting_at"] <= r["starting_at"] < params["ending_at"]]
        size = self.page_size or len(in_span) or 1
        start = int(params.get("page", 0))
        body = {"data": in_span[start:start + size], "has_more": start + size < len(in_span)}
        if body["has_more"]:
            body["next_page"] = str(start + size)
        return MagicMock(status_code=200, json=lambda: body)

    def cost_calls(self):
        return [(headers, params) for url, headers, params in self.calls if url == AnthropicCost.API_URL]


def _refresh(cost, get, key="test-key"):
    """One fetch of `cost` through `get`, on this thread; what it then reads."""
    with patch('common.AnthropicCost.config') as config, \
            patch('common.AnthropicCost.requests.get', side_effect=get):
        config.get.return_value = key
        cost.refresh()
    return cost._reading


def _fetch(api):
    return _refresh(AnthropicCost(), api)


@pytest.mark.unit
class TestAggregation:

    def test_aggregates_daily_costs_cents_to_dollars(self):
        read = _fetch(_Api([_row(_day(0), None, "5000"), _row(_day(1), None, "3000.500000")]))

        assert read.daily[_day(0)] == {"No key": 50.0}
        assert read.daily[_day(1)] == {"No key": pytest.approx(30.005)}
        assert read.error == ""

    def test_filters_keys_below_min_cost(self):
        read = _fetch(_Api([_row(_day(0), "apikey_big", "5000"), _row(_day(0), "apikey_cheap", "50")]))

        assert read.keys == ("apikey_big",)
        assert "apikey_cheap" not in read.daily[_day(0)]

    def test_a_key_under_the_threshold_on_each_day_is_kept_when_its_total_is_over(self):
        read = _fetch(_Api([_row(_day(0), "apikey_slow", "60"), _row(_day(1), "apikey_slow", "60")]))

        assert read.keys == ("apikey_slow",)

    def test_follows_the_pages_of_a_span(self):
        api = _Api([_row(_day(0), "apikey_a", "5000"), _row(_day(1), "apikey_a", "3000"),
                    _row(_day(2), "apikey_a", "2000")], page_size=1)
        read = _fetch(api)

        assert {d: c["apikey_a"] for d, c in read.daily.items()} == {_day(0): 50.0, _day(1): 30.0, _day(2): 20.0}

    def test_the_chart_days_are_asked_for_once_each_in_spans_the_api_accepts(self):
        # The analytics API refuses a request spanning more than 31 days.
        api = _Api([])
        read = _fetch(api)

        spans = [(datetime.fromisoformat(p["starting_at"].replace("Z", "+00:00")),
                  datetime.fromisoformat(p["ending_at"].replace("Z", "+00:00"))) for _, p in api.cost_calls()]
        assert all(timedelta(0) < end - start <= timedelta(days=31) for start, end in spans)
        assert all(prev_end == start for (_, prev_end), (start, _) in zip(spans, spans[1:])), "no gap, no overlap"
        assert spans[0][0].strftime("%Y-%m-%d") == read.days[0].isoformat()
        assert spans[-1][1].strftime("%Y-%m-%d") == (datetime.now(timezone.utc).date() + timedelta(days=1)).isoformat(), \
            "today's bucket is inside the last span"

    def test_a_day_in_both_halves_of_the_range_is_counted_once(self):
        rows = [_row(_day(n), "apikey_a", "1000") for n in range(60)]
        read = _fetch(_Api(rows))

        assert len(read.daily) == 60
        assert all(costs == {"apikey_a": 10.0} for costs in read.daily.values())

    def test_the_request_is_the_per_key_daily_report_of_the_beta_analytics_api(self):
        # A contract with Anthropic's API: without the beta header the endpoint answers 404,
        # and without the bucket width a row is the whole range.
        api = _Api([])
        _fetch(api)

        headers, params = api.cost_calls()[0]
        assert headers["anthropic-beta"] == "analytics-usage-cost-2026-08-24"
        assert params["group_by[]"] == "api_key_id"
        assert params["time_bucket_width"] == "1d"

    def test_30_day_total_excludes_older_data(self):
        read = _fetch(_Api([_row(_day(45), None, "10000"), _row(_day(0), None, "5000")]))

        assert read.month == 50.0

    def test_today_and_yesterday_totals(self):
        read = _fetch(_Api([_row(_day(0), None, "2000"), _row(_day(1), None, "700"), _row(_day(1), "apikey_a", "800"),
                           _row(_day(10), None, "5000")]))

        assert read.total(read.days[-1:]) == 20.0
        assert read.yesterday == {"No key": 7.0, "apikey_a": 8.0}
        assert read.month == 85.0

    def test_a_refused_key_is_said_and_nothing_is_read(self):
        read = _refresh(AnthropicCost(), lambda *args, **kwargs: MagicMock(status_code=401), key="bad-key")

        assert "admin API key" in read.error
        assert (read.daily, read.days) == ({}, ())

    def test_empty_response_no_crash(self):
        read = _fetch(_Api([]))

        assert read.keys == ()
        assert read.month == 0.0
        assert read.yesterday == {}
        assert read.error == ""


@pytest.mark.unit
class TestKeySeries:

    def test_keys_are_shown_by_name(self):
        read = _fetch(_Api([_row(_day(0), None, "4000"), _row(_day(0), "apikey_dev", "2000"),
                           _row(_day(0), "apikey_gone", "300")],
                          keys=[{"id": "apikey_dev", "name": "marcus-dev"}]))

        assert read.daily[_day(0)] == {"No key": 40.0, "marcus-dev": 20.0, "apikey_gone": 3.0}
        assert read.keys == ("No key", "apikey_gone", "marcus-dev")

    def test_unreadable_key_list_falls_back_to_ids(self):
        read = _fetch(_Api([_row(_day(0), "apikey_dev", "2000")], keys_status=500))

        assert read.daily[_day(0)] == {"apikey_dev": 20.0}
        assert read.error == ""

    def test_spend_without_any_key_skips_the_name_lookup(self):
        api = _Api([_row(_day(0), None, "2000")])
        _fetch(api)

        assert AnthropicCost.KEYS_URL not in [url for url, _, _ in api.calls]

    def test_two_key_ids_with_one_name_are_one_series_before_the_threshold(self):
        # Keys of two workspaces can carry one name: their spend is one series, and it is
        # the series' total — not each id's — that the $1 threshold weighs.
        read = _fetch(_Api([_row(_day(0), "apikey_a", "60"), _row(_day(0), "apikey_b", "60")],
                          keys=[{"id": "apikey_a", "name": "dev"}, {"id": "apikey_b", "name": "dev"}]))

        assert read.daily[_day(0)] == {"dev": pytest.approx(1.2)}
        assert read.keys == ("dev",)


@pytest.mark.unit
class TestAFetchThatFailsPartWay:
    """The 60 days come in two requests: a failure of the second must not leave the chart
    with the first one's half."""

    @staticmethod
    def second_span_answers(status):
        api = _Api([_row(_day(50), "apikey_a", "5000"), _row(_day(0), "apikey_a", "3000")])

        def get(url, headers=None, params=None, **kwargs):
            if url == AnthropicCost.API_URL and len(api.cost_calls()) == 1:
                api.calls.append((url, dict(headers), dict(params)))
                resp = MagicMock(status_code=status, text="refused")
                resp.raise_for_status.side_effect = RuntimeError(f"HTTP {status}")
                return resp
            return api(url, headers=headers, params=params, **kwargs)

        return get

    def test_a_key_refused_at_the_second_span_gives_no_half_chart(self):
        read = _refresh(AnthropicCost(), self.second_span_answers(403))

        assert (read.daily, read.days) == ({}, ())
        assert read.error, "the screens are told why there is no chart"

    @pytest.mark.parametrize("status", [403, 500])
    def test_a_failure_at_the_second_span_keeps_the_figures_of_the_last_fetch_and_says_so(self, status):
        cost = AnthropicCost()
        before = _refresh(cost, _Api([_row(_day(3), None, "1200")]))
        after = _refresh(cost, self.second_span_answers(status))

        assert (after.daily, after.days) == (before.daily, before.days) and after.daily
        assert after.error and not before.error

    def test_a_fetch_that_works_again_takes_the_error_back(self):
        cost = AnthropicCost()
        assert _refresh(cost, self.second_span_answers(500)).error
        assert _refresh(cost, _Api([])).error == ""

    def test_an_api_that_always_has_one_more_page_is_left_after_a_bounded_number_of_requests(self):
        calls = []

        def get(url, headers=None, params=None, **kwargs):
            calls.append(url)
            return MagicMock(status_code=200, json=lambda: {"data": [], "has_more": True, "next_page": "again"})

        read = _refresh(AnthropicCost(), get)

        assert len(calls) <= 2 * AnthropicCost.MAX_PAGES
        assert read.error == "", "what was read is shown"


@pytest.mark.unit
class TestAsking:
    """`reading` is asked once a frame by the console and every two seconds by an app: it hands
    back what is there and fetches on a thread of its own, once per stale reading."""

    @pytest.fixture
    def asked(self, monkeypatch):
        """(the cost with an admin key set, the threads it started — run by the test —, its clock)"""
        started, clock = [], SimpleNamespace(now=1000.0)
        monkeypatch.setattr(module, "threading", SimpleNamespace(
            Thread=lambda target, **_: SimpleNamespace(start=lambda: started.append(target)), Lock=threading.Lock))
        monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: clock.now))
        monkeypatch.setattr(module, "config", SimpleNamespace(get=lambda *_: "test-key"))
        cost = AnthropicCost()
        monkeypatch.setattr(cost, "_fetch", lambda key: Reading((date(2026, 12, 14),)))
        return cost, started, clock

    def test_the_first_asking_starts_one_fetch_and_the_ones_during_it_start_none(self, asked):
        cost, started, clock = asked
        assert cost.reading().days == ()
        clock.now += 10 * cost.STALE_SECONDS
        cost.reading()
        assert len(started) == 1, "a slow fetch is not joined by a second one"
        started[0]()
        assert cost.reading().days

    @pytest.mark.parametrize("fails", [False, True])
    def test_a_reading_is_fetched_again_once_it_is_stale_whether_the_last_fetch_worked_or_not(self, asked, monkeypatch, fails):
        cost, started, clock = asked
        if fails:
            monkeypatch.setattr(cost, "_fetch", MagicMock(side_effect=RuntimeError("offline")))
        cost.reading()
        started[0]()
        cost.reading()
        assert len(started) == 1
        clock.now += cost.STALE_SECONDS + 1
        cost.reading()
        assert len(started) == 2

    @pytest.mark.parametrize("key", ["", None, "YOUR_ANTHROPIC_ADMIN_API_KEY_HERE"])
    def test_without_an_admin_key_nothing_is_fetched_and_the_reading_names_the_key(self, asked, monkeypatch, key):
        cost, started, _ = asked
        monkeypatch.setattr(module, "config", SimpleNamespace(get=lambda *_: key))
        assert "anthropic_admin" in cost.reading().error
        assert not cost.configured() and not started


@pytest.mark.unit
class TestTheReadingFeedsTheRealCostCard:
    """The console's card drawn from what a fetch read."""

    WIDTH = 90

    @staticmethod
    def card():
        tab = DashboardTab.__new__(DashboardTab)   # no monitors started
        tab._cards = []
        tab._chart_pictures = {}
        tab._plan = Dashboard.PlanBox("", [], "")   # on an API key, where this card is drawn
        tab._cost = _fetch(_Api([_row(_day(1), "apikey_dev", "1240"), _row(_day(1), "apikey_prod", "320"),
                               _row(_day(0), "apikey_dev", "5000"), _row(_day(1), "apikey_idle", "20"),
                               _row(_day(9), "apikey_idle", "900"), _row(_day(40), "apikey_prod", "7000")],
                              keys=[{"id": "apikey_dev", "name": "marcus-dev"},
                                    {"id": "apikey_prod", "name": "marcus-prod"},
                                    {"id": "apikey_idle", "name": "charlotte"}]))
        return tab

    def test_the_header_reads_the_month_and_yesterday_per_key_off_a_fetch(self):
        tab = self.card()
        screen = TUIScreen(self.WIDTH, 3)
        tab._draw_cost_summary(screen, 1, 1, self.WIDTH)
        row = screen.next_frame[0]
        text = "".join(cell.char for cell in row)

        figures = list(re.finditer(r"\$\d+", text))
        # month: 12.40 + 3.20 + 50 + 0.20 + 9 — the 40-day-old $70 is outside it;
        # yesterday: charlotte's $0.20 is dropped, dev and prod keep the colours of series 1 and 2
        assert [m.group() for m in figures] == ["$75", "$12", "$3"]
        assert [row[m.start()].style.fg for m in figures[1:]] == [tab._key_color(1), tab._key_color(2)]

    def test_the_chart_names_every_key_of_a_fetch_in_its_legend(self):
        tab = self.card()
        screen = TUIScreen(self.WIDTH, 16)
        tab._draw_cost_chart(screen, 1, 1, self.WIDTH, 14)
        drawn = "\n".join("".join(cell.char for cell in row) for row in screen.next_frame)

        assert all(name in drawn for name in ("charlotte", "marcus-dev", "marcus-prod"))
        assert "apikey_" not in drawn
