"""What the organization's Anthropic API keys spent, a day at a time, read once for every screen that charts it.

The console's Dashboard and the app's (`GET /app/dashboard`, its `cost` box) show the same figures:
the billed ones of the Usage and Cost Analytics API (beta), per API key, which can lag the usage
by some hours. Reading them takes the `api_keys.anthropic_admin` key. Whoever asks (`reading`)
gets what was last read, and a reading older than `STALE_SECONDS` is fetched again in the
background — never on the asking thread, since the console asks once a frame."""
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta, timezone
from typing import Dict, Optional, Tuple

import requests

from common.ConfigMigrations import looks_like_placeholder
from common.logging import fine, trace
from .ConfigManager import config

NOT_CONFIGURED = "Configure 'api_keys.anthropic_admin' in config.yaml"
REFUSED = "Invalid admin API key"
FAILED = "The cost could not be read"
MONTH_DAYS = 30


@dataclass(frozen=True)
class Reading:
    days: Tuple[date, ...] = ()         # the days read, oldest first, today (UTC) last; empty before the first reading
    keys: Tuple[str, ...] = ()          # the keys that spent something worth showing, by name
    daily: Dict[str, Dict[str, float]] = field(default_factory=dict)    # ISO day -> key -> dollars; no entry: nothing spent
    error: str = ""                     # why there is no newer reading, in words for a screen

    def spent(self, day: date) -> Dict[str, float]:
        return self.daily.get(day.isoformat(), {})

    def total(self, days: Tuple[date, ...]) -> float:
        return sum(sum(self.spent(day).values()) for day in days)

    @property
    def month(self) -> float:
        """The last 30 days, today's included."""
        return self.total(self.days[-MONTH_DAYS:])

    @property
    def yesterday(self) -> Dict[str, float]:
        """The newest whole day, per key."""
        return self.spent(self.days[-2]) if len(self.days) >= 2 else {}


class AnthropicCost:
    """See the module docstring. Spend made without an API key (the Console's workbench) is "No key"."""

    API_URL = "https://api.anthropic.com/v1/organizations/analytics/cost"
    KEYS_URL = "https://api.anthropic.com/v1/organizations/api_keys"
    BETA = "analytics-usage-cost-2026-08-24"
    NO_KEY = "No key"
    MIN_KEY_COST = 1.0  # Only show keys with > $1 total spend
    MAX_PAGES = 10
    MAX_DAYS = 60
    API_SPAN_DAYS = 31  # the most one request may cover
    API_PAGE_LIMIT = 1000
    STALE_SECONDS = 300

    _shared: Optional["AnthropicCost"] = None
    _shared_lock = threading.Lock()

    @classmethod
    def shared(cls) -> "AnthropicCost":
        with cls._shared_lock:
            if cls._shared is None:
                cls._shared = cls()
            return cls._shared

    def __init__(self):
        self._lock = threading.Lock()
        self._reading = Reading()
        self._asked_at: Optional[float] = None      # on the monotonic clock
        self._fetching = False

    @staticmethod
    def _admin_key() -> str:
        key = config.get('api_keys.anthropic_admin', '')
        return "" if not key or looks_like_placeholder(key) else key

    def configured(self) -> bool:
        return bool(self._admin_key())

    def reading(self) -> Reading:
        """What was last read. Asking starts a fetch in the background when that is stale; without
        an admin key there is nothing to fetch, and the reading says so."""
        if not self.configured():
            return Reading(error=NOT_CONFIGURED)
        with self._lock:
            now = time.monotonic()
            start = not self._fetching and (self._asked_at is None or now - self._asked_at > self.STALE_SECONDS)
            if start:
                self._fetching, self._asked_at = True, now
            reading = self._reading
        if start:
            threading.Thread(target=self.refresh, name="anthropic-cost", daemon=True).start()
        return reading

    def refresh(self) -> None:
        """Ask Anthropic now, on this thread. A fetch that fails keeps the figures of the last one."""
        try:
            reading = self._fetch(self._admin_key())
        except Exception as e:
            trace(f"Anthropic cost: the fetch failed, the last reading stands: {type(e).__name__}: {e}")
            reading = None
        with self._lock:
            self._reading = reading or replace(self._reading, error=FAILED)
            self._fetching = False

    def _fetch(self, api_key: str) -> Reading:
        today = datetime.now(timezone.utc).date()
        days = tuple(today - timedelta(days=ago) for ago in range(self.MAX_DAYS - 1, -1, -1))
        headers = {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "anthropic-beta": self.BETA,
        }

        # One row per day and key that spent anything, fetched a span at a time up to the end of today
        rows = []
        span_start, end = days[0], today + timedelta(days=1)
        while span_start < end:
            span_end = min(span_start + timedelta(days=self.API_SPAN_DAYS), end)
            span_rows = self._fetch_rows(headers, span_start, span_end)
            if span_rows is None:
                return replace(self._reading, error=REFUSED)
            rows.extend(span_rows)
            span_start = span_end

        key_ids = {row.get("group", {}).get("api_key_id") for row in rows}
        names = self._key_names(headers) if key_ids - {None} else {}

        daily, key_totals = defaultdict(lambda: defaultdict(float)), defaultdict(float)
        for row in rows:
            key_id = row.get("group", {}).get("api_key_id")
            key = names.get(key_id, key_id) if key_id else self.NO_KEY
            dollars = float(row.get("cost", {}).get("amount", "0")) / 100.0     # cents, as a decimal string
            daily[row.get("starting_at", "")[:10]][key] += dollars              # "2026-04-15"
            key_totals[key] += dollars

        keys = tuple(sorted(key for key, total in key_totals.items() if total > self.MIN_KEY_COST))
        if len(keys) < len(key_totals):
            trace(f"Anthropic cost: left out keys at <= ${self.MIN_KEY_COST:.0f}: {sorted(set(key_totals) - set(keys))}")
        shown = {day: {key: cost for key, cost in costs.items() if key in keys} for day, costs in daily.items()}
        reading = Reading(days, keys, {day: costs for day, costs in shown.items() if costs})
        fine(f"Anthropic cost: {len(rows)} rows, {len(keys)} keys > ${self.MIN_KEY_COST:.0f} {list(keys)}, "
             f"30d ${reading.month:.0f} / yesterday ${sum(reading.yesterday.values()):.0f} / today ${reading.total(days[-1:]):.0f}")
        return reading

    def _fetch_rows(self, headers: dict, start: date, end: date) -> Optional[list]:
        """The cost rows of the days from `start` up to `end`, every page of them; None when
        the admin key is refused."""
        params = {
            "starting_at": start.strftime("%Y-%m-%dT00:00:00Z"),
            "ending_at": end.strftime("%Y-%m-%dT00:00:00Z"),
            "time_bucket_width": "1d",
            "group_by[]": "api_key_id",
            "limit": self.API_PAGE_LIMIT,
        }
        rows = []
        for _ in range(self.MAX_PAGES):
            resp = requests.get(self.API_URL, headers=headers, params=params, timeout=30)

            if resp.status_code in (401, 403):
                trace(f"Anthropic cost: auth failed ({resp.status_code})")
                return None

            if resp.status_code >= 400:
                trace(f"Anthropic cost: API error {resp.status_code}: {resp.text[:200]}")
            resp.raise_for_status()
            body = resp.json()
            rows.extend(body.get("data", []))

            if not body.get("has_more"):
                break
            params["page"] = body.get("next_page")
        return rows

    def _key_names(self, headers: dict) -> dict:
        """API key id -> name, inactive and archived ones included so their past spend keeps
        its name; {} when the list cannot be read, and the chart shows the ids instead."""
        try:
            resp = requests.get(self.KEYS_URL, headers=headers, timeout=30, params={"limit": 1000})
            resp.raise_for_status()
            names = {k["id"]: k["name"] for k in resp.json().get("data", [])}
            trace(f"Anthropic cost: {len(names)} keys named")
            return names
        except Exception as e:
            trace(f"Anthropic cost: key names unavailable, showing ids: {e}")
            return {}
