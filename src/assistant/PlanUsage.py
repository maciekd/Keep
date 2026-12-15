"""A subscription's limits as the route in use reports them, kept once for whoever asks.

On a plan route (`cloud_backend: claude_plan` or `chatgpt_plan`, docs/plans/SUBSCRIPTIONS_PLAN.md)
every request draws on the windows the owner's own Claude or ChatGPT use draws on too. Both
vendors say how full they are: Claude Code with a `rate_limit_event` on every call and a
`get_usage` probe that costs no model call, ChatGPT with `x-codex-*` headers on every answer
and a usage address. The backends hand each of those over as it arrives (`note_*`), and a
reading older than `STALE_SECONDS` is fetched again in the background when somebody asks
(`reading`) — never on the asking thread, since the Dashboard asks once a frame.

Two callers read it: the Dashboard's plan box, and background work, which gives way while a
window is at `GIVE_WAY_PERCENT` or more (`background_hold`) so that a chat still has room."""
import threading
import time
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Callable, Mapping, Optional

from common.logging import error, info, trace

CLAUDE_PLAN = "claude_plan"
CHATGPT_PLAN = "chatgpt_plan"
FIVE_HOUR, WEEK = "five_hour", "week"
LABELS = {FIVE_HOUR: "5 h", WEEK: "Week"}
NAMES = {FIVE_HOUR: "5-hour", WEEK: "weekly"}
MILLISECONDS_FROM = 1e11    # a reset larger than this is in milliseconds: in seconds it is the year 5138


@dataclass(frozen=True)
class Window:
    key: str                      # FIVE_HOUR or WEEK
    percent: float                # used, 0..100
    resets_at: Optional[float]    # epoch seconds, None when the vendor names no reset
    refused: bool = False         # the vendor is turning requests away for this window

    @property
    def label(self) -> str:
        return LABELS[self.key]

    @property
    def full(self) -> bool:
        return self.refused or self.percent >= 100


@dataclass(frozen=True)
class Reading:
    route: str                    # CLAUDE_PLAN or CHATGPT_PLAN
    plan: str                     # "Claude Max", "ChatGPT Team"; the vendor alone when the plan is unknown
    windows: tuple                # the plan's windows, the shortest first; a plan without a 5-hour one has the week alone
    paid: bool = False            # the last request drew on paid extra usage
    read_at: float = 0.0

    def window(self, key: str) -> Optional[Window]:
        return next((w for w in self.windows if w.key == key), None)


def reset_words(resets_at: Optional[float], now: Optional[float] = None) -> str:
    """When a window resets, in the server's local time: "14:20" today, "Mon 09:00" another day."""
    if not resets_at:
        return ""
    try:
        moment, today = datetime.fromtimestamp(resets_at), datetime.fromtimestamp(time.time() if now is None else now)
    except (OverflowError, OSError, ValueError):
        return ""
    return moment.strftime("%H:%M" if moment.date() == today.date() else "%a %H:%M")


def _number(value) -> Optional[float]:
    try:
        return None if value is None or isinstance(value, bool) else float(value)
    except (TypeError, ValueError):
        return None


def _epoch(value) -> Optional[float]:
    """A reset as epoch seconds, from the number or the ISO text a vendor writes it as."""
    number = _number(value)
    if number is not None:
        return number / 1000 if number > MILLISECONDS_FROM else number
    try:
        return datetime.fromisoformat(str(value)).timestamp()
    except ValueError:
        return None


class PlanUsage:
    """See the module docstring."""

    GIVE_WAY_PERCENT = 80
    STALE_SECONDS = 300
    VENDORS = {CLAUDE_PLAN: "Claude", CHATGPT_PLAN: "ChatGPT"}

    _shared: Optional["PlanUsage"] = None
    _shared_lock = threading.Lock()

    @classmethod
    def shared(cls) -> "PlanUsage":
        with cls._shared_lock:
            if cls._shared is None:
                cls._shared = cls()
            return cls._shared

    def __init__(self, route: Optional[Callable[[], Optional[str]]] = None,
                 fetchers: Optional[Mapping[str, Callable[[], Optional[dict]]]] = None):
        self._route = route or _configured_route
        self._fetchers = fetchers          # None: the real probes, looked up when first needed
        self._lock = threading.Lock()
        self._reading: Optional[Reading] = None
        self._asked_at = 0.0
        self._fetching = False
        self._held: Optional[str] = None   # the reason last logged, so a hold is said once

    # --- what the backends hand over ---

    def note_claude_usage(self, answer: dict) -> None:
        """The answer of Claude Code's `get_usage` control request."""
        limits = answer.get("rate_limits") if isinstance(answer, dict) else None
        if not isinstance(limits, dict):
            trace("Plan usage: Claude Code's usage answer names no limits, nothing to keep")
            return
        windows = []
        for key, field in ((FIVE_HOUR, "five_hour"), (WEEK, "seven_day")):
            window = limits.get(field)
            if not isinstance(window, dict):
                continue
            percent = _number(window.get("utilization_precise"))
            percent = _number(window.get("utilization")) if percent is None else percent
            if percent is not None:
                windows.append(Window(key, percent, _epoch(window.get("resets_at"))))
        self._keep(CLAUDE_PLAN, windows, plan=answer.get("subscription_type"), whole=True)

    def note_claude_event(self, info_: dict) -> None:
        """The `rate_limit_info` of a `rate_limit_event`, which every Claude Code call carries:
        the windows as fractions, which of them a refusal is for, whether paid usage was drawn."""
        if not isinstance(info_, dict):
            return
        refused = info_.get("status") == "rejected"
        limited = {"five_hour": FIVE_HOUR, "seven_day": WEEK}.get(info_.get("rateLimitType"))
        windows = []
        unified = info_.get("unifiedWindows")
        for field, window in (unified.items() if isinstance(unified, dict) else ()):
            key = {"five_hour": FIVE_HOUR, "seven_day": WEEK}.get(field)
            share = _number(window.get("utilization")) if isinstance(window, dict) else None
            if key is None or share is None:
                continue
            windows.append(Window(key, share * 100, _epoch(window.get("resetsAt")),
                                  refused and key == limited or window.get("status") == "rejected"))
        if refused and limited and not any(w.key == limited for w in windows):
            windows.append(Window(limited, 100.0, _epoch(info_.get("resetsAt")), True))
        self._keep(CLAUDE_PLAN, windows, paid=bool(info_.get("isUsingOverage")))

    def note_codex_usage(self, payload: dict) -> None:
        """The answer of ChatGPT's usage address (`backend-api/wham/usage`)."""
        limit = payload.get("rate_limit") if isinstance(payload, dict) else None
        if not isinstance(limit, dict):
            trace("Plan usage: ChatGPT's usage answer names no limits, nothing to keep")
            return
        windows = []
        for field in ("primary_window", "secondary_window"):
            window = limit.get(field)
            percent = _number(window.get("used_percent")) if isinstance(window, dict) else None
            if percent is None:
                continue
            key = self._codex_key(_number(window.get("limit_window_seconds")), field == "primary_window")
            windows.append(Window(key, percent, _epoch(window.get("reset_at")),
                                  limit.get("allowed") is False and percent >= 100))
        self._keep(CHATGPT_PLAN, windows, plan=payload.get("plan_type"), whole=True)

    def note_codex_headers(self, headers: Mapping[str, str]) -> None:
        """The `x-codex-*` headers of an answer from the Codex address."""
        get = lambda name: headers.get(f"x-codex-{name}")   # noqa: E731
        windows = []
        for slot in ("primary", "secondary"):
            percent = _number(get(f"{slot}-used-percent"))
            if percent is None:
                continue
            minutes = _number(get(f"{slot}-window-minutes"))
            key = self._codex_key(None if minutes is None else minutes * 60, slot == "primary")
            windows.append(Window(key, percent, _epoch(get(f"{slot}-reset-at"))))
        self._keep(CHATGPT_PLAN, windows, plan=get("plan-type"), whole=True)

    @staticmethod
    def _codex_key(seconds: Optional[float], primary: bool) -> str:
        """Which window a slot is: by its length where the answer says it, else by its place."""
        if seconds is None:
            return FIVE_HOUR if primary else WEEK
        return FIVE_HOUR if seconds <= 86400 else WEEK

    def _keep(self, route: str, windows: list, plan: Optional[str] = None, paid: Optional[bool] = None,
              whole: bool = False) -> None:
        """`whole`: the windows are all the plan has; otherwise they replace their own and the
        others stay as last read (an event names the window a call was counted against)."""
        with self._lock:
            old = self._reading if self._reading and self._reading.route == route else None
            if not windows and old is None and not plan:
                return
            # An answer that names no window at all (an error page's headers) says nothing about them.
            if old is not None and not (whole and windows):
                named = {w.key for w in windows}
                windows = list(windows) + [w for w in old.windows if w.key not in named]
            windows = sorted(windows, key=lambda w: (FIVE_HOUR, WEEK).index(w.key))
            vendor = self.VENDORS[route]
            name = f"{vendor} {str(plan).strip().capitalize()}" if plan and str(plan).strip() else (old.plan if old else vendor)
            was_paid = old.paid if old else False
            self._reading = Reading(route, name, tuple(windows), was_paid if paid is None else paid, time.time())
            reading = self._reading
        if reading.paid and not was_paid:
            info(f"Plan usage: {reading.plan} is drawing on paid extra usage")
        trace("Plan usage: " + reading.plan + " — " + (", ".join(
            f"{w.label} {w.percent:.0f}%" + (" (refusing)" if w.refused else "") for w in reading.windows) or "no window read"))

    # --- what the callers ask ---

    def route(self) -> Optional[str]:
        """The plan route the tiers run on, None on an API key or a local model."""
        return self._route()

    def reading(self) -> Optional[Reading]:
        """The limits of the plan route in use, None on any other setup and before the first
        reading. Asking starts a fetch in the background when the reading is stale."""
        route = self._route()
        if route is None:
            return None
        with self._lock:
            reading = self._reading if self._reading and self._reading.route == route else None
            now = time.time()
            stale = now - max(self._asked_at, reading.read_at if reading else 0.0) > self.STALE_SECONDS
            start = stale and not self._fetching
            if start:
                self._fetching, self._asked_at = True, now
        if start:
            threading.Thread(target=self.refresh, args=(route,), name="plan-usage", daemon=True).start()
        return reading

    def refresh(self, route: Optional[str] = None) -> None:
        """Ask the vendor now, on this thread."""
        route = route or self._route()
        try:
            fetch = self._fetcher(route) if route else None
            if fetch is None:
                trace("Plan usage: no plan route in use, nothing to fetch")
                return
            answer = fetch()
            if answer is None:
                trace(f"Plan usage: {route} gave no usage answer — the last reading stands")
            elif route == CLAUDE_PLAN:
                self.note_claude_usage(answer)
            else:
                self.note_codex_usage(answer)
        except Exception as e:
            error(f"Plan usage: reading {route} failed ({type(e).__name__}: {e}) — the last reading stands")
        finally:
            with self._lock:
                self._fetching, self._asked_at = False, time.time()

    def _fetcher(self, route: str) -> Optional[Callable[[], Optional[dict]]]:
        if self._fetchers is not None:
            return self._fetchers.get(route)
        if route == CLAUDE_PLAN:
            from common import ClaudeCli
            return ClaudeCli.usage
        from common import ChatGPTLogin
        return ChatGPTLogin.usage

    def background_hold(self, now: Optional[float] = None) -> Optional[str]:
        """Why background work waits — a window at `GIVE_WAY_PERCENT` or more, in one sentence
        for a log line and the plan box — or None when it may run. A window whose reset has
        passed holds nothing: the next reading says what it stands at."""
        reading = self.reading()
        now = time.time() if now is None else now
        reason = None
        for window in (reading.windows if reading else ()):
            if window.resets_at is not None and window.resets_at <= now:
                continue
            if window.full or window.percent >= self.GIVE_WAY_PERCENT:
                when = reset_words(window.resets_at, now)
                reason = (f"{reading.plan}'s {NAMES[window.key]} limit is at {window.percent:.0f}% — "
                          f"background work waits" + (f" until {when}" if when else ""))
                break
        with self._lock:
            changed, self._held = reason != self._held, reason
        if changed:
            info(f"Plan usage: {reason}" if reason else "Plan usage: under the give-way mark again — background work goes on")
        return reason

    def refusal(self, now: Optional[float] = None) -> Optional[str]:
        """The sentence for a request the vendor refused for a limit: which one, when it resets."""
        reading = self.reading()
        now = time.time() if now is None else now
        window = next((w for w in (reading.windows if reading else ())
                       if w.full and not (w.resets_at is not None and w.resets_at <= now)), None)
        if window is None:
            return None
        when = reset_words(window.resets_at, now)
        return f"{reading.plan}'s {NAMES[window.key]} limit is reached" + (f" — it resets {when}" if when else "")

    def mark_refused(self, route: str, key: Optional[str] = None) -> None:
        """A backend's: the vendor turned a request away for a limit without saying which
        window — the fullest one is marked, or `key` where the backend knows."""
        with self._lock:
            reading = self._reading if self._reading and self._reading.route == route else None
            if reading is None or not reading.windows:
                return
            target = key or max(reading.windows, key=lambda w: w.percent).key
            self._reading = replace(reading, windows=tuple(
                replace(w, refused=True) if w.key == target else w for w in reading.windows))


def _configured_route() -> Optional[str]:
    from assistant.llm import plan_backend   # the llm package is not this module's to load at import
    return plan_backend()
