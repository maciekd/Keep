"""What a dashboard shows of the system, worked out once for every screen that shows it.

The console's Dashboard tab and the app's (`GET /app/dashboard`) hold the same boxes: the
machine, the feeds, the integrations, the prompt and what the model costs — on a subscription the
plan's limits, on an API key the bill. Each is built here from the system's own state as plain values — the rows, their order, their words and their counts. A colour, a symbol
and a width are each screen's own, chosen from a row's `state`. `snapshot` is the boxes as JSON,
and its fields are a contract with the apps."""
import time
from dataclasses import asdict, dataclass
from typing import List, Optional, Tuple

from common import Axis, Machine, Platform
from common.AnthropicCost import MONTH_DAYS, AnthropicCost, Reading as CostReading

from assistant.PlanUsage import PlanUsage, reset_words
from assistant.integration.FeedRunner import Feeds, FeedState
from assistant.integration.Integration import Integration, IntegrationState
from assistant.integration.IntegrationMonitor import IntegrationMonitor, MacOnlyIntegration

FEED_SHORT_NAMES = {"iCloud Photos": "Photos"}
FEED_ENDED = (FeedState.STOPPED.value, FeedState.FAILED.value)

# How an integration's state reads, and the states of an enabled one that is not working.
STATE_WORDS = {
    IntegrationState.OK: "enabled",
    IntegrationState.UNKNOWN: "starting",
    IntegrationState.WARNING: "check failed",
    IntegrationState.ERROR: "error",
    IntegrationState.NOT_CONFIGURED: "not configured",
    IntegrationState.NEEDS_2FA: "needs 2FA",
    IntegrationState.RATE_LIMITED: "rate limited",
    IntegrationState.DISABLED: "disabled",
}
ATTENTION_STATES = frozenset({IntegrationState.WARNING, IntegrationState.ERROR, IntegrationState.NOT_CONFIGURED,
                              IntegrationState.NEEDS_2FA, IntegrationState.RATE_LIMITED})
NEEDS_MAC = "needs macOS"   # disabled on a server that is not a Mac, and not to be turned on
# What the owner asks the assistant about an integration in one of these states: a screen starts
# a chat with it from the row. A state without one is not the owner's to do something about.
ASKS = {
    IntegrationState.DISABLED: "I'm interested in the {name} integration. How does it work and how would I enable it?",
    IntegrationState.NOT_CONFIGURED: "The {name} integration is not configured. Help me finish setting it up.",
    IntegrationState.NEEDS_2FA: "The {name} integration needs me to sign in. Help me do that.",
}

PROMPT_BUDGET_BYTES = 100 * 1024
PROMPT_RECENT_SECONDS = 30   # a section that changed within these is `recent`: a refresh shows


def format_count(n: int) -> str:
    """Thousands split by a space: "23 436"."""
    return f"{n:,}".replace(",", " ")


def format_eta(seconds: float) -> str:
    """One rounded unit: "45s", "13m", "13h", "3d"."""
    if seconds < 60:
        return f"{seconds:.0f}s"
    if seconds < 3600:
        return f"{seconds / 60:.0f}m"
    if seconds < 2 * 86400:
        return f"{seconds / 3600:.0f}h"
    return f"{seconds / 86400:.0f}d"


def format_kb(size_bytes: int) -> str:
    return f"{size_bytes / 1024.0:.1f} KB"


def format_bytes(size_bytes: int) -> str:
    """In the largest unit that leaves a whole number in front: "8.4 GB", "512.0 MB", "0 B"."""
    for unit, size in (("GB", 1024 ** 3), ("MB", 1024 ** 2), ("KB", 1024)):
        if size_bytes >= size:
            return f"{size_bytes / size:.1f} {unit}"
    return f"{max(size_bytes, 0)} B"


# --- Machine ---

# Apple Silicon junction temperatures: throttling starts at 100-105°C, so sustained readings near
# 95°C mean there is no thermal headroom left.
TEMP_WARM_C = 75.0
TEMP_HOT_C = 95.0
TEMP_SCALE_MAX_C = 110.0        # the full bar, and the top of the console's chart
USAGE_OK, USAGE_WARM, USAGE_HOT = "ok", "warm", "hot"


def temperature_state(celsius: float) -> str:
    if celsius >= TEMP_HOT_C:
        return USAGE_HOT
    return USAGE_WARM if celsius >= TEMP_WARM_C else USAGE_OK


@dataclass(frozen=True)
class UsageRow:
    name: str                   # "CPU", "GPU", "GPU memory", "CPU temp"
    value: str                  # "12%", "8.4 GB", "54°C"
    share: float                # of its bar, 0..1
    state: str = USAGE_OK       # "ok"; a temperature is "warm" and "hot" as well


@dataclass(frozen=True)
class MachineBox:
    name: str                   # the chip, "Apple M4 Max"; the system's name where none is known
    detail: str                 # "32-core GPU · 14-core CPU · 36GB Unified Memory"
    rows: List[UsageRow]        # how busy it is now: the CPU, where there is a GPU to read it and its
                                # memory, and where there is a temperature to read the CPU's


def machine_words(facts: Machine.Facts) -> Tuple[str, str]:
    """A machine's name and what it has: ("Apple M4 Max", "32-core GPU · 14-core CPU · 36GB
    Unified Memory") where the chip is known, ("Linux", "8-core CPU · 16GB Memory") where not."""
    parts = [f"{facts.gpu_cores}-core GPU"] if facts.model else []
    parts.append(f"{facts.cpu_cores}-core CPU")
    if facts.memory_gb:
        parts.append(f"{facts.memory_gb}GB {'Unified Memory' if facts.model else 'Memory'}")
    return facts.model or Platform.label(), " \u00b7 ".join(parts)


def machine() -> MachineBox:
    """The machine and its load at this moment (`Machine.read` — it blocks for the reading)."""
    reading = Machine.read()
    rows = [UsageRow("CPU", f"{reading.cpu:.0f}%", reading.cpu / 100.0)]
    if reading.gpu is not None:
        rows.append(UsageRow("GPU", f"{reading.gpu}%", min(1.0, reading.gpu / 100.0)))
        rows.append(UsageRow("GPU memory", format_bytes(reading.gpu_memory), reading.gpu_memory_share))
    celsius = reading.cpu_temperature
    if celsius is not None:
        rows.append(UsageRow("CPU temp", f"{celsius:.0f}°C", min(1.0, max(0.0, celsius / TEMP_SCALE_MAX_C)),
                             temperature_state(celsius)))
    return MachineBox(*machine_words(reading.facts), rows)


# --- Feeds ---

@dataclass(frozen=True)
class FeedRow:
    name: str
    state: str                  # a FeedState value
    paused: bool                # held by `//feed pause`; never said of a feed that stopped or failed
    progress: Optional[float]   # 0..1 of its bar; None while it catches up without a count
    count: str                  # its rows in the history, "23 436"; empty when the row says only its state
    detail: str                 # what follows the count ("/ 23 356 photos ETA: 13h", "photos"), else the state

    @property
    def text(self) -> str:
        return f"{self.count} {self.detail}" if self.count else self.detail


@dataclass(frozen=True)
class FeedsBox:
    rows: List[FeedRow]
    total: str                  # the rows of every feed, "24 670"


def feed_row(name: str, status: dict) -> FeedRow:
    """One feed from its runner's status: "1 234 / 23 356 photos ETA: 13h" through a catch-up
    (the total is what it will hold once caught up), "23 436 messages" once live, the state
    word otherwise — and "paused" in place of them all while it is held."""
    state = status["state"]
    items = status.get("items", "items")
    progress: Optional[float] = 0.0
    count = ""
    if state == FeedState.LIVE.value:
        progress = 1.0
        count, detail = format_count(status["stored"]), items
    elif state == FeedState.CATCHING_UP.value:
        progress = status.get("progress")
        stored, total = status["stored"], status.get("total")
        count = format_count(stored)
        detail = items if total in (None, stored) else f"/ {format_count(total)} {items}"
        if status.get("eta_seconds") is not None:
            detail += f" ETA: {format_eta(status['eta_seconds'])}"
    else:
        detail = state
    paused = bool(status.get("paused")) and state not in FEED_ENDED
    if paused:
        count, detail = "", "paused"
    return FeedRow(FEED_SHORT_NAMES.get(name, name), state, paused, progress, count, detail)


def feeds() -> FeedsBox:
    """Every running feed, in the order they were started."""
    registry = Feeds.get_instance()
    statuses = [(name, status) for name in registry.names() if (status := registry.status(name)) is not None]
    total = sum(status.get("stored") or 0 for _, status in statuses)
    return FeedsBox([feed_row(name, status) for name, status in statuses], format_count(total))


# --- Integrations ---

@dataclass(frozen=True)
class IntegrationRow:
    name: str
    state: str                  # an IntegrationState value
    status: str                 # how the state reads: "enabled", "needs 2FA", "needs macOS"
    attention: bool             # enabled and not working
    description: str = ""       # what it is, in a few words
    ask: str = ""               # what to ask the assistant about it; empty: nothing to ask


@dataclass(frozen=True)
class IntegrationsBox:
    rows: List[IntegrationRow]  # the enabled ones first, each group by name
    ok: int
    enabled: int


def integration_row(integration: Integration) -> IntegrationRow:
    state = integration.state
    needs_mac = isinstance(integration, MacOnlyIntegration)
    word = NEEDS_MAC if needs_mac else STATE_WORDS[state]
    description = IntegrationMonitor.class_of(integration).description().removesuffix(".")
    ask = "" if needs_mac else ASKS.get(state, "").format(name=integration.name)
    return IntegrationRow(integration.name, state.value, word, state in ATTENTION_STATES, description, ask)


def integrations() -> IntegrationsBox:
    """Every registered integration, the placeholders of the disabled ones included."""
    disabled = IntegrationState.DISABLED.value
    rows = sorted((integration_row(i) for i in IntegrationMonitor.get_instance().of_type(Integration)),
                  key=lambda row: (row.state == disabled, row.name.lower()))
    return IntegrationsBox(rows, ok=sum(1 for row in rows if row.state == IntegrationState.OK.value),
                           enabled=sum(1 for row in rows if row.state != disabled))


# --- Prompt ---

@dataclass(frozen=True)
class PromptRow:
    name: str                   # "Home", "History", "Static"
    bytes: int
    size: str                   # "12.3 KB"
    share: float                # of the largest section, 0..1
    age: str                    # since it last changed, "12s" or "3m"; empty when just now or never
    recent: bool                # it changed within the last PROMPT_RECENT_SECONDS


@dataclass(frozen=True)
class PromptBox:
    rows: List[PromptRow]       # the sections in the prompt's order, then the history and the static text
    total: str                  # the prompt and the history, "81.2 KB"; empty before the first prompt is built
    over_budget: bool


def prompt(prompt_manager, now: Optional[float] = None) -> PromptBox:
    """The sizes of what the model is sent, a row per section (`PromptManager.get_section_stats`)."""
    stats = prompt_manager.get_section_stats() if prompt_manager else []
    if not stats:
        return PromptBox([], "", False)
    now = time.time() if now is None else now
    largest = max(size for _, size, _ in stats) or 1
    rows = []
    for key, size, updated in stats:
        age = int(now - updated) if updated > 0 else 0
        rows.append(PromptRow(key.replace('_', ' ').capitalize(), size, format_kb(size), size / largest,
                              "" if age <= 0 else (f"{age}s" if age < 60 else f"{age // 60}m"),
                              0 < age < PROMPT_RECENT_SECONDS))
    if not prompt_manager.prompt:
        return PromptBox(rows, "", False)
    history = next((size for key, size, _ in stats if key == 'history'), 0)
    total = len(prompt_manager.prompt.encode('utf-8')) + history
    return PromptBox(rows, format_kb(total), total > PROMPT_BUDGET_BYTES)


# --- Plan ---

@dataclass(frozen=True)
class PlanRow:
    name: str                   # "5 h", "Week"
    value: str                  # "62%"
    share: float                # of the window used, 0..1
    resets: str                 # "14:20" today, "Mon 09:00" another day; empty when the vendor names none
    state: str = USAGE_OK       # "warm" from the mark background work gives way at, "hot" when full


@dataclass(frozen=True)
class PlanBox:
    name: str                   # "Claude Pro", "ChatGPT Plus"; empty when Keep runs on no subscription
    rows: List[PlanRow]         # the plan's windows, the shortest first; none before the first reading
    note: str                   # what the owner should know now: paid usage drawn, background work waiting


def plan(usage: Optional[PlanUsage] = None, now: Optional[float] = None) -> PlanBox:
    """The limits of the subscription the tiers run on (`PlanUsage`); a box without a name on an
    API key or a local model, where there are none."""
    usage = usage or PlanUsage.shared()
    reading = usage.reading()
    if reading is None:
        route = usage.route()
        return PlanBox(usage.VENDORS[route] if route else "", [], "Reading the limits" if route else "")
    rows = []
    for window in reading.windows:
        state = USAGE_HOT if window.full else USAGE_WARM if window.percent >= usage.GIVE_WAY_PERCENT else USAGE_OK
        rows.append(PlanRow(window.label, f"{window.percent:.0f}%", min(1.0, max(0.0, window.percent / 100.0)),
                            reset_words(window.resets_at, now), state))
    if reading.paid:
        note = "Drawing on paid extra usage"
    else:
        note = "Background work waits for the reset" if usage.background_hold(now) else ""
    return PlanBox(reading.plan, rows, note)


# --- Cost ---

@dataclass(frozen=True)
class CostRow:
    name: str                   # the API key's
    total: str                  # what it spent over the days, "$210"
    amounts: List[float]        # dollars a day, aligned with the days


@dataclass(frozen=True)
class CostBox:
    name: str                   # "Anthropic API cost"; empty on a subscription and without an admin key to read it by
    total: str                  # the days together, "$322"; empty before the first reading
    yesterday: str              # the newest whole day, "$16"
    ceiling: float              # the top of the axis, dollars
    days: List[str]             # ISO dates (UTC, as Anthropic bills), oldest first, today last
    rows: List[CostRow]         # a key keeps its place, and with it its colour, through a month it spent nothing in
    note: str                   # why there are no figures, or no newer ones


NO_COST = CostBox("", "", "", 0.0, [], [], "")


def format_dollars(amount: float) -> str:
    """"$322", and the cents of a small one: "$3.20"."""
    return f"${amount:.0f}" if amount >= 10 else f"${amount:.2f}"


def cost(reading: Optional[CostReading] = None, usage: Optional[PlanUsage] = None) -> CostBox:
    """What the Anthropic API keys spent over the last month, where `plan` has no limits to show;
    a box without a name on a subscription and on an install with no admin key."""
    if (usage or PlanUsage.shared()).route() is not None:
        return NO_COST
    if reading is None:
        bill = AnthropicCost.shared()
        if not bill.configured():
            return NO_COST
        reading = bill.reading()
    name = "Anthropic API cost"
    if not reading.days:
        return CostBox(name, "", "", 0.0, [], [], reading.error or "Reading the cost")
    days = reading.days[-MONTH_DAYS:]
    rows = []
    for key in reading.keys:
        amounts = [round(reading.spent(day).get(key, 0.0), 2) for day in days]
        rows.append(CostRow(key, format_dollars(sum(amounts)), amounts))
    return CostBox(name, format_dollars(reading.month), format_dollars(sum(reading.yesterday.values())),
                   Axis.nice_ceil(max(reading.total((day,)) for day in days)), [day.isoformat() for day in days],
                   rows, reading.error)


def snapshot(prompt_manager) -> dict:
    """The boxes as the apps read them, in the order they stand on the screen."""
    return {"machine": asdict(machine()), "feeds": asdict(feeds()), "integrations": asdict(integrations()),
            "prompt": asdict(prompt(prompt_manager)), "plan": asdict(plan()),
            "cost": asdict(cost())}
