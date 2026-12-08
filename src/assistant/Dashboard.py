"""What a dashboard shows of the system, worked out once for every screen that shows it.

The console's Dashboard tab and the app's (`GET /app/dashboard`) hold the same boxes: the
feeds, the integrations and the prompt. Each is built here from the system's own state as plain
values — the rows, their order, their words and their counts. A colour, a symbol and a width
are each screen's own, chosen from a row's `state`. `snapshot` is the three as JSON, and its
fields are a contract with the apps."""
import time
from dataclasses import asdict, dataclass
from typing import List, Optional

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


@dataclass(frozen=True)
class IntegrationsBox:
    rows: List[IntegrationRow]  # the enabled ones first, each group by name
    ok: int
    enabled: int


def integration_row(integration: Integration) -> IntegrationRow:
    state = integration.state
    word = NEEDS_MAC if isinstance(integration, MacOnlyIntegration) else STATE_WORDS[state]
    return IntegrationRow(integration.name, state.value, word, state in ATTENTION_STATES)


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


def snapshot(prompt_manager) -> dict:
    """The three boxes as the apps read them."""
    return {"feeds": asdict(feeds()), "integrations": asdict(integrations()), "prompt": asdict(prompt(prompt_manager))}
