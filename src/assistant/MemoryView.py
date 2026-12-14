"""What a screen shows of the long-term memory, worked out once for every screen that shows it.

The console's Memory tabs and the app's Memory tab (`GET /app/memory`) hold the same four
parts: the memory bank, the procedures, the memos and the watch list. Each is read here from
its files as plain values — the text, its sections and their sizes, the facts a summary says,
the watch items and where each stands — and worded here, so the two screens say the same. A
colour, a symbol and a width are each screen's own, chosen from a `state`.

**Masking is here and nowhere else.** Every text leaves this module through `Redactor.mask`,
and the masks are marked on the spans (`secret`), so a screen never holds a vaulted value in
the clear and cannot forget to hide one.

A part's reading — the files read, masked and parsed (`common/MarkdownBlocks`) — is kept until
its text or the vault changes. What depends on the clock ("in 2h 5m", "3d") is worked out at
every asking. `snapshot` is the four cards as JSON, under the memory's size per day
(`MemoryGrowth`, the chart over them), and `document` one row's text as blocks; their fields
are a contract with the apps (`docs/plans/APP_MEMORY_PLAN.md`).
"""
import dataclasses
import os
import re
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Dict, List, NamedTuple, Optional, Tuple

from assistant import FirstRun, MemoryFile, MemoryGrowth, WatchList
from assistant.MemoryDocs import MemoryDocs
from assistant.Memos import Memos
from assistant.Procedures import Procedures
from common import MarkdownBlocks
from common.logging import info, trace
from common.MarkdownBlocks import Block, Span
from common.Paths import MEMORY_LOG_DIR
from common.vault.Redactor import Redactor
from common.vault.Vault import Vault

FIRST_CURATION_LABEL = "Heads up"
FIRST_CURATION_NOTICE = ("Keep is building its memory for the first time. What you read here is a "
                         "work in progress and may look wrong until that finishes.")
NOTES_BAND = "New notes"
NO_BANK = "No memory bank yet."

# A file the LLM has not loaded for this many days is counted as unused.
IDLE_DAYS = 30
# A check this many cadences after the last one is no longer merely due: it was missed.
LATE_FACTOR = 1.5
# A due date this near is a warning.
DUE_SOON_DAYS = 2

# How a fact of a summary stands.
OK, IDLE, ATTENTION, LATE = "ok", "idle", "attention", "late"
# How a word reads beside the others: ordinary, secondary, or standing for nothing.
PLAIN, QUIET, NONE = "", "quiet", "none"
# Where a cadence is: on schedule, a check due, a check missed (NONE without one).
CHECK_OK, CHECK_DUE_NOW, CHECK_LATE = "ok", "due", "late"
# Where a due date is (NONE without one).
DUE_AHEAD, DUE_SOON, DUE_PASSED = "ahead", "soon", "passed"
# When a file was last loaded.
USED_TODAY, USED_WEEK, USED_MONTH, USED_IDLE, USED_NEVER = "today", "week", "month", "idle", "never"

BANK, PROCEDURES, MEMOS, WATCH = "bank", "procedures", "memos", "watch"
STORES = {PROCEDURES: Procedures, MEMOS: Memos}
ROW_SECTION, ROW_NOTES, ROW_TOP, ROW_PART = "section", "notes", "top", "part"
PART_DEPTH = 1               # a section's parts are the headings one level under it, as in the console's outline
BANK_TOP = "Memory bank"     # the row of what stands above the first section, when that has no title


# --- Words ---

def amount(chars: int) -> str:
    return str(chars) if chars < 1000 else f"{chars / 1000:.1f}k"


def kilobytes(chars: int) -> str:
    return f"{chars / 1024:.1f} KB"


def counted(count: int, noun: str, plural: str = "") -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {plural or noun + 's'}"


def span(delta: timedelta) -> str:
    """A length of time in the two units that matter: "42m", "3h 50m", "2d 4h", "12d"."""
    minutes = int(abs(delta).total_seconds() // 60)
    if minutes < 1:
        return "<1m"
    if minutes < 60:
        return f"{minutes}m"
    hours, minutes = divmod(minutes, 60)
    if hours < 24:
        return f"{hours}h {minutes}m" if minutes else f"{hours}h"
    days_, hours = divmod(hours, 24)
    return f"{days_}d {hours}h" if days_ < 7 and hours else f"{days_}d"


def days(count: int) -> str:
    return "1 day" if count == 1 else f"{count} days"


def when(moment: datetime, now: datetime) -> str:
    """A moment as a reader places it: "today 18:30", "tomorrow 07:00", "Sat Nov 8 12:20"."""
    offset = (moment.date() - now.date()).days
    day = {0: "today", 1: "tomorrow", -1: "yesterday"}.get(offset) or moment.strftime("%a %b %-d")
    return f"{day} {moment:%H:%M}"


def day_distance(offset: int) -> str:
    """A day `offset` days from today: "today", "in 3 days", "2 days ago"."""
    if offset == 0:
        return "today"
    return f"in {days(offset)}" if offset > 0 else f"{days(-offset)} ago"


def age(delta: timedelta) -> str:
    """A time since, in at most four cells: "now", "42m", "5h", "3d", "6w", "4mo", "2y"."""
    minutes = int(delta.total_seconds() // 60)
    if minutes < 1:
        return "now"
    if minutes < 60:
        return f"{minutes}m"
    if minutes < 24 * 60:
        return f"{minutes // 60}h"
    days_ = minutes // (24 * 60)
    if days_ < 14:
        return f"{days_}d"
    if days_ < 60:
        return f"{days_ // 7}w"
    return f"{days_ // 30}mo" if days_ < 365 else f"{days_ // 365}y"


def age_state(delta: timedelta) -> str:
    """How fresh a use is: today, this week, this month, or idle."""
    if delta < timedelta(days=1):
        return USED_TODAY
    if delta < timedelta(days=7):
        return USED_WEEK
    return USED_MONTH if delta < timedelta(days=IDLE_DAYS) else USED_IDLE


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


# --- Facts ---

@dataclass(frozen=True)
class Detail:
    text: str
    state: str = PLAIN          # PLAIN, QUIET, NONE, or a watch state


@dataclass(frozen=True)
class Fact:
    """One figure of a part's summary — a tile in the console."""
    key: str                    # "size", "sections", "curation", "notes", "used", "unused", "next_check", …
    label: str
    value: str
    state: str                  # OK, IDLE, ATTENTION or LATE
    details: List[Detail] = field(default_factory=list)


def fact(key: str, label: str, value: str, state: str, *details) -> Fact:
    return Fact(key, label, value, state, [d if isinstance(d, Detail) else Detail(d) for d in details])


class Stats(NamedTuple):
    """What a text amounts to."""
    chars: int = 0
    words: int = 0
    lines: int = 0
    entries: int = 0     # bullets and numbered items


def measure(lines: List[str]) -> Stats:
    return Stats(chars=sum(len(line) for line in lines), words=sum(len(line.split()) for line in lines), lines=len(lines),
                 entries=sum(1 for line in lines if MarkdownBlocks.BULLET.match(line) or MarkdownBlocks.NUMBERED.match(line)))


def size_fact(stats: Stats) -> Fact:
    """How much text there is — the first fact of every part."""
    return fact("size", "Size", kilobytes(stats.chars), OK, counted(stats.words, "word"), counted(stats.lines, "line"))


def sections_fact(headings: list, entries: int, label: str = "Sections") -> Fact:
    """How the text is divided; `headings` is an outline, the reader's or a screen's laid-out one."""
    sections = sum(1 for heading in headings if heading.depth == 0 and heading.level)
    if not sections:
        return fact("sections", label, "–", IDLE, "no headings")
    titled = sum(1 for heading in headings if heading.level)
    return fact("sections", label, str(sections), OK, counted(titled, "heading"), counted(entries, "entry", "entries"))


def curation_fact(last: Optional[datetime], nights: int, now: datetime) -> Fact:
    if last is None:
        return fact("curation", "Last curation", "never", IDLE, "no curation on record")
    return fact("curation", "Last curation", f"{span(now - last)} ago", OK, when(last, now),
                f"{counted(nights, 'night')} on record")


def notes_fact(notes: int) -> Fact:
    if not notes:
        return fact("notes", "New notes", "none", IDLE, "as the curator left it")
    return fact("notes", "New notes", counted(notes, "note"), ATTENTION, "awaiting the next curation")


def idle_names(names: List[str], used: Dict[str, datetime], now: datetime) -> List[str]:
    return [name for name in names if name not in used or now - used[name] >= timedelta(days=IDLE_DAYS)]


def used_facts(store, names: List[str], used: Dict[str, datetime], now: datetime) -> List[Fact]:
    """When the files of `store` were last loaded, and how many have not been for long."""
    used = {name: used[name] for name in names if name in used}
    if not used:
        last = fact("used", "Last used", "–", IDLE, f"no {store.NOUN} loaded yet")
    else:
        name, moment = max(used.items(), key=lambda pair: pair[1])
        last = fact("used", "Last used", f"{span(now - moment)} ago", OK, name, when(moment, now))
    if not names:
        return [last, fact("unused", "Unused", "–", IDLE, store.EMPTY)]
    idle = idle_names(names, used, now)
    if not idle:
        return [last, fact("unused", "Unused", "none", OK, f"all loaded in the last {IDLE_DAYS} days")]
    never = len(names) - len(used)
    details = [f"not loaded in {IDLE_DAYS} days"] + ([f"{never} never"] if never else [])
    return [last, fact("unused", "Unused", f"{len(idle)} of {len(names)}", ATTENTION, *details)]


def used_words(moment: Optional[datetime], now: datetime) -> Tuple[str, str]:
    """When a file was last loaded as a cell says it, and how fresh that is."""
    if moment is None:
        return "never", USED_NEVER
    delta = max(timedelta(0), now - moment)
    return age(delta), age_state(delta)


# --- The watch list ---

class Kind(NamedTuple):
    """What an item needs, most urgent first by `rank`."""
    label: str
    state: str
    rank: int


PAST_DUE = Kind("past due", "past_due", 0)
OVERDUE = Kind("overdue", "overdue", 1)
CHECK_DUE = Kind("check due", "check_due", 2)
STALE = Kind("stale", "stale", 3)
ON_TRACK = Kind("on track", "on_track", 4)
POLLED = Kind("polled", "polled", 5)        # has a cadence nobody here can read
WAITING = Kind("waiting", "waiting", 6)     # no cadence: it only waits for its due date
OPEN = Kind("open", "open", 7)              # neither a cadence nor a due date


class Entry(NamedTuple):
    """One item as a screen shows it at a given moment."""
    item: WatchList.Item
    kind: Kind
    reason: str
    checked: Optional[datetime]
    next_check: Optional[datetime]   # None without a readable cadence, and for an item never checked
    fraction: Optional[float]        # the share of the cadence gone since the last check; None when not polled
    due_days: Optional[int]          # days until the due date, negative once it has passed

    @property
    def check_state(self) -> str:
        if self.fraction is None:
            return NONE
        if self.fraction >= LATE_FACTOR:
            return CHECK_LATE
        return CHECK_DUE_NOW if self.fraction >= 1 else CHECK_OK

    @property
    def due_state(self) -> str:
        if self.due_days is None:
            return DUE_AHEAD if self.item.due else NONE
        if self.due_days < 0:
            return DUE_PASSED
        return DUE_SOON if self.due_days <= DUE_SOON_DAYS else DUE_AHEAD

    @property
    def urgency(self) -> tuple:
        if self.kind in (PAST_DUE, WAITING):
            order = self.due_days
        else:
            order = self.next_check.timestamp() if self.next_check else 0
        return self.kind.rank, order, self.item.name


def assess(item: WatchList.Item, now: datetime) -> Entry:
    """Where `item` stands at `now`: what it needs, why, and when its next check falls."""
    every = WatchList.interval(item.every)
    checked = WatchList.stamp(item.checked)
    due = WatchList.stamp(item.due)
    due_days = (due.date() - now.date()).days if due else None
    next_check = checked + every if every and checked else None
    fraction = None
    if every:
        fraction = (now - checked) / every if checked else 1.0
    stale = WatchList.staleness(item, now.date())

    if (reached := WatchList.fell_due(item, now)) is not None:
        kind, reason = PAST_DUE, f"due time reached {span(now - reached)} ago, not looked at since"
    elif due_days is not None and due_days < 0:
        kind, reason = PAST_DUE, f"due date passed {days(-due_days)} ago"
    elif every and checked is None:
        kind, reason = CHECK_DUE, "never checked"
    elif every and fraction >= LATE_FACTOR:
        kind, reason = OVERDUE, f"check is {span(now - next_check)} late"
    elif every and fraction >= 1:
        kind, reason = CHECK_DUE, "check due now"
    elif stale:
        kind, reason = STALE, stale.removeprefix("STALE: ")
    elif every:
        kind, reason = ON_TRACK, f"next check in {span(next_check - now)}"
    elif item.every:
        kind, reason = POLLED, f"cadence \"{item.every}\" not understood"
    elif due_days is not None:
        kind, reason = WAITING, f"waits for its due date, {day_distance(due_days)}"
    else:
        kind, reason = OPEN, "no cadence, no due date"
    return Entry(item, kind, reason, checked, next_check, fraction, due_days)


def next_check_words(entry: Entry, now: datetime) -> Tuple[str, str]:
    """When the next check falls, and how that reads: empty for an item nobody polls, "?" for
    a cadence that cannot be read."""
    if entry.fraction is None:
        return ("?" if entry.item.every else ""), NONE
    if entry.next_check is None:
        return "now", entry.check_state
    if entry.next_check <= now:
        return f"{span(now - entry.next_check)} late", entry.check_state
    return f"in {span(entry.next_check - now)}", PLAIN


def last_check_words(entry: Entry, now: datetime) -> Tuple[str, str]:
    return (f"{span(now - entry.checked)} ago", QUIET) if entry.checked else ("never", NONE)


def due_words(entry: Entry, now: datetime) -> Tuple[str, str]:
    """The due date with how far off it is: "Mar 12 · in 2d", "Mar 10 17:00 · in 3h"."""
    item = entry.item
    if not item.due or entry.due_days is None:
        return item.due, entry.due_state
    offset = entry.due_days
    distance = {0: "today", 1: "tomorrow"}.get(offset) or (f"in {offset}d" if offset > 0 else f"{-offset}d ago")
    if ":" in item.due and (moment := WatchList.due_moment(item)) is not None:
        if offset == 0:
            distance = f"in {span(moment - now)}" if moment > now else f"{span(now - moment)} ago"
        return f"{moment:%b %-d %H:%M} · {distance}", entry.due_state
    return f"{WatchList.stamp(item.due):%b %-d} · {distance}", entry.due_state


@dataclass(frozen=True)
class ItemFact:
    """One line of what is known of a watch item. An empty value stands for nothing there."""
    label: str
    value: str
    state: str = PLAIN                  # PLAIN, QUIET, NONE, a watch state, a check state or a due state
    progress: Optional[float] = None    # the cadence gone, on the line a bar goes under


def item_facts(entry: Entry, now: datetime) -> List[ItemFact]:
    item = entry.item
    text, state = next_check_words(entry, now)
    if entry.next_check:
        text += f" · {when(entry.next_check, now)}"
    elif entry.fraction is None and not item.every:
        text = "not polled"
    facts = [ItemFact("Status", entry.reason, entry.kind.state), ItemFact("Next check", text, state, entry.fraction)]
    facts.append(ItemFact("Last check", f"{span(now - entry.checked)} ago · {item.checked}") if entry.checked
                 else ItemFact("Last check", "never", NONE))
    facts.append(ItemFact("Cadence", item.every, PLAIN if item.every else NONE))
    if entry.due_days is not None:
        facts.append(ItemFact("Due", f"{item.due} · {day_distance(entry.due_days)}", entry.due_state))
    else:
        facts.append(ItemFact("Due", item.due, PLAIN if item.due else NONE))
    for label, value in (("Updated", item.updated), ("Created", item.created)):
        moment = WatchList.stamp(value)
        distance = f" · {day_distance((moment.date() - now.date()).days)}" if moment else ""
        facts.append(ItemFact(label, f"{value}{distance}", QUIET))
    return facts


def watch_facts(entries: List[Entry], now: datetime) -> List[Fact]:
    """The watch list's summary: the size of the notes, the next check, the last one, how many are watched."""
    notes = [entry.item.note for entry in entries]
    size = size_fact(Stats(sum(len(note) for note in notes), sum(len(note.split()) for note in notes),
                           sum(len(note.splitlines()) for note in notes)))
    return [size, _next_check_fact(entries, now), _last_check_fact(entries, now), _watching_fact(entries)]


def _next_check_fact(entries: List[Entry], now: datetime) -> Fact:
    polled = [entry for entry in entries if entry.fraction is not None]
    if not polled:
        return fact("next_check", "Next check", "–", IDLE, "nothing is polled")
    soonest = min(polled, key=lambda entry: entry.next_check or datetime.min)
    state = LATE if soonest.check_state == CHECK_LATE else ATTENTION
    if soonest.next_check is None:
        return fact("next_check", "Next check", "now", state, soonest.item.name, "never checked")
    at = when(soonest.next_check, now)
    if soonest.next_check <= now:
        return fact("next_check", "Next check", f"{span(now - soonest.next_check)} late", state, soonest.item.name, at)
    return fact("next_check", "Next check", f"in {span(soonest.next_check - now)}", OK, soonest.item.name, at)


def _last_check_fact(entries: List[Entry], now: datetime) -> Fact:
    checked = [entry for entry in entries if entry.checked]
    if not checked:
        return fact("last_check", "Last check", "–", IDLE, "nothing checked yet")
    latest = max(checked, key=lambda entry: entry.checked)
    return fact("last_check", "Last check", f"{span(now - latest.checked)} ago", OK, latest.item.name,
                when(latest.checked, now))


def _watching_fact(entries: List[Entry]) -> Fact:
    polled = sum(1 for entry in entries if entry.item.every)
    dated = sum(1 for entry in entries if not entry.item.every and entry.due_days is not None)
    groups = ((polled, "polled", ON_TRACK.state), (dated, "waiting for a date", WAITING.state),
              (len(entries) - polled - dated, "open", QUIET))
    details = [Detail(f"{count} {label}", state) for count, label, state in groups if count]
    return fact("watching", "Watching", counted(len(entries), "item"), OK, *(details or [Detail(WatchList.EMPTY, NONE)]))


# --- A part's text ---

@dataclass(frozen=True)
class Row:
    """One entry of a text part: a section of the bank, a part of one, the notes after them, a
    procedure, a memo."""
    id: str
    name: str
    size: int                   # characters
    accent: int                 # the section's index, which a screen takes its colour by
    kind: str                   # ROW_SECTION, ROW_NOTES, ROW_TOP or ROW_PART
    start: int                  # its lines in the reading
    until: int
    parts: Tuple["Row", ...] = ()   # a section's: the headings one level under it, each a row of its own
    within: str = ""            # a part's: the name of its section


@dataclass(frozen=True)
class Reading:
    """One part's text as a screen shows it: masked, read as blocks, and divided into rows."""
    lines: List[str]                        # masked, their line ends kept
    bands: Dict[int, Tuple[str, str]]       # the strip before a line: its index → (title, detail)
    notes: int                              # the notes taken since the last curation
    stats: Stats
    document: MarkdownBlocks.Document       # the masks marked `secret` on its spans
    rows: List[Row]
    files: Dict[str, str] = field(default_factory=dict)     # a procedure's or memo's own text, masked, by row id
    missing: bool = False                   # there is no such part yet: the text says so

    def row(self, row_id: str) -> Optional[Row]:
        """The row of that id, a section's part included."""
        return next((row for section in self.rows for row in (section, *section.parts) if row.id == row_id), None)


def bank_text(path: str = None) -> Tuple[str, bool]:
    """The bank as it is now, unmasked, and whether there is none (the text then says so)."""
    path = path or MemoryFile.MEMORY_FILE
    if not os.path.exists(path):
        return f"No memory bank found at {path}\n", True
    with open(path, 'r', encoding='utf-8') as f:
        return f.read(), False


def by_last_use(names: List[str], used: Dict[str, datetime]) -> List[str]:
    """`names` as every screen lists them: the one the LLM loaded last first, the never loaded after them by name."""
    return sorted(sorted(names), key=lambda name: (name in used, used.get(name, datetime.min)), reverse=True)


def _doc_files(store) -> List[Tuple[str, str]]:
    return [(name, (store.read(name) or "").strip()) for name in by_last_use(store.names(), store.last_used())]


def docs_text(store, files: List[Tuple[str, str]] = None) -> str:
    """Every file of `store` in full, each under its name, unmasked."""
    files = _doc_files(store) if files is None else files
    if not files:
        return store.EMPTY + "\n"
    notes = getattr(store, "NOTES_HEADING", "")
    parts = []
    for name, text in files:
        # The "## name" here replaces the file's own "# name"; every heading in its body sits below that.
        body = text.removeprefix(f"# {name}\n").removeprefix("# ")
        parts += [f"## {name}", "", _as_section(body, notes), ""]
    return "\n".join(parts) + "\n"


def _as_section(body: str, notes: str) -> str:
    """A file's body under its name: every heading one level further down, a line of a code fence
    as it was written, and a fence the file leaves open closed — the files after it are no code."""
    lines, fence = [], ""
    for line in body.split("\n"):
        if mark := MarkdownBlocks.FENCE.match(line):
            fence = "" if fence else mark.group(1)
        elif not fence:
            line = re.sub(r"^(#+)(?= )", lambda m: "#" * max(len(m.group(1)) + 1, 3), line)
            if notes and line == f"#{notes}":
                # The curator's "## Notes" is shown lower-case, like the names around it; the file keeps its spelling.
                line = f"#{notes.lower()}"
        lines.append(line)
    return "\n".join(lines).strip() + (f"\n{fence}" if fence else "")


DOCS_TOP_LEVEL = 2      # every file is a section of its part, whatever headings its text has


def curations(log_dir: Path = None) -> Tuple[Optional[datetime], int]:
    """When the bank was last curated and on how many nights, from the snapshots on record."""
    try:
        names = [path.name for path in (log_dir or MEMORY_LOG_DIR).glob("*_memory.md")]
    except OSError:
        return None, 0
    nights = {name[:8] for name in names if re.match(r"\d{8}_", name)}
    try:
        return datetime.strptime(max(names, default="")[:15], "%Y%m%d_%H%M%S"), len(nights)
    except ValueError:
        return None, len(nights)


def notice() -> Optional[dict]:
    """The heads-up over the memory while the first curation runs."""
    if FirstRun.curation_progress() is None:
        return None
    return {"label": FIRST_CURATION_LABEL, "text": FIRST_CURATION_NOTICE}


# --- The blocks as the apps read them ---

def _wire_spans(spans: List[Span]) -> List[dict]:
    out: List[dict] = []
    before = None
    for piece in spans:
        if not piece.text:
            continue
        if before is not None and before.style == piece.style:
            out[-1]["text"] += piece.text
            continue
        before = piece
        styled = {"text": piece.text}
        styled.update({name: True for name in ("bold", "italic", "code", "struck", "key", "secret") if getattr(piece, name)})
        if piece.href:
            styled["href"] = piece.href
        out.append(styled)
    return out


def wire_blocks(blocks: List[Block]) -> List[dict]:
    """`blocks` JSON-ready: a table's rows gathered into one block (`header`, `rows` of cells), a
    fence's into one (`lines`), and a blank line kept only where it parts two blocks of text."""
    out: List[dict] = []
    for block in blocks:
        kind = block.kind
        last = out[-1] if out else None
        if kind == MarkdownBlocks.BLANK:
            if last is not None and last["kind"] not in (MarkdownBlocks.BLANK, MarkdownBlocks.HEADING_KIND,
                                                         MarkdownBlocks.BAND_KIND):
                out.append({"kind": kind})
            continue
        if kind == MarkdownBlocks.CODE:
            if last is None or last["kind"] != kind:
                out.append(last := {"kind": kind, "accent": block.accent, "lines": []})
            last["lines"].append(_wire_spans(block.spans))
            continue
        if kind == MarkdownBlocks.TABLE:
            if last is None or last["kind"] != kind or last["table"] != block.table:
                out.append(last := {"kind": kind, "accent": block.accent, "table": block.table, "header": None, "rows": []})
            cells = [_wire_spans(cell) for cell in block.cells]
            if block.rule:
                continue
            if block.header and not last["rows"] and last["header"] is None:
                last["header"] = cells
            else:
                last["rows"].append(cells)
            continue
        wired = {"kind": kind, "accent": block.accent, "indent": block.indent, "spans": _wire_spans(block.spans)}
        if kind == MarkdownBlocks.HEADING_KIND:
            wired.update(level=block.level, depth=block.depth)
        elif kind == MarkdownBlocks.BULLET_KIND and block.task:
            wired["task"] = block.task
        elif kind == MarkdownBlocks.NUMBERED_KIND:
            wired["marker"] = block.marker
        elif kind == MarkdownBlocks.BAND_KIND:
            wired.update(title=block.title, detail=block.detail)
        out.append(wired)
    while out and out[-1]["kind"] == MarkdownBlocks.BLANK:
        out.pop()
    for wired in out:
        wired.pop("table", None)
    return out


class MemoryView:
    """The memory as the screens show it, over one redactor. `shared()` is the process's own,
    over the vault singleton: the console's tabs and the app's routes read through it, so a
    part is read, masked and parsed once for both."""

    _shared: Optional["MemoryView"] = None
    _shared_lock = threading.Lock()

    def __init__(self, redactor: Optional[Redactor] = None):
        self._redactor = redactor       # None: over the vault singleton, resolved when first asked
        self._lock = threading.RLock()
        self._kept: Dict[str, tuple] = {}

    @classmethod
    def shared(cls) -> "MemoryView":
        with cls._shared_lock:
            if cls._shared is None:
                cls._shared = cls()
            return cls._shared

    @property
    def redactor(self) -> Redactor:
        with self._lock:
            if self is MemoryView._shared:
                vault = Vault.get_instance()    # the singleton may be another by now
                if self._redactor is None or self._redactor.vault is not vault:
                    self._redactor = Redactor(vault)
                    trace(f"Memory view: masking over the vault, {len(vault)} secret(s)")
            elif self._redactor is None:
                self._redactor = Redactor(Vault.get_instance())
            return self._redactor

    def _keep(self, slot: str, version: tuple, read: Callable[[], object]):
        """What `read` made of `slot`, kept until `version`, the redactor or the vault changes."""
        with self._lock:
            redactor = self.redactor
            version = (version, redactor, redactor.vault.version)
            kept = self._kept.get(slot)
            if kept is None or kept[0] != version:
                kept = self._kept[slot] = (version, read())
            return kept[1]

    # --- Reading ---

    def bank(self, path: str = None) -> Reading:
        """The memory bank: the curated part, then the notes taken since under a band of their own."""
        path = path or MemoryFile.MEMORY_FILE
        try:
            text, missing = bank_text(path)
            offset = None if missing else MemoryFile.curated_length(path)
        except (OSError, UnicodeDecodeError) as e:
            text, missing, offset = f"Error reading memory: {e}\n", True, None
        return self._keep(BANK, (path, text, offset), lambda: self._read_bank(text, offset, missing))

    def _read_bank(self, text: str, offset: Optional[int], missing: bool) -> Reading:
        mask = self.redactor.mask
        curated, notes = (text[:offset], text[offset:]) if offset is not None else (text, "")
        lines = mask(curated).splitlines(keepends=True)
        bands = {}
        count = len(re.split(r"\n\s*\n", notes.strip())) if notes.strip() else 0
        if count:
            bands[len(lines)] = (NOTES_BAND, f"{counted(count, 'note')} since the last curation")
            lines += mask(notes).splitlines(keepends=True)
        document = self._parse(lines, bands)
        rows = [] if missing else _bank_rows(document)
        trace(f"Memory view: bank read, {len(lines)} line(s), {count} note(s) after the curated part, "
              f"{len(rows)} row(s) with {sum(len(row.parts) for row in rows)} part(s)")
        return Reading(lines, bands, count, measure(lines), document, rows, missing=missing)

    def docs(self, store) -> Reading:
        """Every procedure, or every memo, in full: each a section under its name, the last used first."""
        files = _doc_files(store)
        text = docs_text(store, files)
        return self._keep(store.PLURAL, (text,), lambda: self._read_docs(store, files, text))

    def _read_docs(self, store, files: List[Tuple[str, str]], text: str) -> Reading:
        mask = self.redactor.mask
        lines = mask(text).splitlines(keepends=True)
        document = self._parse(lines, {}, DOCS_TOP_LEVEL)
        sections = [heading for heading in document.headings if heading.depth == 0]
        taken, rows, texts = set(), [], {}
        # A row's id is its name's, whatever was loaded since: an app opens the row it listed.
        ids = {name: _unique(slug(mask(name)), taken) for name in sorted(name for name, _ in files)}
        for heading, (name, own) in zip(sections, files):
            row_id = ids[name]
            rows.append(Row(row_id, heading.title, heading.size, heading.accent, ROW_SECTION, heading.line, heading.until))
            texts[row_id] = mask(own) + "\n"
        trace(f"Memory view: {len(rows)} {store.PLURAL} read, {len(lines)} line(s)")
        return Reading(lines, {}, 0, measure(lines), document, rows, texts, missing=not files)

    def _parse(self, lines: List[str], bands: Dict[int, Tuple[str, str]], top: Optional[int] = None) -> MarkdownBlocks.Document:
        """`lines` read as blocks, every mask in them marked on its span."""
        source = [line.rstrip("\n\r").expandtabs(MarkdownBlocks.TAB_WIDTH) for line in lines]
        document = MarkdownBlocks.parse(source, bands, top=top)
        redactor = self.redactor
        if not redactor.active:
            return document
        masks = {i: found for i, line in enumerate(source) if (found := redactor.masked_spans(line))}
        if not masks:
            return document
        blocks = [dataclasses.replace(block, spans=MarkdownBlocks.lit(block.spans, masks[block.line]),
                                      cells=[MarkdownBlocks.lit(cell, masks[block.line]) for cell in block.cells])
                  if block.line in masks and block.kind != MarkdownBlocks.BAND_KIND else block
                  for block in document.blocks]
        return document._replace(blocks=blocks)

    def watch(self) -> List[WatchList.Item]:
        """The open items with every vaulted value masked."""
        return self._keep(WATCH, WatchList.version(), self._read_watch)

    def _read_watch(self) -> List[WatchList.Item]:
        mask = self.redactor.mask
        # Every line of an item is somebody's words: a due or a cadence written by hand can hold a value too.
        items = [dataclasses.replace(item, **{name: mask(value) for name, value in dataclasses.asdict(item).items()})
                 for item in WatchList.items()]
        trace(f"Memory view: {len(items)} open watch item(s) read")
        return items

    def entries(self, now: datetime) -> List[Entry]:
        """The open items as they stand at `now`, most urgent first."""
        return sorted((assess(item, now) for item in self.watch()), key=lambda entry: entry.urgency)

    def note(self, item: WatchList.Item) -> MarkdownBlocks.Document:
        """An item's note read as blocks (the item one of `watch()`, so its note is masked)."""
        return self._parse(item.note.splitlines(), {})

    # --- The cards ---

    def snapshot(self, now: datetime = None) -> dict:
        """The memory's growth and the four cards as the apps read them, in the order they
        stand on the screen."""
        now = now or datetime.now()
        return {"notice": notice(), "growth": MemoryGrowth.read(now.date()).wire(), BANK: self._bank_card(now),
                PROCEDURES: self._docs_card(Procedures, now), MEMOS: self._docs_card(Memos, now),
                WATCH: self._watch_card(now)}

    def _bank_card(self, now: datetime) -> dict:
        reading = self.bank()
        last, nights = curations()
        facts = [size_fact(reading.stats), sections_fact(reading.document.headings, reading.stats.entries),
                 curation_fact(last, nights, now), notes_fact(reading.notes)]
        detail = [] if reading.missing else [f"Curated {facts[2].value}" if last else "Never curated"]
        if reading.notes:
            detail.append(f"{counted(reading.notes, 'new note')}")
        return _card(reading, facts, detail, NO_BANK, [_text_row(row, reading) for row in reading.rows])

    def _docs_card(self, store, now: datetime) -> dict:
        reading = self.docs(store)
        used = store.last_used()
        names = [row.name for row in reading.rows]
        facts = [size_fact(reading.stats), sections_fact(reading.document.headings, reading.stats.entries, store.PLURAL.capitalize()),
                 *used_facts(store, names, used, now)]
        idle = len(idle_names(names, used, now))
        detail = [counted(len(names), store.NOUN, store.PLURAL)] + ([f"{idle} unused"] if idle else [])
        rows = []
        for row in reading.rows:
            words, state = used_words(used.get(row.name), now)
            rows.append({**_text_row(row, reading), "when": store.when(reading.files.get(row.id, "")),
                         "used": words, "used_state": state})
        return _card(reading, facts, detail if names else [], store.EMPTY, rows)

    def _watch_card(self, now: datetime) -> dict:
        entries = self.entries(now)
        facts = watch_facts(entries, now)
        detail = [counted(len(entries), "item")] if entries else []
        if entries and facts[1].state != IDLE:
            detail.append(f"next check {facts[1].value}")
        taken: set = set()
        rows = []
        for entry in entries:
            following, next_state = next_check_words(entry, now)
            due, due_state = due_words(entry, now)
            rows.append({"id": _unique(WatchList.slug(entry.item.name), taken), "name": entry.item.name,
                         "state": entry.kind.state, "status": entry.kind.label, "reason": entry.reason,
                         "next": following, "next_state": next_state, "progress": entry.fraction,
                         "last": last_check_words(entry, now)[0], "every": entry.item.every,
                         "due": due, "due_state": due_state})
        return {"size": facts[0].value, "detail": " · ".join(detail), "facts": [asdict(f) for f in facts], "rows": rows,
                "empty": WatchList.EMPTY}

    # --- One row's text ---

    def document(self, box: str, row_id: str, now: datetime = None) -> Optional[dict]:
        """The text of the row `row_id` of the card `box`, as the apps read it; None when
        there is no such row (any more)."""
        now = now or datetime.now()
        if box == WATCH:
            return self._watch_document(row_id, now)
        if box == BANK:
            reading = self.bank()
        elif box in STORES:
            reading = self.docs(STORES[box])
        else:
            return None
        row = reading.row(row_id)
        if row is None:
            info(f"Memory view: no row '{row_id}' in the {box} (gone since the cards were read?)")
            return None
        # The row's own heading is the title: the text starts under it.
        titled = row.kind != ROW_NOTES and any(heading.line == row.start for heading in reading.document.headings)
        blocks = [block for block in reading.document.blocks if row.start <= block.line < row.until
                  and block.kind != MarkdownBlocks.BAND_KIND and not (titled and block.line == row.start)]
        entries = sum(1 for block in blocks if block.kind in (MarkdownBlocks.BULLET_KIND, MarkdownBlocks.NUMBERED_KIND))
        detail = ([row.within] if row.within else []) + [f"{amount(row.size)} chars"]
        if box in STORES:
            words, state = used_words(STORES[box].last_used().get(row.name), now)
            detail.append("never loaded" if state == USED_NEVER else f"loaded {words} ago" if words != "now" else "loaded just now")
            text = reading.files.get(row.id, "")
        else:
            if entries:
                detail.append(counted(entries, "entry", "entries"))
            text = "".join(reading.lines[row.start:row.until])
        trace(f"Memory view: the {box} row '{row_id}' as {len(blocks)} block(s)")
        return {"title": row.name, "detail": " · ".join(detail), "accent": row.accent, "kind": row.kind, "state": "",
                "facts": [], "blocks": wire_blocks(blocks), "text": text.strip() + "\n"}

    def _watch_document(self, row_id: str, now: datetime) -> Optional[dict]:
        entry = self._watch_entry(row_id, now)
        if entry is None:
            info(f"Memory view: no watch item '{row_id}' (closed since the cards were read?)")
            return None
        blocks = self.note(entry.item).blocks
        trace(f"Memory view: the watch item '{row_id}' as {len(blocks)} block(s)")
        return {"title": entry.item.name, "detail": entry.kind.label, "accent": 0, "kind": ROW_SECTION,
                "state": entry.kind.state, "facts": [asdict(f) for f in item_facts(entry, now)],
                "blocks": wire_blocks(blocks), "text": entry.item.note.strip() + "\n"}

    def _watch_entry(self, row_id: str, now: datetime) -> Optional[Entry]:
        taken: set = set()
        return next((entry for entry in self.entries(now)
                     if _unique(WatchList.slug(entry.item.name), taken) == row_id), None)

    def named(self, box: str, row_id: str, now: datetime = None) -> Optional[Tuple[str, str, str]]:
        """The row `row_id` of the card `box` as (its name, its kind — a `ROW_*` —, the section a
        part is in), as the cards have them; None when there is no such row (any more)."""
        if box == WATCH:
            entry = self._watch_entry(row_id, now or datetime.now())
            return (entry.item.name, ROW_SECTION, "") if entry else None
        if box not in STORES and box != BANK:
            return None
        row = (self.bank() if box == BANK else self.docs(STORES[box])).row(row_id)
        return (row.name, row.kind, row.within) if row else None


def _unique(wanted: str, taken: set) -> str:
    """`wanted` as an id nothing in `taken` has yet: a second one gets "-2"."""
    wanted = wanted or "entry"
    row_id, n = wanted, 1
    while row_id in taken:
        n += 1
        row_id = f"{wanted}-{n}"
    taken.add(row_id)
    return row_id


def _bank_rows(document: MarkdownBlocks.Document) -> List[Row]:
    """The bank's rows: what stands above its first section when that is more than a title,
    its sections — each with its parts —, and the notes taken since the last curation."""
    sections = [heading for heading in document.headings if heading.depth == 0]
    first = sections[0].line if sections else len(document.lines)
    taken = {ROW_NOTES, ROW_TOP}
    rows = []
    above = [block for block in document.blocks if block.line < first]
    if any(block.kind not in (MarkdownBlocks.HEADING_KIND, MarkdownBlocks.BLANK, MarkdownBlocks.BAND_KIND) for block in above):
        title = next((heading.title for heading in document.headings if heading.line < first), BANK_TOP)
        rows.append(Row(ROW_TOP, title, sum(len(line) for line in document.lines[:first]), 0, ROW_TOP, 0, first))
    for heading in sections:
        if heading.level == 0:
            # The band's section runs to the end: a heading a note is written with is part of the notes.
            rows.append(Row(ROW_NOTES, heading.title, heading.size, MarkdownBlocks.BAND, ROW_NOTES, heading.line, heading.until))
            break
        else:
            row_id = _unique(slug(heading.title), taken)
            # A part's id is under its section's: two sections may each have a part of one name.
            parts = tuple(Row(_unique(f"{row_id}.{slug(part.title) or ROW_PART}", taken), part.title, part.size, part.accent,
                              ROW_PART, part.line, part.until, within=heading.title)
                          for part in document.headings
                          if part.depth == PART_DEPTH and heading.line < part.line < heading.until)
            rows.append(Row(row_id, heading.title, heading.size, heading.accent, ROW_SECTION, heading.line, heading.until, parts))
    return rows


def _text_row(row: Row, reading: Reading) -> dict:
    """A row as the apps read it. Every share is of the largest row, a part's too, so a part's
    bar reads against its section's: a part of half the section is half as long."""
    largest = max((other.size for other in reading.rows), default=0) or 1
    return {"id": row.id, "name": row.name, "size": amount(row.size), "share": row.size / largest, "accent": row.accent,
            "kind": row.kind, "parts": [_text_row(part, reading) for part in row.parts]}


def _card(reading: Reading, facts: List[Fact], detail: List[str], empty: str, rows: List[dict]) -> dict:
    return {"size": kilobytes(0 if reading.missing else reading.stats.chars), "detail": " · ".join(detail),
            "facts": [asdict(f) for f in facts], "rows": rows, "empty": empty}
