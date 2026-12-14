"""The long-term memory's size per day, read once for every screen that charts it.

The console's Dashboard tab and the app's Memory tab (`GET /app/memory`, its `growth`) draw
the same stack: the bank, and on it the procedures, the memos and the watch list. A past day
is what that night's curation log says in its header (`common/MemorySizes`) — the bank's size
in every log, the folders' since the curator records them, so an older day has the bank alone.
Today is the memory as it stands. A size is KB of the text as it is on disk: a count, never
the text, so nothing here is masked.
"""
import re
import threading
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from assistant import MemoryFile, WatchList
from assistant.Memos import Memos
from assistant.Procedures import Procedures
from common import Axis, MemorySizes
from common.logging import fine, trace
from common.Paths import MEMORY_LOG_DIR

# The parts as the chart stacks them, the base first, and what a legend calls each.
LAYERS = ((MemorySizes.BANK, "bank"), ("procedures", "procedures"), ("memos", "memos"), ("watchlist", "watch list"))

LOG_DIR = MEMORY_LOG_DIR
FILENAME_RE = re.compile(r"^(\d{8})_\d{6}_[0-9a-f]+_memory\.md$")
NEW_SIZE_RE = re.compile(r"^- New size: (\d+) chars\s*$", re.MULTILINE)
HEADER_READ_BYTES = 2048

MIN_CEILING_KB = 10.0
CEILING_STEPS = (1, 2, 2.5, 5, 10)      # 2.5 too: its axis is labelled at the half, which stays readable

Sizes = Dict[str, float]                # a day's reading: KB per part


@dataclass(frozen=True)
class Layer:
    key: str                            # the part, one of `MemorySizes.PARTS`
    name: str
    sizes: List[Optional[float]]        # KB a day, aligned with the days; None where the part was not recorded


@dataclass(frozen=True)
class Growth:
    days: List[date]                    # oldest first, today last while there is a bank
    layers: List[Layer]                 # the stack, the base first; a part never recorded is left out
    totals: List[float]                 # the whole memory a day, KB
    ceiling: float                      # the top of the axis, KB
    words: int                          # the live bank's

    @property
    def total(self) -> str:
        """The whole memory as it stands: "153 KB"; empty with no day to show."""
        return f"{self.totals[-1]:.0f} KB" if self.totals else ""

    def latest(self, key: str) -> float:
        """The newest size of the part `key`, 0 for one without a reading."""
        return next((layer.sizes[-1] or 0.0 for layer in self.layers if layer.key == key and layer.sizes), 0.0)

    def wire(self) -> dict:
        """The chart as the apps read it; the fields are a contract with them
        (`docs/plans/APP_MEMORY_PLAN.md`)."""
        return {"total": self.total, "ceiling": self.ceiling, "days": [day.isoformat() for day in self.days],
                "layers": [{"key": layer.key, "name": layer.name,
                            "sizes": [None if size is None else round(size, 1) for size in layer.sizes]}
                           for layer in self.layers]}


EMPTY = Growth([], [], [], MIN_CEILING_KB, 0)

_lock = threading.Lock()
_kept: Tuple[Optional[tuple], Dict[date, Sizes]] = (None, {})


def folders() -> Dict[str, Path]:
    """Where each folder of the memory is — what the curator measures for a log's header too."""
    return {"procedures": Procedures.DIR, "memos": Memos.DIR, "watchlist": WatchList.WATCHLIST_DIR}


def read(today: date = None) -> Growth:
    """The memory's size over the nights on record and as it stands today."""
    per_day = dict(history())
    bank = _bank_text()
    if bank is not None:
        per_day[today or date.today()] = live(bank)
    days = sorted(per_day)
    readings = [per_day[day] for day in days]
    layers = [Layer(key, name, [sizes.get(key) for sizes in readings]) for key, name in LAYERS]
    totals = [sum(sizes.values()) for sizes in readings]
    peak = max(totals, default=0.0)
    ceiling = Axis.nice_ceil(peak, CEILING_STEPS) if peak > MIN_CEILING_KB else MIN_CEILING_KB
    return Growth(days, [layer for layer in layers if any(size is not None for size in layer.sizes)], totals, ceiling,
                  count_words(bank))


def history(log_dir: Path = None) -> Dict[date, Sizes]:
    """Each night on record with the sizes its log holds, the largest where a night has several
    logs. Kept until the folder's logs change: a screen asks every few seconds."""
    global _kept
    log_dir = log_dir or LOG_DIR
    try:
        names = sorted(entry.name for entry in log_dir.iterdir() if FILENAME_RE.match(entry.name))
    except OSError as e:
        fine(f"Memory growth: no curation logs to read in {log_dir}: {e}")
        names = []
    version = (log_dir, tuple(names))
    with _lock:
        if _kept[0] != version:
            _kept = (version, _read_logs(log_dir, names))
        return _kept[1]


def _read_logs(log_dir: Path, names: List[str]) -> Dict[date, Sizes]:
    per_day: Dict[date, Sizes] = {}
    skipped = 0
    for name in names:
        try:
            day = datetime.strptime(FILENAME_RE.match(name).group(1), "%Y%m%d").date()
            with (log_dir / name).open("r", encoding="utf-8", errors="replace") as f:
                header = f.read(HEADER_READ_BYTES)
        except (ValueError, OSError) as e:
            skipped += 1
            trace(f"Memory growth: skipping {name}: {e}")
            continue
        size = NEW_SIZE_RE.search(header)
        if not size:
            skipped += 1
            trace(f"Memory growth: no 'New size' header in {name}")
            continue
        sizes = per_day.setdefault(day, {})
        for part, chars in {MemorySizes.BANK: int(size.group(1)), **MemorySizes.parse(header)}.items():
            sizes[part] = max(sizes.get(part, 0.0), chars / 1024.0)
    trace(f"Memory growth: {len(per_day)} night(s) of sizes read from {len(names)} curation log(s), {skipped} skipped")
    return per_day


def live(bank: str) -> Sizes:
    """The memory as it stands: the bank's text and the folders beside it."""
    return {MemorySizes.BANK: len(bank) / 1024.0,
            **{part: MemorySizes.folder_chars(folder) / 1024.0 for part, folder in folders().items()}}


def count_words(text: Optional[str]) -> int:
    """The words of a text; markdown markers (`#`, `-`, `---`) are not words."""
    return sum(1 for token in (text or "").split() if any(c.isalnum() for c in token))


def _bank_text() -> Optional[str]:
    try:
        return Path(MemoryFile.MEMORY_FILE).read_text(encoding="utf-8", errors="replace")
    except OSError as e:
        fine(f"Memory growth: no bank to measure at {MemoryFile.MEMORY_FILE}: {e}")
        return None
