from typing import List, Optional

from .MemoryTab import MemoryTab, tile
from assistant import MemoryFile
from assistant.MemoryView import Reading, curation_fact, notes_fact
from common.vault.Redactor import Redactor
from interfaces.console.widgets.Board import SummaryTile


class BankTab(MemoryTab):
    """The memory bank — people, preferences, contacts, rules — as a document in tiles: when it
    was last curated and what was noted since (shown under a band of its own, the way the
    prompt carries it), with ←→ browsing what each nightly curation made of it."""

    HAS_HISTORY = True
    TITLE = "Memory bank"

    def __init__(self, redactor: Optional[Redactor] = None):
        super().__init__(redactor)
        self.memory_file_path = MemoryFile.MEMORY_FILE

    def _reading(self) -> Reading:
        return self.view.bank(self.memory_file_path)

    def _live_tiles(self) -> List[SummaryTile]:
        return [tile(curation_fact(self._last_snapshot(), len(self._snapshot_dates), self.now())),
                tile(notes_fact(self._notes))]
