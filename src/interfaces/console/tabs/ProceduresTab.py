from datetime import datetime
from typing import Dict, List, Tuple

from .MemoryTab import STATE_COLORS, MemoryTab, tile
from assistant.MemoryView import DOCS_TOP_LEVEL, Reading, used_facts, used_words
from assistant.Procedures import Procedures
from interfaces.console.framework.TUIScreen import TUIScreen, Color
from interfaces.console.widgets.Board import SummaryTile


class ProceduresTab(MemoryTab):
    """Every procedure in full, each under its name. The outline's Used column and the Last
    used and Unused tiles say when each one was last read or written (`MemoryDocs.last_used`)."""

    TITLE = "Procedures"
    SECTIONS_LABEL = "Procedures"
    TOP_LEVEL = DOCS_TOP_LEVEL
    DOCS = Procedures
    COLUMN = "Used"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._used: Dict[str, datetime] = {}

    def draw(self, screen: TUIScreen, frame: int):
        self._used = self.DOCS.last_used()
        super().draw(screen, frame)

    def _reading(self) -> Reading:
        return self.view.docs(self.DOCS)

    def _column_cell(self, section: str) -> Tuple[str, Color]:
        words, state = used_words(self._used.get(section), self.now())
        return words, STATE_COLORS[state]

    def _live_tiles(self) -> List[SummaryTile]:
        return [tile(fact) for fact in used_facts(self.DOCS, self.DOCS.names(), self._used, self.now())]
