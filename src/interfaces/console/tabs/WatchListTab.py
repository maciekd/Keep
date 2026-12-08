from datetime import datetime
from typing import Dict, List, Optional, Tuple

from .MemoryTab import STATE_COLORS, MemoryTab, tile
from .ScrollableTabView import draw_scrollbar
from .TabView import SUB_CONTENT_TOP, TabView
from assistant import FirstRun, WatchList
from assistant.MemoryView import (QUIET, Entry, MemoryView, due_words, item_facts, last_check_words, next_check_words,
                                  watch_facts)
from common.vault.Redactor import Redactor
from interfaces.console import Theme
from interfaces.console.framework.TUIScreen import TUIScreen, Color
from interfaces.console.framework.TextWidth import display_width
from interfaces.console.widgets import Board, Markdown, Tile
from interfaces.console.widgets.Board import Fact, Meter, Table
from interfaces.console.widgets.SecretMarks import mark_masks


def kind_color(entry: Entry) -> Color:
    return STATE_COLORS[entry.kind.state]


def check_color(entry: Entry) -> Color:
    """Where the item's cadence is: green on schedule, yellow a check due, red one missed."""
    return STATE_COLORS[entry.check_state]


class WatchListTab(TabView):
    """The open watch items as `assistant/MemoryView` reads and words them — for this tab and
    the app's alike — as a board in the Dashboard's tiles: four summary tiles (the size of
    the notes, the next check, the last one, how many are watched), a table sorted most urgent
    first — a state dot, a meter filling towards the next check, the last check, the cadence
    and the due date — and the selected item in full beside it (under it on a narrow screen),
    its note laid out by `widgets/Markdown`.
    Red is a passed due date or a missed check, yellow a check that is due, orange an item
    nobody has updated for long, green one on schedule, blue one that only waits for its date.
    Vaulted values are masked as in the other Memory tabs."""

    STACKED_DETAIL_MIN_H = Tile.CARD_CHROME + 5
    NAME_MIN_W = 16
    NAME_MAX_W = 40
    METER_W = 10
    METER_GROW = 20
    NEXT_TEXT_W = 12            # "23h 59m late", the longest a span gets
    # The table's columns after the name, and the order they go in on a narrow tile.
    COLUMNS = (("status", "Status", 10), ("next", "Next check", METER_W + 1 + NEXT_TEXT_W), ("last", "Last check", 11),
               ("every", "Every", 8), ("due", "Due", 17))
    DROP_ORDER = ("every", "last", "status", "due")

    def __init__(self, redactor: Optional[Redactor] = None):
        self._redactor = redactor  # None: the process's view, over the Vault singleton, resolved on first draw
        self._view: Optional[MemoryView] = None
        self._cards: List[Tile.Card] = []
        self._items: List[WatchList.Item] = []
        self._notes: Dict[Tuple[str, int], Markdown.Document] = {}   # (item, width) -> its note laid out
        self._order: List[str] = []
        self._selected: Optional[str] = None
        self._top = 0
        self._note_scroll = 0
        self._note_room = 1

    @property
    def name(self) -> str:
        return "Watch list"

    @property
    def view(self) -> MemoryView:
        if self._view is None:
            self._view = MemoryView(self._redactor) if self._redactor is not None else MemoryView.shared()
        return self._view

    @property
    def redactor(self) -> Redactor:
        return self.view.redactor

    @staticmethod
    def now() -> datetime:
        return datetime.now()

    def handle_input(self, key: str) -> bool:
        if key in ('up', 'down') and self._order:
            index = self._order.index(self._selected) if self._selected in self._order else 0
            index = max(0, min(len(self._order) - 1, index + (1 if key == 'down' else -1)))
            if self._order[index] != self._selected:
                self._selected = self._order[index]
                self._note_scroll = 0
            return True
        if key in ('pageup', 'pagedown'):
            self._note_scroll = max(0, self._note_scroll + (self._note_room if key == 'pagedown' else -self._note_room))
            return True
        return False

    def draw(self, screen: TUIScreen, frame: int):
        self._cards = []
        now = self.now()
        items = self.view.watch()
        if items is not self._items:    # the view hands out the same items until a file or the vault changes
            self._items, self._notes = items, {}
        entries = self.view.entries(now)
        self._order = [entry.item.name for entry in entries]

        y = SUB_CONTENT_TOP
        if FirstRun.curation_progress() is not None:
            MemoryTab._draw_first_curation_notice(screen, y)
            y += MemoryTab.NOTICE_ROWS + 1
        available = screen.width - Board.LEFT - Board.RIGHT_MARGIN
        Board.draw_summary(screen, self._cards, y, available, [tile(fact) for fact in watch_facts(entries, now)])
        y += Board.SUMMARY_H + 1

        height = screen.height - 1 - y      # the last row is the key hints'
        if not entries:
            Board.draw_notice(screen, self._cards, Board.LEFT, y, available, height, "Watch list", WatchList.EMPTY)
        else:
            if self._selected not in self._order:
                self._selected, self._note_scroll = self._order[0], 0
            index = self._order.index(self._selected)
            if screen.width >= Board.SIDE_BY_SIDE_MIN:
                table_w, detail_w = Board.split(available)
                self._draw_table(screen, Board.LEFT, y, table_w, height, entries, index)
                self._draw_detail(screen, Board.LEFT + table_w + Board.GAP, y, detail_w, height, entries[index], now)
            else:
                # The table's row already carries the selected item's facts: the tile under it is for the note.
                table_h = min(len(entries) + Tile.CARD_CHROME + 1,
                              max(Tile.CARD_CHROME + 3, height - 1 - self.STACKED_DETAIL_MIN_H))
                self._draw_table(screen, Board.LEFT, y, available, table_h, entries, index)
                self._draw_detail(screen, Board.LEFT, y + table_h + 1, available, height - table_h - 1, entries[index], now,
                                  compact=True)
        Tile.tint_cards(screen, self._cards)
        Board.draw_hints(screen, "↑↓ select  PgUp/PgDn scroll the note")

    # --- The table ---

    @classmethod
    def _layout(cls, entries: List[Entry], inner_w: int) -> Tuple[int, int, List[Tuple[str, str, int]]]:
        """(name width, meter width, the columns shown): columns go in `DROP_ORDER` until the
        name has room, and room the longest name does not need lengthens the meter."""
        columns = list(cls.COLUMNS)

        def name_width() -> int:
            return inner_w - 2 - sum(width + 2 for _, _, width in columns)

        for key in cls.DROP_ORDER:
            if name_width() >= cls.NAME_MIN_W:
                break
            columns = [column for column in columns if column[0] != key]
        name_w, meter_w = max(4, name_width()), cls.METER_W
        if any(key == "next" for key, _, _ in columns):
            wanted = min(cls.NAME_MAX_W, max(display_width(entry.item.name) for entry in entries))
            grow = min(cls.METER_GROW, max(0, name_w - wanted))
            name_w, meter_w = name_w - grow, meter_w + grow
            columns = [(key, title, width + grow if key == "next" else width) for key, title, width in columns]
        return name_w, meter_w, columns

    def _draw_table(self, screen: TUIScreen, x: int, y: int, width: int, height: int,
                    entries: List[Entry], selected: int):
        count = len(entries)
        name_w, meter_w, columns = self._layout(entries, width - 4)
        now = self.now()
        rows = []
        for i, entry in enumerate(entries):
            chosen = i == selected
            cells: List[Board.Cell] = [(entry.item.name, Theme.COLOR_BRIGHT if chosen else Theme.COLOR_TEXT, chosen)]
            for key, _, _ in columns:
                cells.append(self._next_check_cell(entry, now, meter_w) if key == "next" else self._cell(key, entry, now))
            rows.append((kind_color(entry), cells))
        table = Table("Watch list", [("Item", name_w)] + [(title, column_w) for _, title, column_w in columns],
                      rows, WatchList.EMPTY, "1 item" if count == 1 else f"{count} items")
        self._top = Board.draw_table(screen, self._cards, x, y, width, height, table, self._top, selected)

    @staticmethod
    def _next_check_text(entry: Entry, now: datetime) -> Tuple[str, Color]:
        text, state = next_check_words(entry, now)
        return (text, STATE_COLORS[state]) if text else ("–", Theme.COLOR_FAINT)

    @classmethod
    def _next_check_cell(cls, entry: Entry, now: datetime, meter_w: int) -> Board.Cell:
        """The cadence as a meter that fills from the last check to the next, and the time left."""
        text, color = cls._next_check_text(entry, now)
        if entry.fraction is None:
            return text, color
        return Meter(entry.fraction, check_color(entry), meter_w, text, color, entry.fraction >= 1)

    @staticmethod
    def _cell(key: str, entry: Entry, now: datetime) -> Tuple[str, Color]:
        if key == "status":
            return entry.kind.label, kind_color(entry)
        if key == "last":
            text, state = last_check_words(entry, now)
        elif key == "every":
            text, state = entry.item.every, QUIET
        else:
            text, state = due_words(entry, now)
        return (text, STATE_COLORS[state]) if text else ("–", Theme.COLOR_FAINT)

    # --- The selected item ---

    @staticmethod
    def _facts(entry: Entry, now: datetime) -> List[Fact]:
        """The rows of the selected item; the check meter sits under its "Next check" row."""
        facts = []
        for known in item_facts(entry, now):
            facts.append(Fact(known.label, known.value, STATE_COLORS[known.state]) if known.value
                         else Fact(known.label, "–", Theme.COLOR_FAINT))
            if known.progress is not None:
                facts.append(Fact("", "", check_color(entry), meter=known.progress))
        return facts

    def _note(self, item: WatchList.Item, width: int) -> Markdown.Document:
        """The item's note laid out `width` cells wide, kept until the items are re-read."""
        key = (item.name, width)
        if key not in self._notes:
            self._notes[key] = Markdown.layout(item.note.splitlines(), width)
        return self._notes[key]

    def _draw_detail(self, screen: TUIScreen, x: int, y: int, width: int, height: int, entry: Entry, now: datetime,
                     compact: bool = False):
        """The selected item: its facts, then its note; `compact` keeps only the first fact, why it has its state."""
        if height < Tile.CARD_CHROME + 1:
            return
        Tile.draw_card(screen, self._cards, x, y, width, height, entry.item.name, entry.kind.label, kind_color(entry))
        inner_w = width - 4
        facts = self._facts(entry, now)[:1 if compact else None]
        row = Board.draw_facts(screen, x, y, width, height, facts) + 1
        bottom = y + height - 2
        rows = self._note(entry.item, inner_w).rows
        room = bottom - row + 1
        if room <= 0 or not rows:
            return
        self._note_room = room
        self._note_scroll = max(0, min(self._note_scroll, len(rows) - room))
        mark = self.redactor.active
        for i, note_row in enumerate(rows[self._note_scroll:self._note_scroll + room]):
            Markdown.draw_row(screen, x + 2, row + i, inner_w, note_row)
            if mark:
                mark_masks(screen, self.redactor, x + 2, row + i, inner_w)
        draw_scrollbar(screen, x + width - 1, row, len(rows), room, len(rows) - room - self._note_scroll)
        screen.reset_color()
