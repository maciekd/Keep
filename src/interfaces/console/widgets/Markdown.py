"""Markdown laid out as rows of styled glyphs, for a tile that wants a document rather than its source.

The reading is `common/MarkdownBlocks` — which line is a heading, where bold starts, which
sections divide the document; this module wraps what it read to a width and gives it colours.

No marker survives: a heading is drawn by weight, colour and a rule under it, never with its
`#`; `**bold**`, `*italic*`, `` `code` ``, `~~struck~~` and `[links](…)` lose their marks; a
bullet becomes a dot with a hanging indent, a quote a bar, a fence a plate, a table aligned
columns. Every source line is wrapped to the width it is given.

The sections the document is divided into — its shallowest heading level that occurs more
than once — each take an accent from the palette in turn; their bullets, bars and sub-headings
carry it, so a screenful shows where one section ends and the next begins. `Document.headings`
is the outline, with the row each heading landed on.

A glyph remembers where in its source line it came from, so a caller can light a character
range of the source (an inline diff) on the laid-out rows.
"""
from dataclasses import dataclass
from typing import Callable, Dict, FrozenSet, List, NamedTuple, Optional, Tuple

from common import MarkdownBlocks
from common.MarkdownBlocks import BULLET, NUMBERED, Span     # the line kinds a caller counts by
from interfaces.console import Theme
from interfaces.console.framework.TUIScreen import Color, TUIScreen
from interfaces.console.framework.TextWidth import char_width, chunks, normalize

# Yellow is the band's, orange a vaulted value's, red and green a diff's.
ACCENTS = (Theme.COLOR_CYAN, Theme.COLOR_PURPLE, Theme.COLOR_TEAL, Theme.COLOR_PINK, Theme.COLOR_BLUE)

COLOR_NORMAL = Theme.COLOR_TEXT
COLOR_BOLD = Theme.COLOR_BRIGHT
COLOR_CODE = Theme.COLOR_TEAL          # teal, so a backticked name never reads as a vaulted value
COLOR_CODE_BLOCK = Theme.mix(Theme.COLOR_LABEL, Theme.COLOR_YELLOW, 0.45)
COLOR_CODE_BG = Theme.COLOR_TITLE_BG
COLOR_LINK = Theme.COLOR_CYAN
COLOR_QUOTE = Theme.COLOR_LABEL
COLOR_STRUCK = Theme.COLOR_DIM
COLOR_RULE = Theme.COLOR_GRID
COLOR_BAND = Theme.COLOR_YELLOW
COLOR_BAND_BG = Theme.COLOR_YELLOW_DIM

BULLETS = "•◦·"
RULE_CHAR = "━"
RULE_FADE = 0.6             # the share of the width over which a heading's rule fades out
MIN_TEXT_W = 8
MIN_COLUMN_W = 6


class Ink(NamedTuple):
    """How a glyph is drawn."""
    color: Color
    bold: bool = False
    italic: bool = False
    underline: bool = False
    href: Optional[str] = None


class Glyph(NamedTuple):
    char: str
    ink: Ink
    src: int        # the character's index in its source line; -1 for what the layout added


class Row(NamedTuple):
    glyphs: List[Glyph]
    line: int                       # the source line it renders; -1 for spacing and bands
    fill: Optional[Color] = None    # a background across the whole width

    @property
    def blank(self) -> bool:
        return not self.glyphs and self.fill is None


@dataclass
class Heading:
    title: str
    level: int      # the markdown level; 0 for a band
    depth: int      # 0 for the sections the document is divided into, 1 for their parts; negative above them
    row: int
    line: int
    accent: Color
    until: int = 0  # the line its section ends before
    size: int = 0   # the section's characters


class Document(NamedTuple):
    rows: List[Row]
    headings: List[Heading]


NORMAL = Ink(COLOR_NORMAL)


def plain(text: str, ink: Ink) -> List[Glyph]:
    return [Glyph(ch, ink, -1) for ch in text]


def cells(glyphs: List[Glyph]) -> int:
    return sum(char_width(glyph.char) for glyph in glyphs)


def text_of(glyphs: List[Glyph]) -> str:
    return "".join(glyph.char for glyph in glyphs)


def accent_color(accent: int) -> Color:
    """The colour of the section with this index; the band's under a band."""
    return COLOR_BAND if accent == MarkdownBlocks.BAND else ACCENTS[accent % len(ACCENTS)]


def glyphs(spans: List[Span], base: Ink = NORMAL, key: Optional[Ink] = None) -> List[Glyph]:
    """`spans` as glyphs, each in the ink its marks make of `base`; a bullet's label in `key`."""
    out: List[Glyph] = []
    for span in spans:
        if span.code:
            ink = base._replace(color=COLOR_CODE, bold=False)
        elif span.key and key is not None:
            ink = key
        else:
            color = COLOR_STRUCK if span.struck else COLOR_BOLD if span.bold and not base.bold else base.color
            ink = base._replace(color=color, bold=base.bold or span.bold, italic=base.italic or span.italic)
            if span.href:
                ink = ink._replace(color=COLOR_LINK, underline=True, href=span.href)
        out.extend(Glyph(ch, ink, span.start + k) for k, ch in enumerate(span.text))
    return out


def inline(text: str, base: Ink = NORMAL, offset: int = 0) -> List[Glyph]:
    """`text` without its inline marks, each glyph in the ink its marks gave it. `offset` is
    where `text` starts in its source line."""
    return glyphs(MarkdownBlocks.inline(text, offset), base)


def wrap(glyphs: List[Glyph], width: int) -> List[List[Glyph]]:
    """`glyphs` broken into rows of at most `width` cells, at spaces where there is one; a
    word longer than a row is cut."""
    width = max(1, width)
    rows: List[List[Glyph]] = []
    line: List[Glyph] = []
    used, space = 0, -1
    for glyph in glyphs:
        w = char_width(glyph.char)
        if glyph.char == " " and (used + w > width or (rows and not line)):
            if line:
                rows.append(line)
                line, used, space = [], 0, -1
            continue
        while line and used + w > width:
            if space >= 0:
                head, line = line[:space], line[space + 1:]
            else:
                head, line = line, []
            rows.append(head)
            used, space = cells(line), -1
        if glyph.char == " ":
            space = len(line)
        line.append(glyph)
        used += w
    rows.append(line)
    return rows


def _clip(glyphs: List[Glyph], width: int) -> List[Glyph]:
    """`glyphs` cut or padded to exactly `width` cells, an ellipsis where it was cut."""
    if cells(glyphs) > width:
        kept: List[Glyph] = []
        used = 0
        for glyph in glyphs:
            if used + char_width(glyph.char) > width - 1:
                break
            kept.append(glyph)
            used += char_width(glyph.char)
        glyphs = kept + [Glyph("…", Ink(Theme.COLOR_DIM), -1)]
    return glyphs + plain(" " * (width - cells(glyphs)), NORMAL)


class _Layout:
    """The blocks `MarkdownBlocks.parse` read, wrapped to a width."""

    def __init__(self, document: MarkdownBlocks.Document, width: int):
        self.document = document
        self.width = max(MIN_TEXT_W, width)
        self.rows: List[Row] = []
        self.headings: List[Heading] = []
        self.outline = iter(document.headings)
        self.after_heading = False
        self.widths: Dict[int, List[int]] = {}      # a table's column widths, by the line it starts at

    def emit(self, glyphs: List[Glyph], line: int, fill: Optional[Color] = None):
        self.rows.append(Row(glyphs, line, fill))

    def space(self):
        if self.rows and not self.rows[-1].blank:
            self.emit([], -1)

    def block(self, line: int, lead: List[Glyph], body: List[Glyph]):
        """`body` wrapped beside `lead`, the rows after the first indented to match."""
        indent = cells(lead)
        for k, piece in enumerate(wrap(body, max(MIN_TEXT_W, self.width - indent))):
            self.emit((lead if k == 0 else plain(" " * indent, NORMAL)) + piece, line)

    def run(self) -> Document:
        for block in self.document.blocks:
            kind = block.kind
            if kind == MarkdownBlocks.BAND_KIND:
                self.band(block)
            elif kind == MarkdownBlocks.CODE:
                self.code_line(block)
            elif kind == MarkdownBlocks.BLANK:
                if not self.after_heading:
                    self.space()
            elif kind == MarkdownBlocks.HEADING_KIND:
                self.heading(block)
            else:
                self.after_heading = False
                self.line(block)
        return Document(self.rows, self.headings)

    def _outlined(self, row: int, accent: Color):
        """The heading the reader listed for the block being laid out, with the row it landed on."""
        read = next(self.outline)
        self.headings.append(Heading(read.title, read.level, read.depth, row, read.line, accent, read.until, read.size))

    def line(self, block: MarkdownBlocks.Block):
        i, kind = block.line, block.kind
        accent = accent_color(block.accent)
        indent = plain(" " * block.indent, NORMAL)
        if kind == MarkdownBlocks.RULE_KIND:
            self.emit(plain("─" * self.width, Ink(COLOR_RULE)), i)
        elif kind == MarkdownBlocks.TABLE:
            self.table_row(block)
        elif kind == MarkdownBlocks.BULLET_KIND:
            mark, mark_ink = BULLETS[min(len(BULLETS) - 1, block.indent // 2)], Ink(accent, bold=True)
            if block.task:
                done = block.task == MarkdownBlocks.TASK_DONE
                mark, mark_ink = ("✓", Ink(Theme.COLOR_GREEN, bold=True)) if done else ("○", Ink(Theme.COLOR_DIM))
            key_ink = Ink(Theme.mix(COLOR_BOLD, accent, 0.45))
            self.block(i, indent + plain(mark + " ", mark_ink), glyphs(block.spans, NORMAL, key_ink))
        elif kind == MarkdownBlocks.NUMBERED_KIND:
            self.block(i, indent + plain(block.marker + " ", Ink(accent, bold=True)), glyphs(block.spans))
        elif kind == MarkdownBlocks.QUOTE_KIND:
            lead = plain("▎ ", Ink(Theme.mix(Theme.COLOR_PANEL_BG, accent, 0.6)))
            self.block(i, lead, glyphs(block.spans, Ink(COLOR_QUOTE, italic=True)))
        else:
            self.block(i, indent, glyphs(block.spans))

    def heading(self, block: MarkdownBlocks.Block):
        i, depth = block.line, block.depth
        accent = accent_color(block.accent)
        if not self.after_heading:      # a part's heading sits right under its section's rule
            self.space()
        row = len(self.rows)
        if depth <= 0:
            color = accent if depth == 0 else COLOR_BOLD
            for piece in wrap(glyphs(block.spans, Ink(color, bold=True)), self.width):
                self.emit(piece, i)
            fade = max(1.0, self.width * RULE_FADE)
            self.emit([Glyph(RULE_CHAR, Ink(Theme.mix(color, COLOR_RULE, k / fade)), -1) for k in range(self.width)], i)
        elif depth == 1:
            self.block(i, plain("▌ ", Ink(accent)), glyphs(block.spans, Ink(COLOR_BOLD, bold=True)))
        elif depth == 2:
            self.block(i, [], glyphs(block.spans, Ink(Theme.mix(COLOR_NORMAL, accent, 0.6), bold=True)))
        else:
            self.block(i, [], glyphs(block.spans, Ink(Theme.COLOR_TITLE, bold=True, italic=True)))
        self.after_heading = True
        if not block.ghost:
            self._outlined(row, accent if depth >= 0 else COLOR_BOLD)

    def band(self, block: MarkdownBlocks.Block):
        """A titled strip across the document, opening a part of it that is not a section of its own making."""
        self.space()
        self._outlined(len(self.rows), COLOR_BAND)
        strip = plain(" " + block.title, Ink(COLOR_BAND, bold=True))
        if block.detail:
            strip += plain(" · " + block.detail, Ink(Theme.mix(COLOR_BAND_BG, COLOR_BAND, 0.7)))
        self.emit(strip, -1, COLOR_BAND_BG)
        self.after_heading = True

    def code_line(self, block: MarkdownBlocks.Block):
        ink = Ink(COLOR_CODE_BLOCK)
        at = 0
        for piece in chunks(MarkdownBlocks.text_of(block.spans), max(MIN_TEXT_W, self.width - 2)):
            self.emit(plain(" ", ink) + [Glyph(ch, ink, at + k) for k, ch in enumerate(piece)], block.line, COLOR_CODE_BG)
            at += len(piece)
        self.after_heading = False

    def _widths(self, table: int) -> List[int]:
        """The column widths of the table that starts at line `table`: each as wide as its
        widest cell, the widest cut until the row fits."""
        if table not in self.widths:
            rows = [block for block in self.document.blocks if block.table == table]
            widths = [0] * max(len(row.cells) for row in rows)
            for row in rows:
                if not row.rule:
                    for column, spans in enumerate(row.cells):
                        widths[column] = max(widths[column], cells(glyphs(spans)))
            while sum(widths) + 3 * (len(widths) - 1) > self.width and max(widths) > MIN_COLUMN_W:
                widths[widths.index(max(widths))] -= 1
            self.widths[table] = widths
        return self.widths[table]

    def table_row(self, block: MarkdownBlocks.Block):
        widths = self._widths(block.table)
        grid = Ink(COLOR_RULE)
        if block.rule:
            self.emit(plain("─┼─".join("─" * width for width in widths), grid), block.line)
            return
        ink = Ink(Theme.COLOR_TITLE, bold=True) if block.header else NORMAL
        row: List[Glyph] = []
        for column, width in enumerate(widths):
            if column:
                row += plain(" │ ", grid)
            row += _clip(glyphs(block.cells[column], ink) if column < len(block.cells) else [], width)
        self.emit(row, block.line)


def layout(lines: List[str], width: int, removed: FrozenSet[int] = frozenset(),
           bands: Optional[Dict[int, Tuple[str, str]]] = None, top: Optional[int] = None) -> Document:
    """`lines` of markdown as rows `width` cells wide. `removed` are the lines a diff shows
    that the document no longer has: drawn, but no part of its structure. `bands` puts a
    titled strip before a line: its index → (title, the detail after it). `top` names the
    heading level that divides the document, for a caller that knows it."""
    read = MarkdownBlocks.parse([normalize(line) for line in lines], bands, removed, top)
    return _Layout(read, width).run()


def draw_row(screen: TUIScreen, x: int, y: int, width: int, row: Row,
             tint: Optional[Callable[[Color], Color]] = None,
             lit: Optional[List[Tuple[int, int]]] = None, lit_bg: Optional[Color] = None, fill: bool = True):
    """One laid-out row at (x, y), cut at `width`. `tint` recolours every glyph (a diff's
    added or removed line); the glyphs that came from the `lit` character ranges of the
    source line stand on `lit_bg`; `fill` False leaves the row's own background out."""
    ground = row.fill if fill else None
    col = start = 0
    pending: List[str] = []
    current = None

    def flush():
        if not pending:
            return
        ink, on = current
        screen.reset_color()
        screen.set_color(tint(ink.color) if tint else ink.color)
        if on or ground:
            screen.set_bg_color(lit_bg if on else ground)
        if ink.bold:
            screen.bold()
        if ink.italic:
            screen.italic()
        if ink.underline:
            screen.underline()
        screen.link(ink.href)
        screen.write_at(x + start, y, "".join(pending))
        pending.clear()

    for glyph in row.glyphs:
        w = char_width(glyph.char)
        if col + w > width:
            break
        on = bool(lit) and glyph.src >= 0 and any(s <= glyph.src < e for s, e in lit)
        if (glyph.ink, on) != current:
            flush()
            current, start = (glyph.ink, on), col
        pending.append(glyph.char)
        col += w
    flush()
    screen.reset_color()
    if ground and col < width:
        screen.set_bg_color(ground)
        screen.write_at(x + col, y, " " * (width - col))
        screen.reset_color()
