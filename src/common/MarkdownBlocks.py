"""Markdown read as blocks of styled spans: what a document is, before a screen lays it out.

A block is one source line's worth — a heading, a line of text, a bullet, a numbered item, a
quote, a line of a code fence, a table row, a rule — and its text is spans: stretches of the
source line with what their marks made of them (`**bold**`, `*italic*`, `` `code` ``,
`~~struck~~`, `[links](…)`, a bullet's `Label:`). No marker survives, and nothing here is a
colour or a width: the console wraps the blocks to its columns (`widgets/Markdown`), the app
draws them in its own fonts (`assistant/MemoryView` hands them over as JSON).

The sections a document is divided into are its headings of the shallowest level that occurs
more than once. Each has an index, `accent`, which its blocks carry: a screen gives every
section a colour in turn. `Document.headings` is the outline, each heading with the line its
section ends before and the section's size.

A span remembers where in its source line it starts, so a caller can mark a character range of
the source on the spans (`lit`): a masked vault value, a diff's changed words.
"""
import re
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, NamedTuple, Optional, Tuple

TAB_WIDTH = 4
MAX_INDENT = 12
BAND = -1               # the accent of what stands under a band

HEADING_KIND, TEXT, BULLET_KIND, NUMBERED_KIND, QUOTE_KIND = "heading", "text", "bullet", "numbered", "quote"
CODE, TABLE, RULE_KIND, BAND_KIND, BLANK = "code", "table", "rule", "band", "blank"
TASK_OPEN, TASK_DONE = "open", "done"

FENCE = re.compile(r"^\s*(```|~~~)")
HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
RULE = re.compile(r"^\s*([-*_])(\s*\1){2,}\s*$")
BULLET = re.compile(r"^(\s*)[-*+]\s+(.*)$")
TASK = re.compile(r"^\[([ xX])\]\s+")
NUMBERED = re.compile(r"^(\s*)(\d+[.)])\s+(.*)$")
QUOTE = re.compile(r"^\s*>\s?(.*)$")
TABLE_ROW = re.compile(r"^\s*\|.*\|\s*$")
TABLE_RULE = re.compile(r"^:?-+:?$")
# "Mobile: …" at the head of a bullet: a short label that starts with a letter.
KEY = re.compile(r"[^\W\d_][^:*`\[\]]{0,31}:(?=\s|$)")
LINK = re.compile(r"\[([^\]]+)\]\((\S+?)\)")
URL = re.compile(r"https?://[^\s<>]+")
ESCAPABLE = "\\`*_~[]#"


class Span(NamedTuple):
    text: str
    start: int                  # where it starts in its source line
    bold: bool = False
    italic: bool = False
    code: bool = False
    struck: bool = False
    href: Optional[str] = None
    key: bool = False           # a bullet's label
    secret: bool = False        # a range `lit` marked

    @property
    def style(self) -> tuple:
        return self[2:]

    @property
    def plain(self) -> bool:
        return self.style == Span("", 0).style


@dataclass(frozen=True)
class Block:
    kind: str
    line: int                   # the source line; a band's is the line it stands before
    accent: int = 0             # the index of the section it is in; BAND under a band
    indent: int = 0
    spans: List[Span] = field(default_factory=list)
    ghost: bool = False         # a line a diff shows that the document no longer has
    level: int = 0              # a heading's markdown level
    depth: int = 0              # a heading's: 0 for a section, 1 for its parts; negative above the sections
    task: str = ""              # a bullet that is a task: TASK_OPEN or TASK_DONE
    marker: str = ""            # a numbered item's "1."
    cells: List[List[Span]] = field(default_factory=list)   # a table row's
    table: int = -1             # a table row's: the line its table starts at
    header: bool = False        # a table row over a rule row
    rule: bool = False          # a table's rule row
    title: str = ""             # a band's
    detail: str = ""


@dataclass
class Heading:
    title: str
    level: int                  # the markdown level; 0 for a band
    depth: int
    line: int
    accent: int
    until: int = 0              # the line its section ends before
    size: int = 0               # the section's characters


class Document(NamedTuple):
    blocks: List[Block]
    headings: List[Heading]
    lines: List[str]            # the source as it was read, tabs expanded


def text_of(spans: List[Span]) -> str:
    return "".join(span.text for span in spans)


def _closes(text: str, mark: str, at: int) -> bool:
    """Whether the `mark` at `at` can end an emphasis: it follows a non-space, stands alone
    and — an underscore — is not inside a word."""
    if text[at - 1].isspace() or text[at - 1] == mark or text[at + 1:at + 2] == mark:
        return False
    return mark == "*" or not text[at + 1:at + 2].isalnum()


def _opens(text: str, mark: str, at: int) -> bool:
    """Whether the `mark` at `at` starts an emphasis that is closed further on."""
    following = text[at + 1:at + 2]
    if not following or following.isspace() or following == mark:
        return False
    if mark == "_" and at > 0 and text[at - 1].isalnum():
        return False
    return any(text[j] == mark and _closes(text, mark, j) for j in range(at + 2, len(text)))


def inline(text: str, offset: int = 0) -> List[Span]:
    """`text` without its inline marks, as spans. `offset` is where `text` starts in its
    source line. A mark left unclosed is text."""
    out: List[Span] = []
    bold = struck = False
    emphasis = ""
    i, n = 0, len(text)

    def put(start: int, end: int, **style):
        span = Span(text[start:end], offset + start, **style)
        last = out[-1] if out else None
        if last and last.style == span.style and last.start + len(last.text) == span.start:
            out[-1] = last._replace(text=last.text + span.text)
        else:
            out.append(span)

    def marks() -> dict:
        return {"bold": bold, "italic": bool(emphasis), "struck": struck}

    while i < n:
        ch = text[i]
        if ch == "\\" and text[i + 1:i + 2] and text[i + 1] in ESCAPABLE:
            put(i + 1, i + 2, **marks())
            i += 2
            continue
        if ch == "`":
            end = text.find("`", i + 1)
            if end > i + 1:
                put(i + 1, end, code=True)
                i = end + 1
                continue
        if text.startswith("**", i) and (bold or text.find("**", i + 2) > i + 2):
            bold = not bold
            i += 2
            continue
        if text.startswith("~~", i) and (struck or text.find("~~", i + 2) > i + 2):
            struck = not struck
            i += 2
            continue
        if ch in "*_":
            if emphasis == ch and i > 0 and _closes(text, ch, i):
                emphasis = ""
                i += 1
                continue
            if not emphasis and _opens(text, ch, i):
                emphasis = ch
                i += 1
                continue
        if ch == "[":
            link = LINK.match(text, i)
            if link:
                put(link.start(1), link.end(1), href=link.group(2), **marks())
                i = link.end()
                continue
        if ch == "h" and (i == 0 or not text[i - 1].isalnum()):
            url = URL.match(text, i)
            if url:
                end = i + len(url.group().rstrip(".,;:!?)"))
                put(i, end, href=text[i:end], **marks())
                i = end
                continue
        put(i, i + 1, **marks())
        i += 1
    return out


def lit(spans: List[Span], ranges: List[Tuple[int, int]]) -> List[Span]:
    """`spans` with every stretch that came from the `ranges` of the source line marked
    `secret`, a span cut where a range starts or ends inside it."""
    if not ranges:
        return spans
    out: List[Span] = []
    for span in spans:
        end = span.start + len(span.text)
        cuts = sorted({span.start, end} | {at for pair in ranges for at in pair if span.start < at < end})
        for a, b in zip(cuts, cuts[1:]):
            inside = any(start <= a and b <= stop for start, stop in ranges)
            out.append(span._replace(text=span.text[a - span.start:b - span.start], start=a,
                                     secret=span.secret or inside))
    return out


def _keyed(spans: List[Span], end: int) -> List[Span]:
    """`spans` with the unmarked text before `end` — a bullet's label — as `key`."""
    out: List[Span] = []
    for span in spans:
        if not span.plain or span.start >= end:
            out.append(span)
            continue
        cut = min(len(span.text), end - span.start)
        out.append(span._replace(text=span.text[:cut], key=True))
        if cut < len(span.text):
            out.append(span._replace(text=span.text[cut:], start=span.start + cut))
    return out


def table_cells(line: str) -> List[Tuple[str, int]]:
    """A table row's cells as (text, where it starts in the line)."""
    pipes = [i for i, ch in enumerate(line) if ch == "|" and (i == 0 or line[i - 1] != "\\")]
    out = []
    for a, b in zip(pipes, pipes[1:]):
        cell = line[a + 1:b]
        out.append((cell.strip(), a + 1 + len(cell) - len(cell.lstrip())))
    return out


class _Reader:
    def __init__(self, lines: List[str], bands: Dict[int, Tuple[str, str]], removed: FrozenSet[int], top: Optional[int]):
        self.lines = [line.expandtabs(TAB_WIDTH) for line in lines]
        self.bands = bands
        self.removed = removed
        self.top = top or self._top_level()
        self.blocks: List[Block] = []
        self.headings: List[Heading] = []
        self.accent = 0
        self.sections = 0
        self.table_end = 0
        self.table_start = -1
        self.table_rules: FrozenSet[int] = frozenset()

    def _top_level(self) -> int:
        """The level of the headings that divide the document: the shallowest that occurs
        more than once, else the shallowest there is."""
        counts: Dict[int, int] = {}
        code = False
        for i, line in enumerate(self.lines):
            if i in self.removed:
                continue
            if FENCE.match(line):
                code = not code
            match = None if code else HEADING.match(line)
            if match:
                counts[len(match.group(1))] = counts.get(len(match.group(1)), 0) + 1
        repeated = [level for level, count in counts.items() if count > 1]
        return min(repeated or counts or [1])

    def put(self, kind: str, line: int, **fields):
        self.blocks.append(Block(kind, line, self.accent, **fields))

    def run(self) -> Document:
        code = False
        for i, raw in enumerate(self.lines):
            if i in self.bands:
                title, detail = self.bands[i]
                self.accent = BAND
                self.headings.append(Heading(title, 0, 0, i, BAND))
                self.put(BAND_KIND, i, title=title, detail=detail)
            ghost = i in self.removed
            if not ghost and FENCE.match(raw):
                code = not code
                continue
            if code and not ghost:
                self.put(CODE, i, spans=[Span(raw, 0)] if raw else [])
            elif not raw.strip():
                self.put(BLANK, i, ghost=ghost)
            elif heading := HEADING.match(raw):
                self.heading(i, heading, ghost)
            else:
                self.line(i, raw, ghost)
        self._measure()
        return Document(self.blocks, self.headings, self.lines)

    def heading(self, i: int, match: re.Match, ghost: bool):
        level = len(match.group(1))
        depth = level - self.top
        if depth == 0 and not ghost:
            self.accent = self.sections
            self.sections += 1
        spans = inline(match.group(2), match.start(2))
        self.put(HEADING_KIND, i, spans=spans, ghost=ghost, level=level, depth=depth)
        if not ghost:
            self.headings.append(Heading(text_of(inline(match.group(2))), level, depth, i, self.accent))

    def line(self, i: int, raw: str, ghost: bool):
        if RULE.match(raw):
            self.put(RULE_KIND, i, ghost=ghost)
        elif TABLE_ROW.match(raw):
            self.table_row(i, raw, ghost)
        elif match := BULLET.match(raw):
            text, offset = match.group(2), match.start(2)
            task = TASK.match(text)
            state = ""
            if task:
                state = TASK_OPEN if task.group(1) == " " else TASK_DONE
                text, offset = text[task.end():], offset + task.end()
            spans = inline(text, offset)
            key = KEY.match(text)
            if key:
                spans = _keyed(spans, offset + key.end())
            self.put(BULLET_KIND, i, indent=min(MAX_INDENT, len(match.group(1))), spans=spans, ghost=ghost, task=state)
        elif match := NUMBERED.match(raw):
            self.put(NUMBERED_KIND, i, indent=min(MAX_INDENT, len(match.group(1))), ghost=ghost,
                     spans=inline(match.group(3), match.start(3)), marker=match.group(2))
        elif match := QUOTE.match(raw):
            self.put(QUOTE_KIND, i, spans=inline(match.group(1), match.start(1)), ghost=ghost)
        else:
            lead = len(raw) - len(raw.lstrip())
            self.put(TEXT, i, indent=min(MAX_INDENT, lead), spans=inline(raw.strip(), lead), ghost=ghost)

    def table_row(self, i: int, raw: str, ghost: bool):
        if i >= self.table_end:
            end = i
            while end < len(self.lines) and TABLE_ROW.match(self.lines[end]) and (end == i or end not in self.bands):
                end += 1
            rows = {k: table_cells(self.lines[k]) for k in range(i, end)}
            self.table_start, self.table_end = i, end
            self.table_rules = frozenset(k for k, row in rows.items() if row and all(TABLE_RULE.match(text) for text, _ in row))
        self.put(TABLE, i, ghost=ghost, table=self.table_start, rule=i in self.table_rules,
                 header=i + 1 in self.table_rules,
                 cells=[inline(text, offset) for text, offset in table_cells(raw)])

    def _measure(self):
        """Each heading's section: up to the next heading at its level or above."""
        sizes = [0 if i in self.removed else len(line) for i, line in enumerate(self.lines)]
        for k, heading in enumerate(self.headings):
            after = (other.line for other in self.headings[k + 1:] if other.level <= heading.level)
            heading.until = next(after, len(self.lines))
            heading.size = sum(sizes[heading.line:heading.until])


def parse(lines: List[str], bands: Optional[Dict[int, Tuple[str, str]]] = None,
          removed: FrozenSet[int] = frozenset(), top: Optional[int] = None) -> Document:
    """`lines` of markdown as blocks. `bands` puts a titled strip before a line: its index →
    (title, the detail after it). `removed` are the lines a diff shows that the document no
    longer has: read, but no part of its structure. `top` names the heading level that divides
    the document, for a caller that knows it."""
    return _Reader(lines, bands or {}, removed, top).run()
