"""Turns the body of an Apple note, as the Notes database keeps it, into Markdown.

A body is a gzipped protobuf: the plain text, and runs over it that carry the paragraph style
(title, list, checklist with its ticks), the links and the attachments, each attachment a U+FFFC
in the text. Apple documents none of it; the field numbers are the ones the forensic tools
worked out (apple_cloud_notes_parser) and are read here with a wire-format reader of a few
lines, so there is no schema to compile. A run's length counts UTF-16 units.

A table is an attachment with a document of its own: a list of objects pointing at each other by
index, in which the rows and the columns are ordered sets of UUIDs and the cells a dictionary of
column → row → text. Rows and columns that were edited on two devices carry several UUIDs for
one place, which the ordered set's `contents` maps back to the one that has it.
"""
import gzip
from collections import defaultdict
from dataclasses import dataclass
from typing import Optional

from common.logging import trace

OBJECT = "\ufffc"
TABLE_UTI = "com.apple.notes.table"
INLINE_UTI = "com.apple.notes.inlinetextattachment"   # a hashtag, a mention, a link to a note: text of its own
HEADINGS = {0: "# ", 1: "## ", 2: "### "}
BULLETS = (100, 101)
NUMBERED = 102
CHECKLIST = 103


@dataclass(frozen=True)
class Attachment:
    uti: str
    title: str = ""
    text: str = ""                  # what Notes itself recognised in a picture, a scan or handwriting
    alt: str = ""                   # the words an inline one stands for
    url: str = ""
    table: Optional[bytes] = None


def fields(data: bytes) -> dict[int, list]:
    """A protobuf message as field number → its values: ints, or bytes for anything nested.
    Raises ValueError for bytes that are no message."""
    if not isinstance(data, bytes):
        raise ValueError("a number where a message is expected")
    found = defaultdict(list)
    at = 0
    try:
        while at < len(data):
            key, at = _varint(data, at)
            wire = key & 7
            if wire == 0:
                value, at = _varint(data, at)
            elif wire in (1, 2, 5):
                size, at = _varint(data, at) if wire == 2 else (8 if wire == 1 else 4, at)
                value = data[at:at + size]
                at += size
                if at > len(data):
                    raise ValueError("a field runs past the end of its message")
            else:
                raise ValueError(f"unknown wire type {wire}")
            found[key >> 3].append(value)
    except IndexError:
        raise ValueError("a message ends inside a number") from None
    return found


def _varint(data: bytes, at: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        byte = data[at]
        at += 1
        value |= (byte & 0x7F) << shift
        if byte < 0x80:
            return value, at
        shift += 7


def _message(parent: dict, *path: int) -> dict:
    """The message at the end of a path of field numbers; empty where the path breaks off."""
    for number in path:
        values = parent.get(number)
        if not values:
            return {}
        parent = fields(values[0])
    return parent


def _first(message: dict, number: int, default=None):
    values = message.get(number)
    return values[0] if values else default


def _document(blob: bytes) -> dict:
    try:
        return _message(fields(gzip.decompress(blob)), 2, 3)
    except (OSError, EOFError) as e:
        raise ValueError(f"not a gzipped document: {e}") from None


def markdown(blob: bytes, attachments: dict[str, Attachment]) -> str:
    """The body as Markdown; `attachments` are the note's, by identifier. Raises ValueError when
    the body is not in the format this module knows."""
    note = _document(blob)
    if 2 not in note:
        raise ValueError("no text in the note's document")
    units = note[2][0].decode("utf-8").encode("utf-16-le")
    lines: list[tuple[dict, str]] = []
    style, line, at = None, "", 0
    for raw in note.get(5, []):
        run = fields(raw)
        end = at + 2 * _first(run, 1, 0)
        text = units[at:end].decode("utf-16-le", errors="replace")
        at = end
        paragraph = _message(run, 2)
        for number, piece in enumerate(text.split("\n")):
            if number:
                lines.append((style or {}, line))
                style, line = None, ""
            if piece:
                style = paragraph if style is None else style
                line += _inline(piece, run, attachments)
            elif style is None and number < text.count("\n"):
                style = paragraph   # an empty paragraph keeps its own style: an unticked empty item
    rest = units[at:].decode("utf-16-le", errors="replace")   # text no run covers
    lines.append((style or {}, line + rest))
    return _paragraphs(lines).strip()


def _inline(text: str, run: dict, attachments: dict[str, Attachment]) -> str:
    info = _message(run, 12)
    if info:
        uti = _first(info, 2, b"").decode("utf-8", errors="replace")
        identifier = _first(info, 1, b"").decode("utf-8", errors="replace")
        return text.replace(OBJECT, _attached(attachments.get(identifier) or Attachment(uti)))
    url = _first(run, 9, b"").decode("utf-8", errors="replace")
    if url and text.strip() and url.removeprefix("mailto:").rstrip("/") != text.strip().rstrip("/"):
        return f"[{text}]({url})"
    return text


def _paragraphs(lines: list[tuple[dict, str]]) -> str:
    out = []
    numbers: dict[int, int] = {}   # indent → the last number given there
    for style, line in lines:
        kind, indent = _first(style, 1), _first(style, 4, 0)
        numbers = {level: n for level, n in numbers.items()
                   if level < indent or (level == indent and kind == NUMBERED)}
        if kind in BULLETS:
            prefix = "- "
        elif kind == NUMBERED:
            numbers[indent] = numbers.get(indent, 0) + 1
            prefix = f"{numbers[indent]}. "
        elif kind == CHECKLIST:
            prefix = "- [x] " if _first(_message(style, 5), 2) else "- [ ] "
        else:
            out.append(HEADINGS.get(kind, "") + line if line.strip() else "")
            continue
        out.append("  " * indent + prefix + line)
    return "\n".join(out)


def _attached(attachment: Attachment) -> str:
    uti = attachment.uti
    if uti.startswith(INLINE_UTI):
        return attachment.alt
    if uti == TABLE_UTI:
        try:
            return f"\n{table(attachment.table)}\n"
        except (ValueError, LookupError, TypeError, AttributeError) as e:
            trace(f"Notes: a table could not be read: {type(e).__name__}: {e}")
            return "[a table that could not be read]"
    if attachment.url:
        return f"[{attachment.title or attachment.url}]({attachment.url})"
    label = " ".join(part for part in (_kind(uti), f'"{attachment.title}"' if attachment.title else "") if part)
    seen = " ".join(attachment.text.split())
    return f"[{label}; text in it: {seen}]" if seen else f"[{label}]"


def _kind(uti: str) -> str:
    if uti.startswith(("com.apple.paper.doc", "com.apple.notes.gallery")):
        return "scan"
    if uti.startswith(("com.apple.drawing", "com.apple.paper")):
        return "drawing"
    if uti in ("public.jpeg", "public.png", "public.heic", "public.tiff", "public.image", "com.compuserve.gif"):
        return "image"
    return "PDF" if uti == "com.adobe.pdf" else "attachment"


def table(blob: Optional[bytes]) -> str:
    """The table document as a Markdown table, its first row as the head."""
    if not blob:
        raise ValueError("no table data")
    data = _document(blob)
    objects = [fields(raw) for raw in data.get(3, [])]
    keys = [raw.decode("utf-8") for raw in data.get(4, [])]
    types = [raw.decode("utf-8") for raw in data.get(5, [])]
    uuids = {raw: number for number, raw in enumerate(data.get(6, []))}

    def target(reference: bytes) -> dict:
        return objects[_first(fields(reference), 6)]

    def entries(of: dict) -> dict[str, dict]:
        pairs = [fields(raw) for raw in _message(of, 13).get(3, [])]
        return {keys[_first(pair, 1, 0)]: target(_first(pair, 2)) for pair in pairs if 6 in _message(pair, 2)}

    def uuid_of(reference: bytes) -> int:
        """The number of the UUID an object stands for: the one value of its map."""
        return _first(_message(_message(target(reference), 13), 3, 2), 2, 0)

    def order(of: dict) -> dict[int, int]:
        """UUID → its place, the aliases of a place included."""
        ordering = _message(of, 16, 1)
        places = {uuids[_first(fields(raw), 2)]: place
                  for place, raw in enumerate(_message(ordering, 1).get(2, []))}
        for pair in map(fields, _message(ordering, 2).get(1, [])):
            at = places.get(uuid_of(_first(pair, 1)))
            if at is not None:
                places[uuid_of(_first(pair, 2))] = at
        return places

    root = next((entries(o) for o in objects
                 if 13 in o and types[_first(_message(o, 13), 1, 0)] == "com.apple.notes.ICTable"), None)
    if root is None:
        raise ValueError("no table in the table data")
    rows, columns = order(root["crRows"]), order(root["crColumns"])
    height, width = len(set(rows.values())), len(set(columns.values()))
    if not height or not width:
        raise ValueError("a table without rows or columns")
    cells = [[""] * width for _ in range(height)]
    for column in map(fields, _message(root["cellColumns"], 6).get(1, [])):
        x = columns.get(uuid_of(_first(column, 1)))
        for cell in map(fields, _message(target(_first(column, 2)), 6).get(1, [])):
            y = rows.get(uuid_of(_first(cell, 1)))
            if x is not None and y is not None:
                text = _first(_message(target(_first(cell, 2)), 10), 2, b"").decode("utf-8")
                cells[y][x] = " ".join(text.split()).replace("|", "\\|")
    lines = ["| " + " | ".join(row) + " |" for row in cells]
    return "\n".join([lines[0], "|" + " --- |" * width, *lines[1:]])
