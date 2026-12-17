"""A Notes database under tmp_path, its note bodies written in the app's own format: gzipped protobuf."""
import gzip
import sqlite3
from datetime import datetime, timezone

from integrations.notes.NoteStore import APPLE_EPOCH

TITLE, HEADING, BULLET, NUMBER, CHECK = 0, 1, 100, 102, 103


def varint(value: int) -> bytes:
    out = b""
    while value > 0x7F:
        out += bytes([value & 0x7F | 0x80])
        value >>= 7
    return out + bytes([value])


def message(*pairs) -> bytes:
    """(field number, int | str | bytes) pairs as a protobuf message."""
    out = b""
    for number, value in pairs:
        if isinstance(value, int):
            out += varint(number << 3) + varint(value)
        else:
            value = value.encode() if isinstance(value, str) else value
            out += varint(number << 3 | 2) + varint(len(value)) + value
    return out


def run(text: str, style=None, indent=0, done=None, link="", attachment=None) -> tuple[str, bytes]:
    """A stretch of text and the attribute run over it; `attachment` is (identifier, uti)."""
    pairs = [(1, len(text.encode("utf-16-le")) // 2)]
    paragraph = [(1, style)] if style is not None else []
    paragraph += [(4, indent)] if indent else []
    paragraph += [(5, message((1, b"\x01" * 16), (2, int(done))))] if done is not None else []
    if paragraph:
        pairs.append((2, message(*paragraph)))
    if link:
        pairs.append((9, link))
    if attachment:
        pairs.append((12, message((1, attachment[0]), (2, attachment[1]))))
    return text, message(*pairs)


def body(*runs) -> bytes:
    note = message((2, "".join(text for text, _ in runs)), *((5, raw) for _, raw in runs))
    return gzip.compress(message((2, message((3, note)))))


def table(rows: list[list[str]], stored_rows=None) -> bytes:
    """A table document. Every row and column has a second UUID, as one edited on another device
    has, and the cells are filed under that alias; `stored_rows` is the order the cells are written in."""
    height, width = len(rows), len(rows[0])
    uuids = [bytes([n]) * 16 for n in range(1, 2 * (height + width) + 1)]
    objects = [b""]     # the root, written last

    def add(raw: bytes) -> bytes:
        objects.append(raw)
        return message((6, len(objects) - 1))

    def uuid_object(number: int) -> bytes:
        return add(message((13, message((1, 1), (3, message((1, 0), (2, message((2, number)))))))))

    def ordered(first: int, count: int) -> bytes:
        array = message(*((2, message((1, n), (2, uuids[first + n]))) for n in range(count)))
        aliases = message(*((1, message((1, uuid_object(first + n)), (2, uuid_object(first + count + n))))
                            for n in range(count)))
        return add(message((16, message((1, message((1, array), (2, aliases)))))))

    crRows, crColumns = ordered(0, height), ordered(2 * height, width)
    columns = []
    for x in range(width):
        cells = [(1, message((1, uuid_object(height + y)), (2, add(message((10, message((2, rows[y][x]))))))))
                 for y in (stored_rows or range(height))]
        columns.append((1, message((1, uuid_object(2 * height + width + x)), (2, add(message((6, message(*cells))))))))
    cell_columns = add(message((6, message(*columns))))
    entries = ((3, message((1, key), (2, value))) for key, value in ((1, crRows), (2, crColumns), (3, cell_columns)))
    objects[0] = message((13, message((1, 0), *entries)))
    data = message(*((3, raw) for raw in objects), *((4, key) for key in ("UUIDIndex", "crRows", "crColumns", "cellColumns")),
                   (5, "com.apple.notes.ICTable"), (5, "com.apple.CRDT.NSUUID"), *((6, raw) for raw in uuids))
    return gzip.compress(message((2, message((3, data)))))


COLUMNS = ("ZTITLE1", "ZTITLE2", "ZFOLDER", "ZFOLDERTYPE", "ZPARENT", "ZMODIFICATIONDATE1", "ZISPASSWORDPROTECTED",
           "ZMARKEDFORDELETION", "ZNOTEDATA", "ZIDENTIFIER", "ZNOTE", "ZNOTE1", "ZTYPEUTI", "ZTYPEUTI1", "ZTITLE",
           "ZUSERTITLE", "ZOCRSUMMARY", "ZHANDWRITINGSUMMARY", "ZALTTEXT", "ZURLSTRING", "ZMERGEABLEDATA1")


class NotesDatabase:
    def __init__(self, path, without=()):
        self.path = path
        self.conn = sqlite3.connect(path)
        columns = ", ".join(column for column in COLUMNS if column not in without)
        self.conn.execute(f"CREATE TABLE ZICCLOUDSYNCINGOBJECT (Z_PK INTEGER PRIMARY KEY, {columns})")
        self.conn.execute("CREATE TABLE ZICNOTEDATA (Z_PK INTEGER PRIMARY KEY, ZDATA BLOB)")

    def row(self, **values) -> int:
        marks = ", ".join("?" * len(values))
        done = self.conn.execute(f"INSERT INTO ZICCLOUDSYNCINGOBJECT ({', '.join(values)}) VALUES ({marks})",
                                 tuple(values.values()))
        self.conn.commit()
        return done.lastrowid

    def folder(self, title, parent=None, kind=0) -> int:
        return self.row(ZTITLE2=title, ZPARENT=parent, ZFOLDERTYPE=kind)

    def note(self, title, data, folder, day=1, **values) -> int:
        stored = self.conn.execute("INSERT INTO ZICNOTEDATA (ZDATA) VALUES (?)", (data,)).lastrowid
        changed = (datetime(2026, 3, day, 12, tzinfo=timezone.utc) - APPLE_EPOCH).total_seconds()
        return self.row(ZTITLE1=title, ZNOTEDATA=stored, ZFOLDER=folder, ZMODIFICATIONDATE1=changed, **values)
