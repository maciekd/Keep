"""Reads the notes of this Mac's Notes app out of its database, NoteStore.sqlite.

The connection is read-only and lives for one read: the database is the app's, which syncs it
with iCloud, and a row written behind its back would break that sync. Every object of the app —
notes, folders, attachments, accounts — is a row of one table, told apart by which columns are
set. Notes in Recently Deleted are left out; a locked note is encrypted and has only its title.
"""
import sqlite3
import unicodedata
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from common.logging import error, trace
from integrations.notes.NoteText import Attachment, markdown

DATABASE = Path.home() / "Library/Group Containers/group.com.apple.notes/NoteStore.sqlite"
TRASH = 1                    # ZFOLDERTYPE of Recently Deleted
APPLE_EPOCH = datetime(2001, 1, 1, tzinfo=timezone.utc)
OBJECTS = "ZICCLOUDSYNCINGOBJECT"
# Read when the macOS release has them, else as empty: without one a picture loses its text, not the note.
OPTIONAL = ("ZTITLE", "ZUSERTITLE", "ZOCRSUMMARY", "ZHANDWRITINGSUMMARY", "ZALTTEXT", "ZURLSTRING", "ZMERGEABLEDATA1")


class NotesUnreadable(Exception):
    """The database is there and macOS does not let this process read it."""


class NotesMissing(Exception):
    """There is no Notes database on this Mac: the app was never opened by this user."""


@dataclass(frozen=True)
class Note:
    id: int
    title: str
    folder: str = ""                # the path of nested ones: House/Heating
    modified: Optional[datetime] = None
    locked: bool = False
    text: Optional[str] = None      # Markdown; None when it is locked or could not be read

    @property
    def date(self) -> str:
        return f"{self.modified:%Y-%m-%d}" if self.modified else "no date"


def _connect(database: Path) -> sqlite3.Connection:
    try:
        database.stat()
    except FileNotFoundError:
        raise NotesMissing(f"no Notes database at {database}") from None
    except OSError as e:
        raise NotesUnreadable(str(e)) from None
    return sqlite3.connect(f"file:{database}?mode=ro", uri=True)


def read(database: Optional[Path] = None, note_id: Optional[int] = None, limit: Optional[int] = None) -> list[Note]:
    """The notes, the last changed first: all of them, the one with `note_id`, or the first `limit`.
    Raises NotesMissing or NotesUnreadable when the database cannot be opened, sqlite3.Error when
    its tables are not the ones this module knows."""
    with closing(_connect(database or DATABASE)) as conn:
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
        except sqlite3.OperationalError as e:   # macOS refuses the file only when it is opened, at the first read
            raise NotesUnreadable(str(e)) from None
        where, values = ("AND n.Z_PK = ?", (note_id,)) if note_id is not None else ("", ())
        rows = conn.execute(
            f"SELECT n.Z_PK AS id, n.ZTITLE1 AS title, n.ZFOLDER AS folder, n.ZMODIFICATIONDATE1 AS modified, "
            f"n.ZISPASSWORDPROTECTED AS locked, d.ZDATA AS data "
            f"FROM {OBJECTS} n JOIN {OBJECTS} f ON f.Z_PK = n.ZFOLDER LEFT JOIN ZICNOTEDATA d ON d.Z_PK = n.ZNOTEDATA "
            f"WHERE n.ZTITLE1 IS NOT NULL AND COALESCE(n.ZMARKEDFORDELETION, 0) = 0 "
            f"AND COALESCE(f.ZMARKEDFORDELETION, 0) = 0 AND COALESCE(f.ZFOLDERTYPE, 0) != {TRASH} {where} "
            f"ORDER BY n.ZMODIFICATIONDATE1 DESC LIMIT ?", (*values, -1 if limit is None else limit)).fetchall()
        folders = _folders(conn)
        attachments = _attachments(conn, note_id)
    notes = [_note(row, folders, attachments.get(row["id"], {})) for row in rows]
    unread = sum(note.text is None and not note.locked for note in notes)
    if unread:
        error(f"Notes: {unread} of {len(notes)} note(s) could not be decoded")
    trace(f"Notes: read {len(notes)} note(s), {sum(note.locked for note in notes)} locked")
    return notes


def _note(row: sqlite3.Row, folders: dict[int, str], attachments: dict[str, Attachment]) -> Note:
    locked, text = bool(row["locked"]), None
    if not locked and row["data"]:
        try:
            text = _nfc(markdown(row["data"], attachments))
        except (ValueError, TypeError, AttributeError) as e:   # a field of another type than the format has there
            trace(f"Notes: note {row['id']} could not be decoded: {e}")
    modified = row["modified"]
    return Note(row["id"], _nfc(row["title"]), folders.get(row["folder"], ""),
                (APPLE_EPOCH + timedelta(seconds=modified)).astimezone() if modified is not None else None, locked, text)


def _folders(conn: sqlite3.Connection) -> dict[int, str]:
    rows = {row["id"]: row for row in conn.execute(
        f"SELECT Z_PK AS id, ZTITLE2 AS title, ZPARENT AS parent FROM {OBJECTS} WHERE ZTITLE2 IS NOT NULL")}

    def path(folder: int) -> str:
        names, seen = [], set()
        while folder in rows and folder not in seen:
            seen.add(folder)
            names.append(_nfc(rows[folder]["title"]))
            folder = rows[folder]["parent"]
        return "/".join(reversed(names))

    return {folder: path(folder) for folder in rows}


def _attachments(conn: sqlite3.Connection, note_id: Optional[int]) -> dict[int, dict[str, Attachment]]:
    """The attachments by note, then by identifier. An inline one (a hashtag) has its type in
    another column, ZTYPEUTI1, as its note in ZNOTE1 — columns a release may lack."""
    present = {row["name"] for row in conn.execute(f"PRAGMA table_info({OBJECTS})")}

    def column(name: str) -> str:
        return name if name in present else "NULL"

    note, uti = (f"COALESCE({', '.join(column(name) for name in names)})"
                 for names in (("ZNOTE", "ZNOTE1"), ("ZTYPEUTI", "ZTYPEUTI1")))
    selected = ", ".join(f"{column(name)} AS {name}" for name in OPTIONAL)
    where, values = (f"AND {note} = ?", (note_id,)) if note_id is not None else ("", ())
    found: dict[int, dict[str, Attachment]] = {}
    for row in conn.execute(f"SELECT {note} AS note, {uti} AS uti, ZIDENTIFIER AS identifier, {selected} FROM {OBJECTS} "
                            f"WHERE {note} IS NOT NULL AND {uti} IS NOT NULL {where}", values):
        found.setdefault(row["note"], {})[row["identifier"]] = Attachment(
            uti=row["uti"], title=row["ZUSERTITLE"] or row["ZTITLE"] or "",
            text=row["ZOCRSUMMARY"] or row["ZHANDWRITINGSUMMARY"] or "", alt=row["ZALTTEXT"] or "",
            url=row["ZURLSTRING"] or "", table=row["ZMERGEABLEDATA1"])
    return found


def _nfc(text: str) -> str:
    """Composed letters: a note pasted from a file name has its å as two characters, which no
    search typed on a keyboard would find."""
    return unicodedata.normalize("NFC", text)
