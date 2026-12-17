import sqlite3
from typing import List, Optional

from assistant.integration import SatelliteHints
from assistant.integration.Integration import Integration
from common.logging import info
from integrations.notes import NoteStore
from integrations.notes.NoteStore import Note, NotesMissing, NotesUnreadable


class NotesIntegration(Integration):
    """Apple Notes: the notes of the server's Mac, searched and read.

    Finds a note by its title, its folder, its text or the text in its pictures, and reads it
    with its checklists and tables. Read-only: no note is ever written or changed.

    Reads the app's database (`NoteStore`), not AppleScript: the HTML a script gets has lost the
    ticks of a checklist, and a script needs the app running and a consent dialog answered on the
    Mac's screen. The price is a format Apple does not document, so the health check decodes the
    latest notes and fails when a macOS release has changed it. Needs the Full Disk Access the
    Messages database needs. A search reads every note again — a tenth of a second for nine
    hundred — so there is no index to go stale."""
    category = "Everyday"
    sensitive = True
    mac_only = True

    HEALTH_SAMPLE = 5   # the latest notes the health check decodes

    @property
    def name(self) -> str:
        return "Apple Notes"

    @property
    def config_keys(self) -> List[str]:
        return []

    def check_health(self) -> bool:
        notes = self._read(limit=self.HEALTH_SAMPLE)
        readable = [note for note in notes if not note.locked]
        if readable and all(note.text is None for note in readable):
            raise RuntimeError(f"none of the latest {len(readable)} notes could be decoded: "
                               "this macOS keeps them in a format Keep does not know")
        return True

    def search(self, words: str) -> list[Note]:
        """The notes that carry every word in title, folder or text, case aside: those with all
        of them in the title first, then the last changed first. Without words, every note."""
        wanted = words.casefold().split()
        notes = self._read()
        hits = [note for note in notes
                if all(w in f"{note.title}\n{note.folder}\n{note.text or ''}".casefold() for w in wanted)]
        hits.sort(key=lambda note: not all(w in note.title.casefold() for w in wanted))
        info(f"Notes: {len(hits)} of {len(notes)} note(s) match {len(wanted)} word(s)")
        return hits

    def note(self, note_id: int) -> Optional[Note]:
        found = self._read(note_id=note_id)
        if not found:
            info(f"Notes: there is no note {note_id}")
        return found[0] if found else None

    @staticmethod
    def _read(**which) -> list[Note]:
        """NoteStore.read with each failure as what the owner can do about it."""
        try:
            return NoteStore.read(**which)
        except NotesUnreadable as e:
            raise RuntimeError(f"{SatelliteHints.full_disk_access()} ({e})") from e
        except NotesMissing as e:
            raise RuntimeError(f"Notes has never been opened on the server's Mac: open it there once, signed in to "
                               f"the iCloud account the notes are in ({e})") from e
        except sqlite3.Error as e:
            raise RuntimeError(f"the Notes database could not be read: {e}") from e
