import unicodedata

from assistant.commands.CommandSet import CommandSet
from assistant.integration.DocumentPages import pages, snippet
from common.logging import error, trace
from integrations.notes.NotesIntegration import NotesIntegration
from integrations.notes.NoteStore import Note

SEARCH_LIMIT = 20


class NotesCommands(CommandSet):
    """The Apple Notes commands: a search over the notes, and one note read page by page."""
    MULTI_PARAM_COMMANDS = frozenset({"read_note"})

    def cmd_search_notes(self, parameter_string: str = ""):
        self.background_command(self._run_search, (_plain(parameter_string),))

    def cmd_read_note(self, *args: str):
        try:
            note_id, page = int(_plain(args[0])), int(_plain(args[1]) or 1) if len(args) > 1 else 1
        except (IndexError, ValueError):
            return "read_note failed: expected the note's id, a number from search_notes, and optionally a page number"
        self.background_command(self._run_read, (note_id, page))

    def _run_search(self, words: str) -> str:
        try:
            found = NotesIntegration.get_instance().search(words)
        except Exception as e:
            error(f"search_notes: {e}")
            return f"search_notes failed: {e}"
        if not found:
            return f'No note has all the words "{words}".' if words else "There are no notes."
        what = f'{len(found)} note(s) match "{words}"' if words else f"{len(found)} note(s)"
        shown = f", the first {SEARCH_LIMIT}" if len(found) > SEARCH_LIMIT else ""
        return "\n".join([f"{what}{shown}:", *(_hit(note, words) for note in found[:SEARCH_LIMIT])])

    def _run_read(self, note_id: int, page: int) -> str:
        try:
            note = NotesIntegration.get_instance().note(note_id)
        except Exception as e:
            error(f"read_note: {e}")
            return f"read_note failed: {e}"
        if note is None:
            return f"read_note failed: there is no note {note_id}."
        if note.text is None:
            why = "is locked, only its title can be read" if note.locked else "could not be decoded"
            return f"read_note failed: «{note.title}» {why}."
        parts = pages(note.text)
        if not 1 <= page <= len(parts):
            return f"read_note failed: «{note.title}» has {len(parts)} page(s), there is no page {page}."
        trace(f"read_note: page {page}/{len(parts)} of note {note_id}")
        where = f" — page {page} of {len(parts)}" if len(parts) > 1 else ""
        return f"«{note.title}»{where} ({_about(note)})\n---\n{parts[page - 1]}"

    def describe_search_notes(self, p):
        return f"Searching the notes for {_plain(p)}" if _plain(p) else "Listing the latest notes"

    def describe_read_note(self, p):
        return "Reading a note"


def _plain(argument: str) -> str:
    """Without the quotes the LLM may have left on it; composed letters, as the store has them."""
    return unicodedata.normalize("NFC", argument.strip().strip("\"'`").strip())


def _about(note: Note) -> str:
    return ", ".join(part for part in (note.folder, f"changed {note.date}", "locked" if note.locked else "") if part)


def _hit(note: Note, words: str) -> str:
    """One line per note: the line of its text that has the most of the words, unless the title has them all."""
    line = f"{note.id}: {note.title} ({_about(note)})"
    wanted = words.casefold().split()
    if not note.text or all(w in note.title.casefold() for w in wanted):
        return line
    best = max(note.text.splitlines(), key=lambda text: sum(w in text.casefold() for w in wanted), default="").strip()
    word = next((w for w in wanted if w in best.casefold()), None)
    return f"{line} — {snippet(best, word)}" if word else line
