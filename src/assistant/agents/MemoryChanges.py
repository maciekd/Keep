"""What a memory curation changed, as the words its row in the dialog history says it with.

The curator records every command of its that ran (`MemoryChanges.note`); the row names what
became of each memo, procedure and watch item — once, however many commands or chunks of a span
touched it — and how much longer or shorter the memory bank is.
"""
from assistant import WatchList
from assistant.MemoryDocs import MemoryDocs

ADDED, UPDATED, REMOVED = "added", "updated", "removed"
MEMOS, PROCEDURES, WATCH_LIST = "Memos", "Procedures", "Watch list"
PARTS = {"save_memo": MEMOS, "delete_memo": MEMOS, "save_procedure": PROCEDURES, "procedure_note": PROCEDURES,
         "save_watch": WATCH_LIST, "delete_watch": WATCH_LIST}
NAMES_SHOWN = 8     # of one part and one fate; a first curation over months touches dozens


def title(words: tuple[int, int] | None) -> str:
    """The row's first line, all a list shows of it: how the bank's length moved."""
    if words is None:
        return "Memory curated"
    grown = words[1] - words[0]
    if not grown:
        return "Memory curated: as long as before"
    return f"Memory curated: {abs(grown)} word{'' if abs(grown) == 1 else 's'} {'longer' if grown > 0 else 'shorter'}"


class MemoryChanges:
    """The memos, procedures and watch items a run touched, each with what became of it in the end."""

    def __init__(self):
        self._fates: dict[tuple[str, str], str] = {}
        self.refused = 0
        self.tips = 0

    def note(self, command: str, name: str, existed: bool):
        """A command that ran on the document `name`, which was there before it or not."""
        part = PARTS[command]
        key = part, (WatchList.slug if part == WATCH_LIST else MemoryDocs.slug)(name)
        earlier = self._fates.get(key)
        fate = REMOVED if command.startswith("delete_") else UPDATED if existed else ADDED
        if earlier == ADDED and fate == REMOVED:
            del self._fates[key]        # came and went within the run
        elif earlier == ADDED:
            pass
        elif earlier == REMOVED and fate == ADDED:
            self._fates[key] = UPDATED
        else:
            self._fates[key] = fate

    def lines(self) -> list[str]:
        """A line per part that changed: "Memos: ski-trip added · wine-list updated"."""
        lines = []
        for part in (MEMOS, PROCEDURES, WATCH_LIST):
            fates = []
            for fate in (ADDED, UPDATED, REMOVED):
                names = [name for (of, name), became in self._fates.items() if of == part and became == fate]
                if names:
                    more = f" and {len(names) - NAMES_SHOWN} more" if len(names) > NAMES_SHOWN else ""
                    fates.append(f"{', '.join(names[:NAMES_SHOWN])}{more} {fate}")
            if fates:
                lines.append(f"{part}: {' · '.join(fates)}")
        if self.tips:
            lines.append(f"Tips posted to other Keeps: {self.tips}")
        if self.refused:
            lines.append(f"Changes that could not be saved: {self.refused}")
        return lines
