"""What a message typed in the app can be about: an entry of the memory its user opened and chose
to talk over. The app names it by reference (`about` on `/app/send`: `memory/<box>/<row>`, the
row as the Memory tab listed it) and never by its text — the entry is read here, so the turn is
told of nothing the server does not hold, and the assistant, which has the memory, is told only
which entry it is. The item keeps the reference and the name for the apps' bubble
(`docs/plans/APP_CHAT_PLAN.md`).
"""
from dataclasses import dataclass
from typing import Optional

from assistant.MemoryView import BANK, ROW_NOTES, ROW_PART, ROW_TOP, STORES, WATCH, MemoryView
from common.logging import info, trace

MEMORY = "memory"


@dataclass(frozen=True)
class Subject:
    ref: str        # as the app sent it
    name: str       # as the cards show it, masked
    told: str       # what stands in front of the turn's query

    def item(self) -> dict:
        """The `about` of the message's item."""
        return {"ref": self.ref, "name": self.name}


def resolve(ref: str, view: Optional[MemoryView] = None) -> Optional[Subject]:
    """The subject *ref* names; None for no reference, one of a kind this server does not know
    and an entry the memory no longer holds."""
    ref = (ref or "").strip()
    if not ref:
        return None
    parts = ref.split("/")
    if len(parts) != 3 or parts[0] != MEMORY:
        info(f"App chat: a message is about '{ref[:80]}', which names nothing this server knows — the turn is told of no subject")
        return None
    _, box, row = parts
    named = (view or MemoryView.shared()).named(box, row)
    if named is None:
        info(f"App chat: a message is about the {box} entry '{row[:80]}', which the memory does not hold (any more) — "
             f"the turn is told of no subject")
        return None
    name, kind, within = named
    trace(f"App chat: a message is about the {box} entry '{row}'")
    return Subject(ref, name, f"[About {_what(box, kind, name, within)}]")


def _what(box: str, kind: str, name: str, within: str = "") -> str:
    if box == WATCH:
        return f'the watch list item "{name}"'
    if box in STORES:
        return f'the {STORES[box].NOUN} "{name}"'
    assert box == BANK
    if kind == ROW_NOTES:
        return "the notes saved since the long term memory bank was last curated"
    if kind == ROW_TOP:
        return "the top of the long term memory bank"
    if kind == ROW_PART:
        return f'the part "{name}" of the section "{within}" of the long term memory bank'
    return f'the section "{name}" of the long term memory bank'
