"""What an approval asks about as the rows of a card — a mail with its sender, recipient, subject and body — instead of a line of arguments."""
from dataclasses import dataclass


@dataclass(frozen=True)
class ApprovalCard:
    """What an approval asks about, as plain values a chat lays out: which rows there are,
    their order and their words — never a colour or a width.

    A command that needs approval hands one over from its `card_<name>(*params)` hook
    (`Commands.approval_card`); the app draws it (the `card` field of its `approval` item, a
    contract with the apps — `docs/plans/APP_CHAT_PLAN.md`) and a chat of plain text shows
    `as_text()` as the details. `source` is the kind of thing, by which a chat picks its mark
    (`mail`, `message`); `label` says it in words. Every value is plain text, never markup.
    """
    source: str
    label: str
    heading: str = ""
    fields: tuple[tuple[str, str], ...] = ()    # (label, value), in the order shown
    body: str = ""
    files: tuple[tuple[str, str], ...] = ()     # (the file as a person reads it, where it came from)
    approve: str = "Approve"
    deny: str = "Deny"

    def as_dict(self) -> dict:
        return {"source": self.source, "label": self.label, "heading": self.heading,
                "fields": [{"label": label, "value": value} for label, value in self.fields],
                "body": self.body,
                "files": [{"name": name, "note": note} for name, note in self.files],
                "approve": self.approve, "deny": self.deny}

    def as_text(self) -> str:
        """The card for a chat that shows text: the heading over the rows, the body, the files."""
        head = ([self.heading] if self.heading else []) + [f"{label}: {value}" for label, value in self.fields]
        files = [f"{name}, from {note}" if note else name for name, note in self.files]
        if files:
            files.insert(0, "Files:" if len(files) > 1 else "File:")
        return "\n\n".join(part for part in ("\n".join(head), self.body, "\n".join(files)) if part)
