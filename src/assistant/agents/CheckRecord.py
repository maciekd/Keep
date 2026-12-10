"""One autonomous check as a screen shows it: why it ran, what the model thought in each round,
the commands it ran and what each handed back.

The check itself leaves in the dialog history only what the model is to remember of it (its
opening row, the calls, a note per round), and a check that answers NO leaves nothing. This is
the other record — for the owner, never for the model: a row of the `checks` table of
`floxy.db` per check, written as the check goes, and the commands' results as files beside it
(`cache/checks/<id>/`), as the app's chat keeps a command row's result. `ActivityView` reads
them for the screens; a check is kept `KEEP_DAYS`.

Recording never costs a check anything: every call a check makes here answers with nothing
rather than raise.
"""
import json
import shutil
import threading
import time
import uuid
from typing import Optional

from assistant.commands import CommandResult
from assistant.commands.CommandEcho import OwnEcho
from common.FloxyDatabase import FloxyDatabase
from common.logging import error, info, trace
from common.Paths import CACHE_DIR
from common.vault.Redactor import redact_for_storage

KEEP_DAYS = 7

# Why a check ran.
PERIODIC, WATCH, WAKEUP, QUIET = "periodic", "watch", "wakeup", "quiet"
# How it ended: "" while it runs; it found nothing to do, ran commands and said nothing, wrote
# to somebody, was refused by the model, gave way to the user after it had run commands, raised
# — or the server stopped under it.
RUNNING, NOTHING, WORKED, MESSAGED = "", "nothing", "worked", "messaged"
REFUSED, GAVE_WAY, FAILED, STOPPED = "refused", "gave_way", "failed", "stopped"
MESSAGE_COMMAND = "post_message"

STATE_RUNNING, STATE_DONE, STATE_FAILED = "running", "done", "failed"
MIME_TYPES = {"txt": "text/plain; charset=utf-8", "jpg": "image/jpeg", "png": "image/png", "gif": "image/gif",
              "webp": "image/webp"}


class CheckEcho(OwnEcho):
    """The echo of one command of a recorded check: its ending goes to the record."""

    def __init__(self, record: "CheckRecord", entry: dict):
        self._record = record
        self._entry = entry

    def complete(self, detail: str, result=None):
        self._record.completed(self._entry, detail, result)


class CheckRecord:
    """The record of the check that is running. One at a time: the checks hold a lock."""

    FOLDER = CACHE_DIR / "checks"

    def __init__(self, cause: str, items: list[str] = (), started: Optional[float] = None):
        self.id = uuid.uuid4().hex[:12]
        self.started = started or time.time()
        self.ended: Optional[float] = None
        self.outcome = RUNNING
        self.cause = cause
        self.items = list(items)
        self.rounds: list[dict] = []
        self._files = 0
        self._forgotten = False
        self._lock = threading.Lock()   # the commands end on their lanes' threads

    @classmethod
    def begin(cls, cause: str, items: list[str] = (), started: Optional[float] = None) -> Optional["CheckRecord"]:
        """The record of a check that starts now, None when it cannot be kept."""
        try:
            record = cls(cause, items, started)
            tidy(keep=record.id)
            record._save()
            info(f"Check record {record.id}: begun ({cause}{', ' + ', '.join(record.items) if record.items else ''})")
            return record
        except Exception as e:
            error(f"Check record: this check is not recorded ({type(e).__name__}: {e})")
            return None

    def round(self, thinking: str, seconds: float) -> None:
        """A reply of the model has arrived: what it thought before it, and how long it took."""
        try:
            with self._lock:
                self.rounds.append({"at": time.time(), "thinking": redact_for_storage((thinking or "").strip()),
                                    "seconds": round(seconds, 1), "commands": []})
                self._save()
            trace(f"Check record {self.id}: round {len(self.rounds)} with {len(thinking or '')} chars of thinking")
        except Exception as e:
            error(f"Check record {self.id}: a round was not recorded ({type(e).__name__}: {e})")

    def command(self, name: str, text: str, said: Optional[str] = None) -> Optional[CheckEcho]:
        """A command of the round's reply starts: `text` is its echo as a chat would show it,
        `said` what it says to somebody (a `post_message`'s text)."""
        try:
            with self._lock:
                if not self.rounds:
                    self.rounds.append({"at": time.time(), "thinking": "", "seconds": 0, "commands": []})
                entry = {"name": name, "text": text, "at": time.time(), "state": STATE_RUNNING, "detail": "",
                         "result": "", "images": [], "said": redact_for_storage(said or "")}
                self.rounds[-1]["commands"].append(entry)
                self._save()
            return CheckEcho(self, entry)
        except Exception as e:
            error(f"Check record {self.id}: the command {name} was not recorded ({type(e).__name__}: {e})")
            return None

    def completed(self, entry: dict, detail: str, result=None) -> None:
        """A command ended: how (`CommandEcho.describe_completion`'s words) and what it handed
        back for the model, which is kept as files."""
        try:
            text, pictures = CommandResult.parts(result)
            with self._lock:
                entry["state"] = STATE_FAILED if detail.startswith("failed") else STATE_DONE
                entry["detail"] = detail
                if text:
                    entry["result"] = self._keep(CommandResult.stored_text(text), "txt")
                for picture in pictures:
                    extension, width, height = CommandResult.picture_facts(picture)
                    entry["images"].append({"file": self._keep(picture, extension), "width": width, "height": height})
                self._save()
            trace(f"Check record {self.id}: {entry['name']} {entry['state']} ({len(text)} chars, {len(pictures)} picture(s) kept)")
        except Exception as e:
            error(f"Check record {self.id}: the ending of {entry.get('name')} was not recorded ({type(e).__name__}: {e})")

    def finish(self, outcome: Optional[str] = None) -> None:
        """The check is over. `outcome` is how, when the check did not simply end: the model
        refused it, it gave way to the user, it raised. A check that gave way before it ran
        a command was never a check and is forgotten: it runs again once the user is quiet."""
        try:
            with self._lock:
                ran = self.commands()
                if outcome == GAVE_WAY and not ran:
                    info(f"Check record {self.id}: gave way before its first command — forgotten")
                    self._forgotten = True
                    forget(self.id)
                    return
                if outcome is None:
                    said = any(command["name"] == MESSAGE_COMMAND and command["state"] != STATE_FAILED for command in ran)
                    outcome = MESSAGED if said else WORKED if ran else NOTHING
                self.outcome = outcome
                self.ended = time.time()
                self._save()
            info(f"Check record {self.id}: ended as '{outcome}' after {len(self.rounds)} round(s) and "
                 f"{len(ran)} command(s), {self.ended - self.started:.0f}s")
        except Exception as e:
            error(f"Check record {self.id}: its ending was not recorded ({type(e).__name__}: {e})")

    def commands(self) -> list[dict]:
        return [command for round_ in self.rounds for command in round_["commands"]]

    def _keep(self, data: bytes, extension: str) -> str:
        """Writes a result's file into the check's folder and returns its name."""
        folder = self.FOLDER / self.id
        folder.mkdir(parents=True, exist_ok=True)
        self._files += 1
        name = f"{self._files}.{extension}"
        (folder / name).write_bytes(data)
        return name

    def _save(self) -> None:
        if self._forgotten:
            return
        FloxyDatabase.get_instance().save_check(
            self.id, self.started, self.ended, self.outcome,
            json.dumps({"cause": self.cause, "items": self.items, "rounds": self.rounds}, ensure_ascii=False))


def tidy(keep: str = "", now: Optional[float] = None) -> None:
    """Before a check starts: a check the server stopped under is given its ending — the checks
    run one at a time, so any other one still open is such a check — and the ones older than
    `KEEP_DAYS` go, with their files."""
    now = now or time.time()
    database = FloxyDatabase.get_instance()
    stopped = database.end_open_checks(STOPPED, now, keep=keep)
    if stopped:
        info(f"Check record: {stopped} check(s) the server stopped under are marked so")
    gone = database.delete_checks(before=now - KEEP_DAYS * 86400)
    for check_id in gone:
        shutil.rmtree(CheckRecord.FOLDER / check_id, ignore_errors=True)
    if gone:
        info(f"Check record: {len(gone)} check(s) older than {KEEP_DAYS} days forgotten")
    else:
        trace("Check record: no check is old enough to forget")


def forget(check_id: str) -> None:
    FloxyDatabase.get_instance().delete_checks(check_id=check_id)
    shutil.rmtree(CheckRecord.FOLDER / check_id, ignore_errors=True)


def _read(row: dict) -> Optional[dict]:
    """A row of the table as the record it holds, None for one that cannot be read."""
    try:
        record = json.loads(row["record"])
        return {"id": row["id"], "started": row["started"], "ended": row["ended"], "outcome": row["outcome"],
                "cause": record.get("cause", PERIODIC), "items": record.get("items", []), "rounds": record.get("rounds", [])}
    except (ValueError, TypeError, AttributeError) as e:
        error(f"Check record {row.get('id')}: unreadable, left out ({e})")
        return None


def recorded(before: Optional[float] = None, limit: int = 50, since: Optional[float] = None) -> list[dict]:
    """The recorded checks, newest first: started before `before`, from `since` on."""
    rows = FloxyDatabase.get_instance().checks(before=before, limit=limit, since=since)
    return [record for record in map(_read, rows) if record is not None]


def find(check_id: str) -> Optional[dict]:
    rows = FloxyDatabase.get_instance().checks(check_id=check_id, limit=1)
    return _read(rows[0]) if rows else None


def file(check_id: str, name: str) -> Optional[tuple[bytes, str]]:
    """A file a check's command left — a result's text, a picture of it — with its content
    type; None for one that is not there. The names are the record's own: anything else is
    not looked for."""
    stem, _, extension = name.partition(".")
    if not (check_id.isalnum() and stem.isdigit() and extension in MIME_TYPES):
        trace(f"Check record: '{check_id}/{name}' is no file of a check")
        return None
    path = CheckRecord.FOLDER / check_id / name
    try:
        return path.read_bytes(), MIME_TYPES[extension]
    except OSError:
        trace(f"Check record: {check_id}/{name} is gone")
        return None
