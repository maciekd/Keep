"""A timeline of the tests' own for the activity: a database and a checks folder under the
test's tmp_path, and the things the timeline is made of — a system row of the history, a
recorded check and a spoken turn."""
import time

from assistant.agents.CheckRecord import CheckRecord
from common.FloxyDatabase import FloxyDatabase

NOW = 1_800_000_000.0
MINUTE = 60.0
KINDS = {"iMessage": "message", "Telegram": "message", "Indigo": "home", "Photos": "event"}


def own_timeline(tmp_path, monkeypatch):
    """Nothing recorded yet: the test's own database and the folder its checks' files go to."""
    monkeypatch.setattr(FloxyDatabase, "DB_PATH", str(tmp_path / "floxy.db"))
    monkeypatch.setattr(FloxyDatabase, "_instance", None)
    monkeypatch.setattr(CheckRecord, "FOLDER", tmp_path / "checks")
    monkeypatch.setattr(time, "time", lambda: NOW)


def row(minutes_ago: float, source: str, content: str) -> float:
    """A system row `minutes_ago` before NOW; returns its moment."""
    at = NOW - minutes_ago * MINUTE
    FloxyDatabase.get_instance().add_history_entry("system", content, at, source)
    return at


def message(minutes_ago: float, sender: str, chat: str, text: str, source: str = "iMessage") -> float:
    return row(minutes_ago, source, f"{source} received:\nFrom {sender} to {chat}: {text}")


def sent(minutes_ago: float, chat: str, text: str, source: str = "iMessage") -> float:
    """A message the owner wrote, as a feed writes it down."""
    return row(minutes_ago, source, f"{source} sent:\nMarcus to {chat}: {text}")


def said(minutes_ago: float, words: str, *replies: str, who: str = "marcus", place: str = None,
         source: str = "VoiceToVoice") -> float:
    """A turn somebody spoke `minutes_ago` before NOW, as the history keeps it: the words under
    the speaker's name, then each round of the reply as the model wrote it, a second apart, with
    what its commands handed back between two rounds. Returns the turn's moment."""
    at = NOW - minutes_ago * MINUTE
    database = FloxyDatabase.get_instance()
    database.add_history_entry(who, words, at, source, place)
    for number, reply in enumerate(replies, 1):
        if number > 1:
            database.add_history_entry("command", "result: 21.5", at + number - 0.5)
        database.add_history_entry("assistant", reply, at + number)
    return at


def check(minutes_ago: float, cause: str = "periodic", items=(), rounds=(), ending=None, running=False) -> CheckRecord:
    """A check begun `minutes_ago` before NOW. A round is (thinking, commands); a command is
    (name, echo, said, result) and ends as done."""
    record = CheckRecord.begin(cause, list(items), NOW - minutes_ago * MINUTE)
    for thinking, commands in rounds:
        record.round(thinking, 2.0)
        for name, echo, said, result in commands:
            record.command(name, echo, said).complete("done after 1s", result)
    if not running:
        record.finish(ending)
    return record
