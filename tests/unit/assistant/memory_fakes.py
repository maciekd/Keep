"""What the tests of the memory's screens share: a moment, and watch items placed around it."""
import json
import os
from datetime import datetime, timedelta

from assistant import WatchList

NOW = datetime(2026, 3, 10, 12, 0)


def item(name="parcel", every="", checked: timedelta = None, due_in: int = None, updated_days_ago=0, note="order 4711"):
    """A watch item as it would stand at `NOW`: last checked `checked` ago, due in `due_in` days."""
    day = lambda offset: (NOW + timedelta(days=offset)).date().isoformat()
    return WatchList.Item(name, note, "" if due_in is None else day(due_in), day(-30), day(-updated_days_ago),
                          every, (NOW - checked).strftime("%Y-%m-%d %H:%M") if checked is not None else "")


def last_use(cls, loaded: dict = None, written: dict = None, now: datetime = NOW):
    """The files of the store `cls` as loaded and written so long before `now`, by name. A file not
    named in `written` was written a year ago, one not named in `loaded` was never loaded."""
    cls.USED_FILE.parent.mkdir(parents=True, exist_ok=True)
    cls.USED_FILE.write_text(json.dumps({name: (now - ago).isoformat() for name, ago in (loaded or {}).items()}))
    for path in cls.DIR.glob("*.md"):
        moment = (now - (written or {}).get(path.stem, timedelta(days=365))).timestamp()
        os.utime(path, (moment, moment))
