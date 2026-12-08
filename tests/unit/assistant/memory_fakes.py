"""What the tests of the memory's screens share: a moment, and watch items placed around it."""
from datetime import datetime, timedelta

from assistant import WatchList

NOW = datetime(2026, 3, 10, 12, 0)


def item(name="parcel", every="", checked: timedelta = None, due_in: int = None, updated_days_ago=0, note="order 4711"):
    """A watch item as it would stand at `NOW`: last checked `checked` ago, due in `due_in` days."""
    day = lambda offset: (NOW + timedelta(days=offset)).date().isoformat()
    return WatchList.Item(name, note, "" if due_in is None else day(due_in), day(-30), day(-updated_days_ago),
                          every, (NOW - checked).strftime("%Y-%m-%d %H:%M") if checked is not None else "")
