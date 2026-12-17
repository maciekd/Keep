"""What every test of the app's chat shares: the idle pass of a list never waits on a real timer,
and a memory of the test's own for the ones that read it."""
import threading
from datetime import timedelta
from types import SimpleNamespace

import pytest

from assistant import MemoryFile, MemoryGrowth, WatchList
from assistant import MemoryView as view_module
from assistant.Memos import Memos
from assistant.MemoryView import MemoryView
from assistant.Procedures import Procedures
from common import logging as keep_logging
from common.vault.Redactor import Redactor
from common.vault.Vault import Vault
from interfaces.app import AppTransport as app_transport
from tests.unit.assistant.memory_fakes import NOW, item
from tests.unit.interfaces.app.household import PHONE


class PassTimer:
    """The timer `AppTransport` sets for a list's idle pass. It starts no thread: a test that
    wants the pass's hour to come calls `fire`."""

    def __init__(self, delay, body, args=()):
        self.delay, self.body, self.args = delay, body, args
        self.started = self.cancelled = False

    def start(self):
        self.started = True

    def cancel(self):
        self.cancelled = True

    def fire(self):
        self.body(*self.args)


@pytest.fixture(autouse=True)
def pass_timers(monkeypatch):
    """Every timer a transport set for an idle pass, in the order they were set — a real one
    would be a thread asleep for ten minutes behind every message a test sends."""
    timers = []

    def timer(delay, body, args=()):
        timers.append(PassTimer(delay, body, args))
        return timers[-1]

    monkeypatch.setattr(app_transport, "threading",
                        SimpleNamespace(Timer=timer, RLock=threading.RLock, Lock=threading.Lock))
    return timers


@pytest.fixture
def log_lines(monkeypatch):
    """Every line the code under test logs. Keep's log is its own: `caplog` sees none of it."""
    lines = []
    monkeypatch.setattr(keep_logging, "log", lambda message, *args, **kwargs: lines.append(message))
    return lines


@pytest.fixture
def memory(tmp_path, monkeypatch):
    """A view over a memory folder of the test's own, with something in each part and a vaulted number."""
    monkeypatch.setattr(MemoryFile, "MEMORY_FILE", str(tmp_path / "memory" / "bank.md"))
    monkeypatch.setattr(view_module, "MEMORY_LOG_DIR", tmp_path / "log" / "memory")
    monkeypatch.setattr(MemoryGrowth, "LOG_DIR", tmp_path / "log" / "memory")
    for cls, folder in ((Procedures, "procedures"), (Memos, "memos")):
        monkeypatch.setattr(cls, "DIR", tmp_path / "memory" / folder)
        monkeypatch.setattr(cls, "LOG_DIR", tmp_path / "log" / "memory" / folder)
        monkeypatch.setattr(cls, "USED_FILE", tmp_path / "cache" / f"{folder}_used.json")
    monkeypatch.setattr(WatchList, "WATCHLIST_DIR", tmp_path / "memory" / "watchlist")
    monkeypatch.setattr(WatchList, "LOG_DIR", tmp_path / "log" / "memory" / "watchlist")
    MemoryFile.write(f"## People\n- Mobile: {PHONE}\n- Charlotte plays the cello.\n\n## Rules\nLights off at midnight.\n",
                     MemoryFile.MEMORY_FILE)
    MemoryFile.append("Frances is allergic to cats.", MemoryFile.MEMORY_FILE)
    Procedures.save("courier", "rebooking a delivery", "call the courier")
    Memos.save("wine-list", "choosing wine", "| Wine | Year |\n|---|---|\n| Barolo | 2019 |\n\n```\nserve at 16 degrees\n```")
    WatchList.WATCHLIST_DIR.mkdir(parents=True)
    entry = item("festival-tickets", every="6h", checked=timedelta(hours=3), due_in=3, note="1. ask **Alice**\n- [ ] pay")
    (WatchList.WATCHLIST_DIR / "festival-tickets.md").write_text(entry.text())
    vault = Vault(tmp_path / "vault.bin", "test")
    vault.add("phone", "Marcus's mobile", PHONE, id="marcus-mobile")
    view = MemoryView(Redactor(vault))
    # The routes ask without a moment: the view's clock is the tests' own.
    monkeypatch.setattr(view_module, "datetime", type("Clock", (view_module.datetime,), {"now": classmethod(lambda cls: NOW)}))
    return view
