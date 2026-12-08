"""What every test of the app's chat shares: the idle pass of a list never waits on a real timer."""
import threading
from types import SimpleNamespace

import pytest

from interfaces.app import AppTransport as app_transport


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
    would be a thread asleep for half an hour behind every message a test sends."""
    timers = []

    def timer(delay, body, args=()):
        timers.append(PassTimer(delay, body, args))
        return timers[-1]

    monkeypatch.setattr(app_transport, "threading",
                        SimpleNamespace(Timer=timer, RLock=threading.RLock, Lock=threading.Lock))
    return timers
