import threading
from typing import Optional

from common.logging import fine, trace


class MemoryLogMonitor:
    """Reads the long-term memory's size per day (`assistant/MemoryGrowth`) on a background
    thread for the DashboardTab's chart, which draws every frame and must not read files."""

    def __init__(self, dashboard_tab, fetch_interval: float = 300.0):
        self._dashboard_tab = dashboard_tab
        self._fetch_interval = fetch_interval
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self):
        if self._thread and self._thread.is_alive() and not self._stop_event.is_set():
            return
        # A stopped loop still mid-sample keeps the event it was started with and ends on it;
        # this start gets a fresh one. With one event shared, coming back to the tab before
        # the old loop had ended started nothing and left the monitor dead while the tab showed.
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._monitor_loop, args=(self._stop_event,), daemon=True,
                                        name="MemoryLogMonitor")
        self._thread.start()
        fine("MemoryLogMonitor started")

    def stop(self):
        """Returns at once — a tab switch calls it on the TUI's input thread, and a join here
        held every keypress back while the loop was mid-sample. The loop ends by itself at
        its next look at its event."""
        self._stop_event.set()

    def _monitor_loop(self, stop_event: threading.Event):
        while not stop_event.is_set():
            try:
                self._scan()
            except Exception as e:
                trace(f"MemoryLogMonitor error: {e}")
            stop_event.wait(self._fetch_interval)

    def _scan(self):
        from assistant import MemoryGrowth      # the thread is the console's; the reading is every screen's
        growth = MemoryGrowth.read()
        fine(f"MemoryLogMonitor: {len(growth.days)} day(s) of memory sizes")
        self._dashboard_tab.memory_growth = growth
