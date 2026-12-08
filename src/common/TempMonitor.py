import threading
from typing import Optional

from common import Machine
from common.logging import fine, info, trace


class TempMonitor:
    """Samples Apple Silicon CPU/GPU temperature (`Machine.read_temperatures`, the `macmon` CLI)
    into the DashboardTab.

    Runs on a daemon thread; needs no sudo, and reports a missing binary via INSTALL_HINT.
    """

    INSTALL_HINT = Machine.MACMON_HINT

    @classmethod
    def check_installed(cls) -> bool:
        """Startup check: log loudly if macmon is missing so temp monitoring isn't silently dead."""
        path = Machine.find_macmon()
        if path:
            trace(f"TempMonitor: macmon found at {path}")
            return True
        trace(f"TempMonitor: macmon is not installed — temperature monitoring disabled. "
              f"To fix: {cls.INSTALL_HINT}")
        return False

    def __init__(self, dashboard_tab, update_interval: float = 30.0):
        self._dashboard_tab = dashboard_tab
        self._update_interval = update_interval
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._reported = ""         # the last reason no temperature could be read, logged once

    def start(self):
        if self._thread and self._thread.is_alive() and not self._stop_event.is_set():
            return
        # A stopped loop still mid-sample keeps the event it was started with and ends on it;
        # this start gets a fresh one. With one event shared, coming back to the tab before
        # the old loop had ended started nothing and left the monitor dead while the tab showed.
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._monitor_loop, args=(self._stop_event,), daemon=True,
                                        name="TempMonitor")
        self._thread.start()
        fine("TempMonitor started")

    def stop(self):
        """Returns at once — a tab switch calls it on the TUI's input thread, and a join here
        held every keypress back while the loop was mid-sample. The loop ends by itself at
        its next look at its event."""
        self._stop_event.set()

    def _monitor_loop(self, stop_event: threading.Event):
        while not stop_event.is_set():
            try:
                self._sample()
            except Exception as e:
                trace(f"TempMonitor error: {e}")
                self._dashboard_tab.temp_error = str(e)
            stop_event.wait(self._update_interval)

    def _sample(self):
        tab = self._dashboard_tab
        try:
            cpu_temp, gpu_temp = Machine.read_temperatures()
        except Machine.NoTemperature as e:
            if str(e) != self._reported:
                self._reported = str(e)
                info(f"TempMonitor: {e} — no reading for the temp chart")
            tab.temp_error = str(e)
            return
        self._reported = ""
        tab.cpu_temp = cpu_temp
        tab.gpu_temp = gpu_temp
        tab.temp_error = ""
        tab.temp_history.append(cpu_temp)
