"""common.TempMonitor: the thread that hands the console's Dashboard tab the temperatures `common.Machine` reads."""
from types import SimpleNamespace

import pytest

from common import Machine
from common.TempMonitor import TempMonitor


def tab():
    return SimpleNamespace(cpu_temp=0.0, gpu_temp=0.0, temp_error="", temp_history=[])


@pytest.mark.unit
class TestSample:
    def test_a_reading_lands_on_the_tab_and_in_its_history(self, monkeypatch):
        monkeypatch.setattr(Machine, "read_temperatures", lambda: (54.25, 48.5))
        board = tab()
        board.temp_error = "macmon failed (rc=1)"
        TempMonitor(board)._sample()
        assert (board.cpu_temp, board.gpu_temp, board.temp_history, board.temp_error) == (54.25, 48.5, [54.25], "")

    def test_no_reading_tells_the_tab_why_and_leaves_the_chart_alone(self, monkeypatch):
        def no_reading():
            raise Machine.NoTemperature("macmon not found (brew install macmon)")
        monkeypatch.setattr(Machine, "read_temperatures", no_reading)
        board = tab()
        TempMonitor(board)._sample()
        assert "macmon" in board.temp_error and board.temp_history == [] and board.cpu_temp == 0.0

    @pytest.mark.parametrize("path, found", [("/opt/tools/macmon", True), (None, False)])
    def test_the_startup_check_says_whether_the_tool_is_there(self, monkeypatch, path, found):
        monkeypatch.setattr(Machine, "find_macmon", lambda: path)
        assert TempMonitor.check_installed() is found
