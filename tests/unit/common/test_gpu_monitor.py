"""common.GpuMonitor: the thread that hands the console's Dashboard tab the GPU readings of `common.Machine`."""
from unittest.mock import Mock, patch
import pytest

from common import Machine
from common.GpuMonitor import GpuMonitor


@pytest.mark.unit
class TestGpuMonitorHistoryThrottle:
    """The bars refresh at update_interval (~0.33s) but trend-chart history must stay at
    ~1s/sample so the ~120s window doesn't shrink to ~40s when bars speed up (676e262d)."""

    def _make_monitor(self):
        tab = Mock()
        tab.device_history = []
        tab.tiler_history = []
        tab.renderer_history = []
        tab.memory_history = []
        return GpuMonitor(tab)

    def _ioreg_data(self):
        return {
            "Device Utilization %": 10,
            "Tiler Utilization %": 20,
            "Renderer Utilization %": 30,
            "Alloc system memory": 100,
            "In use system memory": 50,
            "In use system memory (driver)": 10,
            "Allocated PB Size": 1,
            "TiledSceneBytes": 1,
            "recoveryCount": 0,
        }

    def test_first_call_appends_history(self):
        monitor = self._make_monitor()
        with patch.object(Machine, 'read_gpu', return_value=self._ioreg_data()), \
             patch('common.GpuMonitor.time.monotonic', return_value=100.0):
            monitor._update_metrics()
        assert monitor._gpu_tab.device_history == [10]
        assert monitor._gpu_tab.memory_history == [50.0]  # 50/100 * 100

    def test_rapid_second_call_within_1s_does_not_append(self):
        monitor = self._make_monitor()
        with patch.object(Machine, 'read_gpu', return_value=self._ioreg_data()), \
             patch('common.GpuMonitor.time.monotonic', side_effect=[100.0, 100.33, 100.66]):
            monitor._update_metrics()  # t=100.0 → append
            monitor._update_metrics()  # t=100.33 → skip
            monitor._update_metrics()  # t=100.66 → skip
        assert monitor._gpu_tab.device_history == [10]
        assert monitor._gpu_tab.tiler_history == [20]
        assert monitor._gpu_tab.renderer_history == [30]

    def test_call_after_1s_appends_again(self):
        monitor = self._make_monitor()
        with patch.object(Machine, 'read_gpu', return_value=self._ioreg_data()), \
             patch('common.GpuMonitor.time.monotonic', side_effect=[100.0, 100.5, 101.5]):
            monitor._update_metrics()  # t=100.0 → append
            monitor._update_metrics()  # t=100.5 → skip
            monitor._update_metrics()  # t=101.5 → append (1.5s gap)
        assert monitor._gpu_tab.device_history == [10, 10]

    def test_zero_alloc_memory_records_zero_percent(self):
        monitor = self._make_monitor()
        data = self._ioreg_data()
        data["Alloc system memory"] = 0
        data["In use system memory"] = 0
        with patch.object(Machine, 'read_gpu', return_value=data), \
             patch('common.GpuMonitor.time.monotonic', return_value=100.0):
            monitor._update_metrics()
        assert monitor._gpu_tab.memory_history == [0]


@pytest.mark.unit
class TestGpuMonitorHandsOverTheMachine:
    def _tab(self):
        return Mock(machine=None, device_history=[], tiler_history=[], renderer_history=[], memory_history=[])

    def test_the_tab_is_told_what_the_machine_is_from_the_reading(self):
        tab = self._tab()
        with patch.object(Machine, 'read_gpu', return_value={Machine.GPU_MODEL: "Apple M2 Max", Machine.GPU_CORES: 30,
                                                             "Device Utilization %": 42}):
            GpuMonitor(tab)._update_metrics()
        assert (tab.machine.model, tab.machine.gpu_cores, tab.device_util) == ("Apple M2 Max", 30, 42)

    @pytest.mark.parametrize("reading", [None, {}])
    def test_no_reading_leaves_the_tab_as_it_was(self, reading):
        tab = self._tab()
        with patch.object(Machine, 'read_gpu', return_value=reading):
            GpuMonitor(tab)._update_metrics()
        assert tab.machine is None and tab.device_history == []
