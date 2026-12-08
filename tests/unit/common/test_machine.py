"""common.Machine: what the server's computer is and how busy it is — the GPU read from ioreg on
a Mac, the CPU measured between two askings."""
import json
from collections import namedtuple
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from common import Machine, Platform

IOREG_FULL = """\
+-o AGXAcceleratorG13x_B0  <class AGXAcceleratorG13x_B0, id 0x100000a4f, registered, matched, active, busy 0 (2 ms), retain 10>
    {
      "gpu-core-count" = 30
      "model" = "Apple M2 Max"
      "IOClass" = "AGXAcceleratorG13x_B0"
      "PerformanceStatistics" = {"Device Utilization %"=42,"Tiler Utilization %"=18,"Renderer Utilization %"=37,"Alloc system memory"=2147483648,"In use system memory"=536870912,"In use system memory (driver)"=134217728,"Allocated PB Size"=4194304,"TiledSceneBytes"=1048576,"recoveryCount"=0}
    }
"""

IOREG_STATS_ALONE = """\
+-o AGXAccelerator  <class AGXAccelerator>
    {
      "PerformanceStatistics" = {"Device Utilization %"=95,"Renderer Utilization %"=80}
    }
"""

IOREG_NO_STATS = """\
+-o AGXAccelerator  <class AGXAccelerator>
    {
      "IOClass" = "AGXAccelerator"
    }
"""


@pytest.fixture
def ioreg(monkeypatch, on_a_mac):
    """`ioreg(stdout)` makes that the tool's answer; `ioreg.calls` are the commands that were run."""
    calls = []

    def answer(stdout="", returncode=0, error=None):
        def run(command, **_):
            calls.append(command)
            if error:
                raise error
            return MagicMock(returncode=returncode, stdout=stdout)
        monkeypatch.setattr(Machine.subprocess, "run", run)

    answer.calls = calls
    answer()
    return answer


@pytest.mark.unit
class TestReadGpu:
    def test_the_statistics_keep_their_own_names_and_values(self, ioreg):
        ioreg(IOREG_FULL)
        data = Machine.read_gpu()
        assert (data["Device Utilization %"], data["Tiler Utilization %"], data["Renderer Utilization %"]) == (42, 18, 37)
        assert (data["Alloc system memory"], data["In use system memory"]) == (2147483648, 536870912)
        assert (data["In use system memory (driver)"], data["Allocated PB Size"], data["recoveryCount"]) == (134217728, 4194304, 0)

    def test_the_chip_and_the_gpus_cores_stand_beside_them(self, ioreg):
        ioreg(IOREG_FULL)
        data = Machine.read_gpu()
        assert (data[Machine.GPU_MODEL], data[Machine.GPU_CORES]) == ("Apple M2 Max", 30)

    def test_a_gpu_that_states_no_chip_gives_its_statistics_alone(self, ioreg):
        ioreg(IOREG_STATS_ALONE)
        assert Machine.read_gpu() == {"Device Utilization %": 95, "Renderer Utilization %": 80}

    def test_an_accelerator_without_statistics_is_an_empty_reading(self, ioreg):
        ioreg(IOREG_NO_STATS)
        assert Machine.read_gpu() == {}

    @pytest.mark.parametrize("failure", [dict(returncode=1), dict(error=OSError("no ioreg")), dict(error=TimeoutError())])
    def test_an_ioreg_that_fails_is_no_reading(self, ioreg, failure):
        ioreg(**failure)
        assert Machine.read_gpu() is None

    def test_off_a_mac_there_is_no_gpu_to_read_and_ioreg_is_never_run(self, ioreg, monkeypatch):
        ioreg(IOREG_FULL)
        monkeypatch.setattr(Platform, "current", lambda: Platform.LINUX)
        assert Machine.read_gpu() is None and not ioreg.calls


@pytest.mark.unit
class TestFacts:
    @pytest.fixture(autouse=True)
    def a_machine(self, monkeypatch):
        monkeypatch.setattr(Machine.os, "cpu_count", lambda: 14)
        monkeypatch.setattr(Platform, "memory_gb", lambda: 36)

    def test_a_gpu_reading_names_the_chip(self):
        facts = Machine.facts({Machine.GPU_MODEL: "Apple M4 Max", Machine.GPU_CORES: 32, "Device Utilization %": 3})
        assert facts == Machine.Facts("Apple M4 Max", 32, 14, 36)

    @pytest.mark.parametrize("gpu", [None, {}, {"Device Utilization %": 3}])
    def test_without_one_the_machine_is_its_cpu_and_memory(self, gpu):
        assert Machine.facts(gpu) == Machine.Facts("", 0, 14, 36)


class Clock:
    """The meter's two clocks: the wall's, and the kernel's count of CPU seconds over four cores.
    `tick(seconds, busy)` moves both on and has the cores work that share of the time."""
    CORES = 4

    def __init__(self, monkeypatch, uptime=1000.0, busy_since_boot=0.25):
        self.now = 500.0
        self.total = uptime * self.CORES
        self.busy = self.total * busy_since_boot
        self.reads = 0
        monkeypatch.setattr(Machine.time, "monotonic", lambda: self.now)
        monkeypatch.setattr(Machine.CpuMeter, "_busy_and_total", staticmethod(self.read))

    def read(self):
        self.reads += 1
        return self.busy, self.total

    def tick(self, seconds, busy):
        self.now += seconds
        self.total += seconds * self.CORES
        self.busy += seconds * self.CORES * busy


@pytest.mark.unit
class TestCpuMeter:
    @pytest.fixture
    def clock(self, monkeypatch):
        return Clock(monkeypatch)

    def test_the_first_answer_is_the_average_since_boot(self, clock):
        assert Machine.CpuMeter().percent() == pytest.approx(25.0)

    def test_the_next_is_the_load_since_the_one_before(self, clock):
        meter = Machine.CpuMeter()
        meter.percent()
        clock.tick(2.0, busy=0.6)
        assert meter.percent() == pytest.approx(60.0)
        clock.tick(2.0, busy=0.1)
        assert meter.percent() == pytest.approx(10.0)

    def test_asked_again_at_once_the_last_answer_stands_and_the_window_is_kept(self, clock):
        meter = Machine.CpuMeter()
        meter.percent()
        clock.tick(2.0, busy=0.6)
        meter.percent()
        reads = clock.reads
        clock.tick(meter.REPEAT_SECONDS / 2, busy=1.0)
        assert meter.percent() == pytest.approx(60.0) and clock.reads == reads, "a second screen never cuts the window short"

    def test_a_count_the_kernel_has_not_moved_keeps_the_last_answer(self, clock):
        meter = Machine.CpuMeter()
        meter.percent()
        clock.tick(2.0, busy=0.6)
        meter.percent()
        clock.now += 1.0    # a second on the wall, none counted for the cores yet
        assert meter.percent() == pytest.approx(60.0)

    def test_time_spent_waiting_for_a_disk_is_not_work(self, monkeypatch):
        times = namedtuple("scputimes", "user system idle iowait")(30.0, 10.0, 50.0, 10.0)
        monkeypatch.setattr(Machine.psutil, "cpu_times", lambda: times)
        assert Machine.CpuMeter._busy_and_total() == (40.0, 100.0)

    def test_a_mac_counts_no_such_time(self, monkeypatch):
        times = namedtuple("scputimes", "user nice system idle")(30.0, 0.0, 10.0, 60.0)
        monkeypatch.setattr(Machine.psutil, "cpu_times", lambda: times)
        assert Machine.CpuMeter._busy_and_total() == (40.0, 100.0)


MACMON_LINE = json.dumps({"all_power": 1.2, "temp": {"cpu_temp_avg": 54.25, "gpu_temp_avg": 48.5}})


@pytest.fixture
def macmon(monkeypatch, on_a_mac):
    """`macmon(stdout)` makes that the tool's answer; `macmon.calls` are the commands that were run."""
    calls = []
    monkeypatch.setattr(Machine, "find_macmon", lambda: "/opt/tools/macmon")

    def answer(stdout=MACMON_LINE, returncode=0, error=None):
        def run(command, **_):
            calls.append(command)
            if error:
                raise error
            return MagicMock(returncode=returncode, stdout=stdout, stderr="")
        monkeypatch.setattr(Machine.subprocess, "run", run)

    answer.calls = calls
    answer()
    return answer


@pytest.mark.unit
class TestReadTemperatures:
    def test_the_cpus_and_the_gpus_come_from_the_tools_last_line(self, macmon):
        macmon("\n".join([json.dumps({"temp": {"cpu_temp_avg": 1.0, "gpu_temp_avg": 2.0}}), MACMON_LINE]) + "\n")
        assert Machine.read_temperatures() == (54.25, 48.5)
        assert macmon.calls[0][0] == "/opt/tools/macmon"

    @pytest.mark.parametrize("answer", [dict(returncode=1), dict(stdout=""), dict(stdout="not json"), dict(stdout="[1, 2]"),
                                        dict(error=OSError("gone")),
                                        dict(error=Machine.subprocess.TimeoutExpired("macmon", 15))])
    def test_a_tool_that_gives_no_reading_says_why(self, macmon, answer):
        macmon(**answer)
        with pytest.raises(Machine.NoTemperature) as why:
            Machine.read_temperatures()
        assert str(why.value)

    def test_without_the_tool_nothing_is_run(self, macmon, monkeypatch):
        monkeypatch.setattr(Machine, "find_macmon", lambda: None)
        with pytest.raises(Machine.NoTemperature):
            Machine.read_temperatures()
        assert not macmon.calls

    def test_off_a_mac_the_tool_is_not_even_looked_for(self, macmon, monkeypatch):
        monkeypatch.setattr(Platform, "current", lambda: Platform.LINUX)
        monkeypatch.setattr(Machine, "find_macmon", lambda: pytest.fail("looked for macmon on Linux"))
        with pytest.raises(Machine.NoTemperature):
            Machine.read_temperatures()
        assert not macmon.calls


@pytest.mark.unit
class TestThermometer:
    """An asking never waits for macmon: `started` are the readings handed to a thread, run here by hand."""

    @pytest.fixture
    def bench(self, monkeypatch):
        bench = SimpleNamespace(now=1000.0, started=[], answer=(54.25, 48.5))
        monkeypatch.setattr(Machine.time, "monotonic", lambda: bench.now)
        monkeypatch.setattr(Machine.threading, "Thread",
                            lambda target, **_: SimpleNamespace(start=lambda: bench.started.append(target)))

        def read():
            if isinstance(bench.answer, Exception):
                raise bench.answer
            return bench.answer
        monkeypatch.setattr(Machine, "read_temperatures", read)
        bench.finish = lambda: bench.started.pop(0)()
        return bench

    def test_the_first_asking_has_no_answer_and_starts_a_reading_the_next_has_it(self, bench):
        thermometer = Machine.Thermometer()
        assert thermometer.celsius() is None and len(bench.started) == 1
        bench.finish()
        assert thermometer.celsius() == 54.25

    def test_a_reading_under_way_is_not_started_twice(self, bench):
        thermometer = Machine.Thermometer()
        thermometer.celsius()
        bench.now += 3 * thermometer.REFRESH_SECONDS
        thermometer.celsius()
        assert len(bench.started) == 1

    def test_a_fresh_reading_is_handed_out_again_and_an_older_one_while_the_next_is_read(self, bench):
        thermometer = Machine.Thermometer()
        thermometer.celsius()
        bench.finish()
        bench.now += thermometer.REFRESH_SECONDS / 2
        assert thermometer.celsius() == 54.25 and not bench.started
        bench.now += thermometer.REFRESH_SECONDS
        bench.answer = (61.0, 50.0)
        assert thermometer.celsius() == 54.25 and len(bench.started) == 1
        bench.finish()
        assert thermometer.celsius() == 61.0

    def test_a_reading_nobody_has_renewed_for_long_is_no_answer(self, bench):
        thermometer = Machine.Thermometer()
        thermometer.celsius()
        bench.finish()
        bench.now += thermometer.STALE_SECONDS + 1
        assert thermometer.celsius() is None, "the tab opened again after an hour never shows the hour-old reading"

    @pytest.mark.parametrize("answer", [Machine.NoTemperature("macmon not found"), RuntimeError("boom"), (0.0, 0.0)])
    def test_a_reading_that_gives_none_leaves_the_last_one_until_it_is_stale_and_is_tried_again(self, bench, answer):
        thermometer = Machine.Thermometer()
        thermometer.celsius()
        bench.finish()
        bench.now += thermometer.REFRESH_SECONDS
        bench.answer = answer
        thermometer.celsius()
        bench.finish()
        assert thermometer.celsius() == 54.25
        bench.now += thermometer.REFRESH_SECONDS
        assert thermometer.celsius() == 54.25 and len(bench.started) == 1, "asked again after the pause"
        bench.finish()
        bench.now += thermometer.STALE_SECONDS
        assert thermometer.celsius() is None

    def test_a_machine_with_no_temperature_to_read_never_answers(self, bench):
        bench.answer = Machine.NoTemperature("macmon not found")
        thermometer = Machine.Thermometer()
        thermometer.celsius()
        bench.finish()
        assert thermometer.celsius() is None


@pytest.mark.unit
class TestRead:
    @pytest.fixture(autouse=True)
    def a_cpu_at_12_percent_and_54_degrees(self, monkeypatch):
        monkeypatch.setattr(Machine, "_cpu", SimpleNamespace(percent=lambda: 12.0))
        monkeypatch.setattr(Machine, "_thermometer", SimpleNamespace(celsius=lambda: 54.0))

    def test_a_mac_is_read_with_the_temperature_as_it_was_last_read(self, ioreg, monkeypatch):
        ioreg(IOREG_FULL)
        assert Machine.read().cpu_temperature == 54.0
        ioreg(returncode=1)
        assert Machine.read().cpu_temperature == 54.0, "with or without a GPU reading"
        monkeypatch.setattr(Machine, "_thermometer", SimpleNamespace(celsius=lambda: None))
        assert Machine.read().cpu_temperature is None

    def test_a_mac_is_read_with_its_gpu_and_what_the_gpu_holds_of_the_machines_memory(self, ioreg, monkeypatch):
        ioreg(IOREG_FULL)
        monkeypatch.setattr(Platform, "memory_bytes", lambda: 8 * 536870912)
        reading = Machine.read()
        assert (reading.cpu, reading.gpu, reading.gpu_memory) == (12.0, 42, 536870912)
        assert reading.gpu_memory_share == pytest.approx(0.125), "of all the memory, not of what the GPU has allocated (a quarter)"
        assert (reading.facts.model, reading.facts.gpu_cores) == ("Apple M2 Max", 30)

    def test_a_gpu_holding_more_than_the_memory_reads_fills_its_bar_and_no_more(self, ioreg, monkeypatch):
        ioreg(IOREG_FULL)
        monkeypatch.setattr(Platform, "memory_bytes", lambda: 536870912 // 2)
        assert Machine.read().gpu_memory_share == 1.0

    def test_memory_that_cannot_be_read_leaves_the_bar_empty(self, ioreg, monkeypatch):
        ioreg(IOREG_FULL)
        monkeypatch.setattr(Platform, "memory_bytes", lambda: 0)
        reading = Machine.read()
        assert (reading.gpu_memory, reading.gpu_memory_share) == (536870912, 0.0)

    def test_a_gpu_that_states_no_memory_holds_none(self, ioreg):
        ioreg(IOREG_STATS_ALONE)
        reading = Machine.read()
        assert (reading.gpu, reading.gpu_memory, reading.gpu_memory_share) == (95, 0, 0.0)

    @pytest.mark.parametrize("answer", [dict(stdout=IOREG_NO_STATS), dict(returncode=1)])
    def test_a_mac_whose_gpu_says_nothing_is_read_by_its_cpu_alone(self, ioreg, answer):
        ioreg(**answer)
        reading = Machine.read()
        assert (reading.cpu, reading.gpu, reading.facts.model) == (12.0, None, "")

    def test_a_linux_server_is_read_by_its_cpu_alone(self, ioreg, monkeypatch):
        monkeypatch.setattr(Platform, "current", lambda: Platform.LINUX)
        monkeypatch.setattr(Machine, "_thermometer", SimpleNamespace(celsius=lambda: pytest.fail("asked a thermometer on Linux")))
        reading = Machine.read()
        assert (reading.cpu, reading.gpu, reading.facts.model) == (12.0, None, "") and not ioreg.calls
        assert reading.cpu_temperature is None
