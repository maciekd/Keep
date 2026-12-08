"""The computer the server runs on: what it is — the chip, its cores, its memory — and how busy
and how warm it is at the moment of asking.

On a Mac the chip's name, the GPU's cores and the GPU's load come from one `ioreg` call (the
IOAccelerator and its PerformanceStatistics), and the temperature from the `macmon` tool where
it is installed; elsewhere there is no GPU or temperature to read and a machine goes by its CPU
and memory alone. Kept between two readings are the CPU's clock (`CpuMeter`) and the last
temperature (`Thermometer`), which takes too long to read while somebody waits."""
import json
import os
import re
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import psutil

from common import Platform
from common.logging import info, trace

GPU_MODEL, GPU_CORES = "_model", "_gpu_core_count"      # beside the statistics in a GPU reading
GPU_USAGE = "Device Utilization %"
GPU_MEMORY_IN_USE, GPU_MEMORY_ALLOCATED = "In use system memory", "Alloc system memory"


@dataclass(frozen=True)
class Facts:
    model: str          # "Apple M4 Max"; empty where no GPU says what the chip is
    gpu_cores: int      # 0 with no model
    cpu_cores: int
    memory_gb: int      # 0 when it cannot be read


@dataclass(frozen=True)
class Reading:
    facts: Facts
    cpu: float                      # percent of all cores
    gpu: Optional[int]              # percent; None where there is no GPU to read
    gpu_memory: int                 # bytes in use
    gpu_memory_share: float         # of the machine's memory, which a Mac's GPU shares with the CPU, 0..1
    cpu_temperature: Optional[float] = None    # °C; None where it cannot be read, or has not been yet


def read_gpu() -> Optional[dict]:
    """The GPU's PerformanceStatistics by their own names, with the chip's name and the GPU's
    core count beside them (`GPU_MODEL`, `GPU_CORES`) where ioreg states them. None off a Mac
    and when ioreg fails."""
    if not Platform.is_mac():
        return None
    try:
        result = subprocess.run(["ioreg", "-r", "-d", "1", "-c", "IOAccelerator"],
                                capture_output=True, text=True, timeout=5)
        if result.returncode != 0:
            return None
        output = result.stdout
        data = {}
        stats = re.search(r'"PerformanceStatistics"\s*=\s*\{([^}]+)\}', output)
        if stats:
            data.update((key, int(value)) for key, value in re.findall(r'"([^"]+)"\s*=\s*(\d+)', stats.group(1)))
        model = re.search(r'"model"\s*=\s*"([^"]+)"', output)
        if model:
            data[GPU_MODEL] = model.group(1)
        cores = re.search(r'"gpu-core-count"\s*=\s*(\d+)', output)
        if cores:
            data[GPU_CORES] = int(cores.group(1))
        return data
    except Exception as e:
        trace(f"Machine: reading the GPU from ioreg failed: {e}")
        return None


def facts(gpu: Optional[dict] = None) -> Facts:
    """What the machine is, the chip named by a GPU reading when there is one."""
    gpu = gpu or {}
    return Facts(gpu.get(GPU_MODEL, ""), gpu.get(GPU_CORES, 0), os.cpu_count() or 0, Platform.memory_gb())


class CpuMeter:
    """The CPU's load over the time since it was last asked — the seconds between two askings
    of a screen that is watching. The first answer after a pause is the average over the pause,
    and the very first the average since boot: a kernel counts CPU time in steps of up to a
    second, so no wait short enough to answer within would measure anything."""

    REPEAT_SECONDS = 0.5    # asked again sooner, the last answer stands: two screens asking at once

    def __init__(self):
        self._lock = threading.Lock()
        self._at = 0.0
        self._times: Tuple[float, float] = (0.0, 0.0)
        self._percent = 0.0

    def percent(self) -> float:
        with self._lock:
            now = time.monotonic()
            if self._at and now - self._at < self.REPEAT_SECONDS:
                return self._percent
            (busy_before, total_before), self._times = self._times, self._busy_and_total()
            self._at = now
            busy, total = self._times[0] - busy_before, self._times[1] - total_before
            if total > 0:
                self._percent = min(100.0, max(0.0, 100.0 * busy / total))
            return self._percent

    @staticmethod
    def _busy_and_total() -> Tuple[float, float]:
        """CPU seconds since boot over all cores: those spent working, and all of them."""
        times = psutil.cpu_times()
        total = sum(times)
        return total - times.idle - getattr(times, "iowait", 0.0), total


class NoTemperature(Exception):
    """Why the machine's temperature cannot be read, in words a dashboard can show."""


MACMON_SECONDS = 15
MACMON_HINT = ("install with `brew install macmon`, or download the binary from "
               "https://github.com/vladkens/macmon/releases and put it in ~/bin")


def find_macmon() -> Optional[str]:
    """The `macmon` tool on the PATH or in ~/bin; None when it is not installed."""
    path = shutil.which("macmon")
    if not path:
        home_bin = Path.home() / "bin" / "macmon"
        if home_bin.exists():
            path = str(home_bin)
    return path


def read_temperatures() -> Tuple[float, float]:
    """The CPU's and the GPU's temperature in °C, from one sample of macmon — which needs no
    sudo and takes about a second. Raises NoTemperature off a Mac, without macmon and when it
    gives no reading."""
    if not Platform.is_mac():
        raise NoTemperature(f"no temperature reading on {Platform.label()}")
    macmon = find_macmon()
    if not macmon:
        raise NoTemperature("macmon not found (brew install macmon)")
    try:
        result = subprocess.run([macmon, "pipe", "-s", "1", "-i", "1000"],
                                capture_output=True, text=True, timeout=MACMON_SECONDS)
    except (OSError, subprocess.SubprocessError) as e:
        raise NoTemperature(f"macmon did not run ({e})")
    if result.returncode != 0:
        trace(f"Machine: macmon rc={result.returncode}: {result.stderr.strip()[:200]}")
        raise NoTemperature(f"macmon failed (rc={result.returncode})")
    output = result.stdout.strip()
    if not output:
        raise NoTemperature("macmon returned no data")
    try:
        temp = json.loads(output.splitlines()[-1]).get("temp", {})
        return float(temp.get("cpu_temp_avg", 0.0)), float(temp.get("gpu_temp_avg", 0.0))
    except (ValueError, TypeError, AttributeError) as e:
        raise NoTemperature(f"macmon's answer could not be read ({e})")


class Thermometer:
    """The CPU's temperature for whoever asks often: a reading takes macmon a second, so an
    asking is answered with the last one and starts the next on a thread of its own when that
    one is older than REFRESH_SECONDS. None until the first is in, when none can be had, and
    once the last is older than STALE_SECONDS — nobody has asked, or the readings stopped."""

    REFRESH_SECONDS = 10.0
    STALE_SECONDS = 60.0

    def __init__(self):
        self._lock = threading.Lock()
        self._celsius: Optional[float] = None
        self._read_at = 0.0
        self._asked_at = 0.0        # when the last reading was started, whether it gave one or not
        self._reading = False
        self._trouble = ""          # why the last reading gave none, logged when it changes

    def celsius(self) -> Optional[float]:
        with self._lock:
            now = time.monotonic()
            if not self._reading and (not self._asked_at or now - self._asked_at >= self.REFRESH_SECONDS):
                self._reading, self._asked_at = True, now
                threading.Thread(target=self._read, daemon=True, name="Thermometer").start()
            fresh = self._celsius is not None and now - self._read_at <= self.STALE_SECONDS
            return self._celsius if fresh else None

    def _read(self):
        celsius, trouble = None, ""
        try:
            cpu, _ = read_temperatures()
            if cpu > 0:
                celsius = cpu
            else:
                trouble = "macmon reports no CPU temperature"
        except NoTemperature as e:
            trouble = str(e)
        except Exception as e:
            trouble = f"reading the temperature failed ({e})"
        with self._lock:
            if celsius is not None:
                self._celsius, self._read_at = celsius, time.monotonic()
            if trouble != self._trouble:
                self._trouble = trouble
                info(f"Machine: no CPU temperature for the dashboards — {trouble}" if trouble
                     else f"Machine: the CPU temperature is read again ({celsius:.0f}°C)")
            self._reading = False


_cpu = CpuMeter()
_thermometer = Thermometer()


def read() -> Reading:
    """The machine as it stands now, with the temperature as it was last read. Blocks for one
    ioreg call on a Mac — never on an event loop."""
    gpu = read_gpu()
    cpu = _cpu.percent()
    temperature = _thermometer.celsius() if Platform.is_mac() else None
    if not gpu or GPU_USAGE not in gpu:
        return Reading(facts(gpu), cpu, None, 0, 0.0, temperature)
    in_use, memory = gpu.get(GPU_MEMORY_IN_USE, 0), Platform.memory_bytes()
    return Reading(facts(gpu), cpu, gpu[GPU_USAGE], in_use, min(1.0, in_use / memory) if memory > 0 else 0.0, temperature)
