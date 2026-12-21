"""Live sensor sampling in a background thread.

The tick loop must never wait on hardware: a daemon thread refreshes a cached
SensorReading every `period_s`, and latest() returns the cache instantly. Which
reading a given tick sees therefore depends on wall-clock timing: live runs are not
reproducible by themselves. That is why every tick's reading goes into the trace,
and reproduction always replays the trace (silsoc.sensors.trace).
"""

from __future__ import annotations

import threading
import time

from silsoc.sensors.nvml_reader import NvmlReader
from silsoc.sensors.readings import SensorReading
from silsoc.sensors.windows_power import EffectivePowerModeWatcher, read_power_status


def sample_once(nvml: NvmlReader, mode: EffectivePowerModeWatcher) -> SensorReading:
    ac, pct, saver = read_power_status()
    temp, power, limit = nvml.read()
    return SensorReading(
        ac_online=ac,
        battery_pct=pct,
        battery_saver=saver,
        power_mode=mode.mode,
        gpu_temp_c=temp,
        gpu_power_w=power,
        gpu_power_limit_w=limit,
        wall_time=time.time(),
    )


class LiveSensors:
    def __init__(self, period_s: float = 0.1, gpu_index: int = 0) -> None:
        self._nvml = NvmlReader(gpu_index)
        self._mode = EffectivePowerModeWatcher()
        self._period = period_s
        self._latest = sample_once(self._nvml, self._mode)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="silsoc-sensors", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(self._period):
            r = sample_once(self._nvml, self._mode)
            with self._lock:
                self._latest = r

    def latest(self) -> SensorReading:
        with self._lock:
            return self._latest

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2)
        self._mode.close()
        self._nvml.close()

    def __enter__(self) -> "LiveSensors":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
