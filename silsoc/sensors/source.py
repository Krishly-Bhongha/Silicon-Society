"""Where a run gets its per-tick Environment: live sensors, a replayed trace, or a script.

All three share one interface, so the run loop never knows which it is using:

    env = feed.environment(tick)   # also records the reading if a recorder is attached
"""

from __future__ import annotations

from typing import Callable

from silsoc import _core
from silsoc.sensors.mapping import InflowMapping, scales
from silsoc.sensors.readings import SensorReading
from silsoc.sensors.trace import TraceRecorder, TraceReplayer


class EnvironmentFeed:
    def __init__(self, reading_for_tick: Callable[[int], SensorReading], mapping: InflowMapping,
                 recorder: TraceRecorder | None = None) -> None:
        self._read = reading_for_tick
        self.mapping = mapping
        self.recorder = recorder

    def environment(self, tick: int) -> "_core.Environment":
        reading = self._read(tick)
        inflow, shed = scales(reading, self.mapping)
        if self.recorder is not None:
            self.recorder.record(tick, reading, inflow, shed)
        return _core.Environment(inflow_scale=inflow, shed_scale=shed)

    # ---- constructors ----
    @classmethod
    def live(cls, sensors, mapping: InflowMapping, recorder: TraceRecorder | None = None):
        """sensors: a silsoc.sensors.live.LiveSensors. Always attach a recorder for real runs."""
        return cls(lambda _t: sensors.latest(), mapping, recorder)

    @classmethod
    def replay(cls, trace: TraceReplayer, mapping: InflowMapping | None = None,
               recorder: TraceRecorder | None = None):
        """Replays recorded readings. mapping=None uses the recorded mapping (exact replay);
        pass a different mapping to study the same laptop history under other rules."""
        if mapping is None:
            trace.verify_mapping()
        return cls(trace.reading, mapping or trace.mapping, recorder)

    @classmethod
    def scripted(cls, fn: Callable[[int], SensorReading], mapping: InflowMapping,
                 recorder: TraceRecorder | None = None):
        return cls(fn, mapping, recorder)
