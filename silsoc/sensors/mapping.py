"""Pure mapping from a SensorReading to the world's Environment (handoff 4.4).

Safeguard 2 (no perpetual motion): inflow must never depend on the simulation's own
power draw. Enforced structurally: the mapping reads ONLY the fields in INPUT_FIELDS,
and gpu_power_w / gpu_power_limit_w are not among them (tests check both).

Two inputs CAN be driven by the simulation itself:
  - battery_pct: on battery, our own load (and any side workers) drains the battery.
  - gpu_temp_c: our own GPU work, and CPU work through shared laptop heat pipes, heats the GPU.
Krish confirmed both ON (2026-12-22): the world feels the laptop's real strain,
including the strain it causes. Both are negative feedback (more compute -> less
inflow / slower cooling), never perpetual motion, and every reading is recorded in
the trace. The switches remain so that "coupling off" can be run as a separate
experimental condition. See DESIGN_STATUS.md.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass

from silsoc import _core

INPUT_FIELDS = ("ac_online", "battery_pct", "battery_saver", "power_mode", "gpu_temp_c")


@dataclass(frozen=True)
class InflowMapping:
    # Inflow on battery at 100% charge, as a fraction of on-charger inflow.
    battery_max: float = 0.6
    # Use the battery level (True: inflow = battery_max * pct/100; False: battery_max flat).
    use_battery_level: bool = True
    # Effective power mode factors, indexed by mode 0..6
    # (BatterySaver, BetterBattery, Balanced, HighPerformance, MaxPerformance, GameMode, MixedReality).
    mode_factors: tuple = (0.5, 0.75, 0.9, 1.0, 1.0, 1.0, 1.0)
    unknown_mode_factor: float = 0.9
    saver_cap: float = 0.5           # battery saver on: inflow factor at most this
    # Heat shedding from real GPU temperature: 1 at or below temp_ref_c, falling
    # linearly to shed_min at temp_hot_c.
    use_gpu_temperature: bool = True
    temp_ref_c: float = 50.0
    temp_hot_c: float = 87.0
    shed_min: float = 0.5

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)

    @classmethod
    def from_json(cls, s: str) -> "InflowMapping":
        d = json.loads(s)
        d["mode_factors"] = tuple(d["mode_factors"])
        return cls(**d)


def scales(reading, m: InflowMapping) -> tuple[float, float]:
    """Returns (inflow_scale, shed_scale). Reads only INPUT_FIELDS of `reading`."""
    ac = reading.ac_online
    pct = reading.battery_pct
    saver = reading.battery_saver
    mode = reading.power_mode
    temp = reading.gpu_temp_c

    # Power source.
    if ac == 0:
        level = 1.0 if (not m.use_battery_level or math.isnan(pct)) else max(0.0, min(pct, 100.0)) / 100.0
        source = m.battery_max * level
    else:  # 1 or unknown: treat as on mains
        source = 1.0

    # Power mode and battery saver.
    factor = m.mode_factors[mode] if 0 <= mode < len(m.mode_factors) else m.unknown_mode_factor
    if saver == 1:
        factor = min(factor, m.saver_cap)
    inflow = source * factor

    # Heat shedding.
    shed = 1.0
    if m.use_gpu_temperature and not math.isnan(temp) and m.temp_hot_c > m.temp_ref_c:
        x = (temp - m.temp_ref_c) / (m.temp_hot_c - m.temp_ref_c)
        shed = 1.0 - max(0.0, min(1.0, x)) * (1.0 - m.shed_min)
    return inflow, shed


def to_environment(reading, m: InflowMapping) -> "_core.Environment":
    inflow, shed = scales(reading, m)
    return _core.Environment(inflow_scale=inflow, shed_scale=shed)
