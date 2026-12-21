"""One snapshot of the laptop's physical state. Raw values only, no interpretation."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields

# Windows EFFECTIVE_POWER_MODE values (powrprof.h, EFFECTIVE_POWER_MODE_V2).
POWER_MODES = {
    0: "BatterySaver",
    1: "BetterBattery",
    2: "Balanced",
    3: "HighPerformance",
    4: "MaxPerformance",
    5: "GameMode",
    6: "MixedReality",
}
UNKNOWN = -1


@dataclass(frozen=True)
class SensorReading:
    ac_online: int = UNKNOWN          # 1 charger plugged in, 0 on battery, -1 unknown
    battery_pct: float = math.nan     # 0..100, nan if unknown / no battery
    battery_saver: int = UNKNOWN      # 1 Windows battery saver on, 0 off
    power_mode: int = UNKNOWN         # Windows effective power mode, see POWER_MODES
    gpu_temp_c: float = math.nan      # NVML GPU core temperature
    gpu_power_w: float = math.nan     # NVML GPU power draw: LOGGED ONLY, never an input
    gpu_power_limit_w: float = math.nan  # NVML enforced power limit
    wall_time: float = math.nan       # time.time() when sampled (provenance only)

    def to_row(self) -> dict:
        return asdict(self)

    @classmethod
    def from_row(cls, row: dict) -> "SensorReading":
        return cls(**{f.name: row[f.name] for f in fields(cls)})


FIELDS = [f.name for f in fields(SensorReading)]
