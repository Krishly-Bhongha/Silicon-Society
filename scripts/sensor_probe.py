"""Print live laptop sensor readings and the world Environment they map to.

Run: python scripts/sensor_probe.py [seconds]
Try unplugging the charger or changing the Windows power mode while it runs.
"""

import sys
import time

from silsoc.sensors import POWER_MODES, InflowMapping, scales
from silsoc.sensors.live import LiveSensors


def main() -> None:
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0
    m = InflowMapping()
    print(f"{'AC':>3} {'batt%':>6} {'saver':>5} {'mode':>16} {'gpuC':>5} {'gpuW':>6} {'limW':>5} | "
          f"{'inflow':>6} {'shed':>5}")
    with LiveSensors(period_s=0.1) as s:
        end = time.time() + seconds
        while time.time() < end:
            r = s.latest()
            inflow, shed = scales(r, m)
            mode = POWER_MODES.get(r.power_mode, "unknown")
            print(f"{r.ac_online:>3} {r.battery_pct:>6.0f} {r.battery_saver:>5} {mode:>16} "
                  f"{r.gpu_temp_c:>5.0f} {r.gpu_power_w:>6.1f} {r.gpu_power_limit_w:>5.0f} | "
                  f"{inflow:>6.3f} {shed:>5.2f}")
            time.sleep(1.0)


if __name__ == "__main__":
    main()
