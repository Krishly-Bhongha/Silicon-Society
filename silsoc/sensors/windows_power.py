"""Windows power sensors via ctypes (no extra dependencies).

- GetSystemPowerStatus (kernel32): charger, battery level, battery saver.
- Effective power mode notifications (powrprof, Windows 10 1809+): the mode the OS is
  actually applying (slider position combined with battery saver, game mode, ...).
"""

from __future__ import annotations

import ctypes
import sys
import threading

from silsoc.sensors.readings import UNKNOWN

IS_WINDOWS = sys.platform == "win32"


class _SYSTEM_POWER_STATUS(ctypes.Structure):
    _fields_ = [
        ("ACLineStatus", ctypes.c_ubyte),
        ("BatteryFlag", ctypes.c_ubyte),
        ("BatteryLifePercent", ctypes.c_ubyte),
        ("SystemStatusFlag", ctypes.c_ubyte),
        ("BatteryLifeTime", ctypes.c_ulong),
        ("BatteryFullLifeTime", ctypes.c_ulong),
    ]


_NO_SYSTEM_BATTERY = 128  # BatteryFlag bit
_UNKNOWN_BYTE = 255


def read_power_status() -> tuple[int, float, int]:
    """Returns (ac_online, battery_pct, battery_saver). Unknowns are -1 / nan."""
    if not IS_WINDOWS:
        return UNKNOWN, float("nan"), UNKNOWN
    s = _SYSTEM_POWER_STATUS()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s)):
        return UNKNOWN, float("nan"), UNKNOWN
    ac = UNKNOWN if s.ACLineStatus == _UNKNOWN_BYTE else int(s.ACLineStatus)
    no_battery = s.BatteryFlag != _UNKNOWN_BYTE and (s.BatteryFlag & _NO_SYSTEM_BATTERY)
    pct = (float("nan") if no_battery or s.BatteryLifePercent == _UNKNOWN_BYTE
           else float(s.BatteryLifePercent))
    if no_battery and ac == UNKNOWN:
        ac = 1  # desktop: always on mains
    return ac, pct, int(s.SystemStatusFlag & 1)


_CALLBACK = ctypes.WINFUNCTYPE(None, ctypes.c_int, ctypes.c_void_p) if IS_WINDOWS else None
_EFFECTIVE_POWER_MODE_V2 = 2


class EffectivePowerModeWatcher:
    """Keeps the latest effective power mode. Windows calls back on a system thread
    immediately after registration and again whenever the mode changes."""

    def __init__(self) -> None:
        self._mode = UNKNOWN
        self._lock = threading.Lock()
        self._handle = ctypes.c_void_p()
        self._cb = None  # must stay referenced while registered, or Windows calls freed memory
        if not IS_WINDOWS:
            return
        try:
            fn = ctypes.windll.powrprof.PowerRegisterForEffectivePowerModeNotifications
        except (AttributeError, OSError):
            return  # older Windows: mode stays unknown
        self._cb = _CALLBACK(self._on_change)
        hr = fn(_EFFECTIVE_POWER_MODE_V2, self._cb, None, ctypes.byref(self._handle))
        if hr != 0:
            self._cb = None

    def _on_change(self, mode: int, _context) -> None:
        with self._lock:
            self._mode = int(mode)

    @property
    def mode(self) -> int:
        with self._lock:
            return self._mode

    def close(self) -> None:
        if self._cb is not None and self._handle:
            ctypes.windll.powrprof.PowerUnregisterFromEffectivePowerModeNotifications(self._handle)
            self._cb = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
