"""NVIDIA GPU sensors via NVML (package nvidia-ml-py, imported as pynvml)."""

from __future__ import annotations

import math


class NvmlReader:
    """Reads temperature, power draw and enforced power limit of one GPU.
    If NVML or the GPU is unavailable, every value is nan (the run still works)."""

    def __init__(self, index: int = 0) -> None:
        self._nvml = None
        self._dev = None
        try:
            import pynvml

            pynvml.nvmlInit()
            self._dev = pynvml.nvmlDeviceGetHandleByIndex(index)
            self._nvml = pynvml
        except Exception:
            self._nvml = None

    @property
    def available(self) -> bool:
        return self._nvml is not None

    def read(self) -> tuple[float, float, float]:
        """Returns (temperature C, power draw W, enforced power limit W)."""
        if self._nvml is None:
            return math.nan, math.nan, math.nan
        n, d = self._nvml, self._dev
        out = []
        for call in (
            lambda: float(n.nvmlDeviceGetTemperature(d, n.NVML_TEMPERATURE_GPU)),
            lambda: n.nvmlDeviceGetPowerUsage(d) / 1000.0,
            lambda: n.nvmlDeviceGetEnforcedPowerLimit(d) / 1000.0,
        ):
            try:
                out.append(call())
            except Exception:
                out.append(math.nan)
        return out[0], out[1], out[2]

    def close(self) -> None:
        if self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            finally:
                self._nvml = None
