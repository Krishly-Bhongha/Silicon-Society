"""Sensor traces: record every tick's raw reading, replay a run exactly (safeguard 1).

A trace stores the RAW readings plus the Environment they mapped to, and the mapping
parameters in the file metadata. Replay re-applies the stored mapping and checks it
reproduces the stored Environment exactly, which detects silent changes to the
mapping code between recording and replay.

Runs are one live world at a time (confirmed 2026-12-22). A recorded trace can then
drive any number of REPLAYS: the exact reproduction of the run, the same laptop
history under other seeds, and the null-model baselines (random or test-only
scripted policies) that run on spare CPU cores. Replays read only this file, so
they can never affect the live world's state.
"""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from silsoc.sensors.mapping import InflowMapping, scales
from silsoc.sensors.readings import FIELDS, SensorReading

_META_KEY = b"silsoc.trace"


class TraceRecorder:
    def __init__(self, mapping: InflowMapping, meta: dict | None = None) -> None:
        self.mapping = mapping
        self.meta = dict(meta or {})
        self._cols: dict[str, list] = {k: [] for k in ["tick", *FIELDS, "inflow_scale", "shed_scale"]}

    def record(self, tick: int, reading: SensorReading, inflow_scale: float, shed_scale: float) -> None:
        c = self._cols
        if c["tick"] and tick != c["tick"][-1] + 1:
            raise ValueError(f"trace ticks must be consecutive: got {tick} after {c['tick'][-1]}")
        c["tick"].append(tick)
        for k, v in reading.to_row().items():
            c[k].append(v)
        c["inflow_scale"].append(inflow_scale)
        c["shed_scale"].append(shed_scale)

    def __len__(self) -> int:
        return len(self._cols["tick"])

    def last_scales(self) -> tuple[float, float]:
        return self._cols["inflow_scale"][-1], self._cols["shed_scale"][-1]

    @classmethod
    def resume(cls, path: str | Path, next_tick: int) -> "TraceRecorder":
        """Continue a saved trace from `next_tick` (a resumed run); later rows, recorded
        after the checkpoint being resumed, are dropped."""
        table = pq.read_table(path)
        meta = json.loads(table.schema.metadata[_META_KEY])
        rec = cls(InflowMapping.from_json(meta.pop("mapping")), meta)
        rec._cols = table.slice(0, next_tick).to_pydict()
        if len(rec) and rec._cols["tick"] != list(range(next_tick)):
            raise ValueError(f"trace does not cover ticks 0..{next_tick - 1}")
        return rec

    def save(self, path: str | Path) -> None:
        table = pa.table(self._cols)
        meta = {"mapping": self.mapping.to_json(), **{k: str(v) for k, v in self.meta.items()}}
        table = table.replace_schema_metadata({_META_KEY: json.dumps(meta).encode()})
        pq.write_table(table, path, compression="zstd")


class TraceReplayer:
    def __init__(self, path: str | Path) -> None:
        table = pq.read_table(path)
        meta = json.loads(table.schema.metadata[_META_KEY])
        self.mapping = InflowMapping.from_json(meta.pop("mapping"))
        self.meta = meta
        cols = table.to_pydict()
        self.first_tick = cols["tick"][0] if cols["tick"] else 0
        self._readings = [SensorReading(**{k: cols[k][i] for k in FIELDS}) for i in range(len(cols["tick"]))]
        self._env = list(zip(cols["inflow_scale"], cols["shed_scale"]))

    def __len__(self) -> int:
        return len(self._readings)

    def reading(self, tick: int) -> SensorReading:
        return self._readings[tick - self.first_tick]

    def recorded_scales(self, tick: int) -> tuple[float, float]:
        return self._env[tick - self.first_tick]

    def verify_mapping(self) -> None:
        """Raise if today's mapping code no longer reproduces the recorded Environment."""
        for i, r in enumerate(self._readings):
            if scales(r, self.mapping) != self._env[i]:
                raise RuntimeError(f"mapping changed since recording (first mismatch at row {i})")
