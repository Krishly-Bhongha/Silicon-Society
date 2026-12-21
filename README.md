# Silicon Society

A closed computational world where agents with their own neural networks survive by
turning laptop-coupled energy into compute, paying the real FLOPs their brains use.
Research question: how do intelligence, cooperation, competition and economic organization
emerge when computation itself is scarce?

- Design: `IMPLEMENTATION_HANDOFF.md`. Decisions since then (take precedence): `DESIGN_STATUS.md`.
- One live world per run; replication by repeating runs with different seeds.
- The world's weather follows the laptop: charger, battery level, Windows power mode,
  battery saver, GPU temperature. Every tick's readings are recorded, so any run replays exactly.

## Setup (Windows, PowerShell)

Requires Python 3.11+ and Visual Studio Build Tools 2022 (C++ workload).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install scikit-build-core nanobind cmake ninja
pip install torch --index-url https://download.pytorch.org/whl/cu128   # RTX 50-series needs cu128+
pip install -e ".[dev,sensors]" --no-build-isolation
```

Always activate the venv first: editing a `.cpp` file triggers an automatic rebuild on the next
`import silsoc`, and that rebuild needs the venv's `cmake` on PATH.

## Checks

```powershell
python -m pytest -q                  # all tests
python scripts/check_cuda.py         # GPU sanity check
python scripts/sensor_probe.py 30    # live laptop sensors -> world inflow (try unplugging)
```

## Layout so far

| Path | What it is |
| --- | --- |
| `sim/` | C++20 simulator: RNG, host graph, energy, heat, agent bodies, compute shares |
| `sim/bindings/` | nanobind module `silsoc._core` (thin translation layer only) |
| `silsoc/sensors/` | Windows power + NVML readers, inflow mapping, trace record/replay |
| `tests/` | pytest suite: conservation, determinism, calibration, replay |
| `scripts/` | GPU check, sensor probe |

## Tick protocol

```
world.think()          # agents spend compute on pending decisions (slow thinking)
...brains + actions... # decided agents act; spare compute can go to learning
world.tick(env)        # physics: reclaims, drain, wear, death, migration, inflow, heat
```
