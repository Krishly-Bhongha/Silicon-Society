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
python scripts/benchmark_loop.py     # full loop with brains: ticks/s, agent-steps/s, phase split
python scripts/benchmark_loop.py --learn --agents 50 500   # with PPO learning, GPU memory logged
python -c "from silsoc.brains.flops import table; print(table())"   # FLOPs per decision
```

## Layout so far

| Path | What it is |
| --- | --- |
| `sim/` | C++20 simulator: RNG, host graph, energy, heat, agent bodies, compute shares |
| `sim/bindings/` | nanobind module `silsoc._core` (thin translation layer only) |
| `silsoc/sensors/` | Windows power + NVML readers, inflow mapping, trace record/replay |
| `silsoc/env.py` | `SiliconEnv`: one live world + feed, batched observation/action buffers |
| `silsoc/analysis/baselines.py` | Null-model policies (random, scripted forager), comparison only |
| `silsoc/brains/` | Per-agent brains batched by spec (CUDA graphs), analytic FLOP counter, `BrainPool` policy |
| `silsoc/genome.py` | The heritable part of an agent: brain spec, reward weights, learning rate, mutation scale, reproduction mode, kin tag; lineage ids |
| `silsoc/evolution/` | Inheritance with mutation (Lamarckian weights, brain resizing per gate), lineage and diversity measures |
| `silsoc/learning/` | Per-agent recurrent PPO, rollouts per decision, budget gate paying updates from shares, `Learner` loop |
| `tests/` | pytest suite: conservation, determinism, calibration, replay |
| `scripts/` | GPU check, sensor probe |

## Tick protocol

```
world.think()          # agents spend compute on pending decisions (slow thinking);
                       # agents starting a decision get a fresh observation snapshot
...policy...           # decided agents' actions are written into the action buffers
world.apply_actions()  # one call applies all of them
world.tick(env)        # physics: harvests/gifts/reclaims/strikes/births resolved simultaneously,
                       # drain, wear, death, migration, inflow, heat
```

`SiliconEnv.step(policy)` does all four.
