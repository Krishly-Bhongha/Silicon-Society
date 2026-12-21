# Silicon Society: implementation hand-off for Claude Code

Version: 2026-12-21. Owner: Krish.
Full design reasoning (living doc): https://claude.ai/artifact/AAyKzRZLgyeMt4kci4axAT
This file supersedes `decisions.md`.

> **Precedence (added 2026-12-22):** decisions made after this hand-off are recorded in
> `DESIGN_STATUS.md`, which takes precedence where the two differ. Notable changes:
> one live world per run (no lockstep replicas; replication by repeated seeds),
> laptop coupling via battery level and GPU temperature confirmed ON, sites
> interpreted as hosts with agent-buildable links later, and the CPU core layout.

---

## 0. How to use this file (read first, Claude Code)

- Krish has **explicitly asked to start implementation**. The design phase is closed for everything marked **Confirmed** below.
- Krish is working in **learning mode**. That means:
  - Build in small steps. Before each step, explain what it does and why, in a few sentences.
  - Leave the conceptually important parts (the energy/compute accounting, the PPO update, the chemistry rules) for Krish to write where the mode asks for human contributions, with clear TODOs, hints and the tests that must pass.
  - After each step, show how to run it and what output to expect.
- Treat **Proposed** items as defaults you may implement, but say so when you do, and ask Krish before turning one into a hard dependency.
- Treat **Open** items as undecided: implement behind a config flag or leave a stub, and ask Krish **one question at a time** when one blocks progress.
- Never implement anything in **Rejected**.
- Keep a `DESIGN_STATUS.md` in the repo with four lists (Confirmed, Proposed, Open, Rejected) and update it whenever a decision changes.

## 1. Krish's standing instructions (apply throughout)

1. Be technically rigorous and willing to disagree. For every significant proposal: how it works, alternatives, limitations and failure modes, computational cost, what is established research versus speculation, and a recommendation with reasons.
2. Do not exaggerate what neural networks or RL can do. Do not equate model size with intelligence.
3. **Never disguise hardcoded behaviour as emergent intelligence.** Agents' behaviour must come from learning and evolution. The world may have physics (designed rules); agents may not have scripted strategies.
4. Maintain the Confirmed / Proposed / Open / Rejected distinction.
5. Ask one important question at a time, not questionnaires.
6. Reproducibility, profiling, testing and experimental data collection are first-class requirements.
7. Design around the agents and the research question, not visual appeal.

## 2. The project in one paragraph

Silicon Society is a closed computational world running on Krish's laptop. About 50 autonomous agents with their own neural networks survive by turning real energy into real compute. Thinking, messaging and learning cost them the actual FLOPs their brains use, paid from a fixed per-tick budget. Anything social or technological they develop (trade, settlements, records, infrastructure) must pay for itself. **Research question: how do intelligence, cooperation, competition and economic organization emerge when computation itself is scarce?**

## 3. Hardware and platform

| Item | Value |
| --- | --- |
| CPU | AMD Ryzen 7, 8 cores, up to 7 for the project |
| RAM | 16 GB |
| GPU | NVIDIA RTX 5050 Laptop, 8 GB, 2,560 CUDA cores, 128-bit bus, TGP 50 to 115 W depending on model |
| Disk | ~100 GB free |
| OS | **Windows** |
| External LLMs | None. No LLM inference anywhere. |

Platform notes (verify on the machine):
- RTX 50-series (Blackwell) needs a PyTorch build with CUDA 12.8 or newer. Check `torch.cuda.get_device_capability()` and that a tiny CUDA op runs.
- Live sensors are Windows-side: run natively on Windows. If WSL2 is used, NVML works inside WSL2 but Win32 power APIs do not, so a small Windows-side reader process would have to pass them in.
- Laptops throttle on long runs: checkpoint often, and make resumption deterministic.

## 4. Confirmed decisions (all by Krish, 2026-12-21)

### 4.1 Compute is real
- Agents pay the **analytic FLOP count** of everything their brain does: each forward pass (decision), extra thinking steps, message encoding/reading, memory reads/writes, and every learning update.
- FLOPs are counted from the architecture (deterministic), **not timed** (timing is noisy and breaks reproducibility).
- The world has a fixed per-tick FLOP budget **B**. Total agent compute per tick can never exceed B.

### 4.2 Compute ownership
- Compute credits are **permanent shares** of B. Holding X% of all shares gives X% of B every tick.
- The share supply is **closed**: issued once at world creation; shares are never minted later.
- **Capacity expires each tick**, as a real CPU's does. Unused cycles are lost; they cannot be banked.
- If an agent's per-tick allocation is smaller than one forward pass of its brain, the computation spans several ticks and the agent acts every k ticks (k = brain cost / allocation). This is slow thinking, not banking. (Mechanism proposed; principle confirmed.)

### 4.3 Compute cycle (how compute is lost and recirculates)
1. Using compute burns energy.
2. Hardware wears without maintenance (see wear, 4.5).
3. Worn-out compute, and **all shares of a dead agent**, become **unowned salvage at a site** (where the agent was, or scattered nearby). Nobody receives it directly.
4. Salvage must be **reclaimed** by an agent present at that site, at a limited rate per tick, paying energy and time, possibly in competition.
5. (Later stage) corruption hazards can drain an infected agent's compute into salvage.
- Total compute (owned + salvage) stays exactly B.

### 4.4 Energy comes from the laptop (live coupling)
- World energy inflow follows **live laptop sensors**:
  - Charger plugged in or not, battery level: Win32 `GetSystemPowerStatus`.
  - Effective power mode: Windows effective power mode notifications.
  - GPU temperature, power limit, power draw: NVML (e.g. `pynvml`).
  - Ryzen CPU temperature/power are **excluded** (need kernel drivers on Windows).
- Mapping (proposed values): charger plugged in gives full inflow; on battery, inflow scales with battery level; lower power mode reduces inflow; higher real temperature reduces how fast sites shed heat.
- **Safeguard 1, record and replay:** every tick's sensor readings are written to the run log. A run can be replayed exactly from its trace, and one trace can drive several replica worlds.
- **Safeguard 2, no perpetual motion:** inflow must **never** depend on the simulation's own power draw. Only signals the simulation cannot drive are inputs.
- Energy enters at **power sites** each tick, which hold a limited stock. Agents harvest there and carry energy away.

### 4.5 Energy drain every tick (idle cost, wear, anti-hoarding)
Energy drains every tick **regardless of whether compute is used**. Per tick, an agent loses:

```
D = (B_body + rho(T) * E_full) * (1 + a * w) + lambda * E_held   + E_compute_used
```

| Symbol | Meaning | Status | Starting value |
| --- | --- | --- | --- |
| E_compute_used | Energy for FLOPs actually used this tick (joules per FLOP x FLOPs) | Confirmed | Joules/FLOP from live/calibrated GPU numbers |
| B_body | Bodily baseline drain | Confirmed shape | Average idle agent starves in ~1,000 ticks from a full store |
| E_full | Energy to run the agent's whole share flat out for one tick | Confirmed shape | derived |
| rho(T) | Idle (leakage) fraction of E_full, rising with site temperature T | Confirmed shape | 10% at cool sites, ~20% at hottest; sweep 5 to 25%; ideally calibrate from `nvidia-smi --query-gpu=power.draw --format=csv -l 1` idle vs load |
| w | Wear: grows with age and with heat of sites where the agent computes. Maintenance removes only the reversible part; an irreversible part keeps growing with age | Confirmed shape | irreversible wear reaches 1 after ~20,000 ticks for a typical agent |
| a | How strongly wear raises idle cost | Proposed | 1 (idle cost doubles at w = 1) |
| lambda | Self-discharge of carried energy, like a battery. Leaked energy becomes heat at the agent's site | Confirmed shape | 0.001 per tick (half-life ~700 ticks) |

- **Carrying-capacity check:** total world energy inflow (on charger) should be ~1.5 to 2x the total drain of 50 average agents, so population hovers near 50 and battery mode or heat pushes it down.
- Zero energy means death.

### 4.6 World
- A **graph of sites** (chosen over a fine grid): ~128 sites on a **random geometric graph** (sites scattered in 2D, linked to near neighbours), **degree <= 6**. Edge length sets travel time in ticks; agents in transit cannot work.
- Site state: energy and matter stocks with regeneration, heat/temperature, structures (with upkeep and decay), ownership/access, salvage pool, hidden material properties.
- **Heat:** compute used at a site adds heat; sites shed heat at a fixed rate (modulated by real temperature, 4.4). Hot sites run compute less efficiently and wear hardware faster. This is the crowding cost; no scripted crowding rule.
- Topology alternatives (scale-free hubs, small-world) are later experimental conditions.

### 4.7 Goals and survival
- Lifetime RL reward is **survival and offspring only**: +1 per tick alive, a bonus per offspring. Nothing else is rewarded: not wealth, trade, technology or cooperation.
- Evolutionary success = surviving descendants (never computed as a fitness score; it just happens).
- Keep sparse reward learnable **without shaping it**: agents observe their own energy/integrity; the world starts generous and gets harsher over time (curriculum on the world, not the reward); children inherit the critic too.
- Fallback if stage 1 shows no learning: homeostatic drives with evolved weights (ask Krish before switching).
- Stage 1 dangers: metabolism (4.5), compute starvation, ageing. Later: environmental shocks, corruption hazards, other agents (attack/take).

### 4.8 Life cycle
- **No maximum lifespan.** Upkeep rises with age through wear (4.5), so agents can live indefinitely only by becoming more efficient. Death when an agent cannot afford its upkeep.
- Risk to monitor: effective immortality stalling evolution. Log age distributions; treat it as a finding, don't silently patch it.
- **Reproduction:** both **asexual budding** and **two-parent with consent** exist; a heritable trait chooses the mode per lineage. Child gets part of the parent's(s') energy and compute share.
- Two-parent: child traits mix both parents; **weights come from one parent** (averaging independently trained networks breaks them).
- **Inheritance is Lamarckian only:** children start from the parent's **current learned weights** plus heritable-size noise, with fresh optimizer state and empty social memory. No Darwinian comparison planned. Log lineage diversity every generation.

### 4.9 Technology
- A **hidden materials chemistry generated per world** from the seed.
  - Base matter types carry hidden property vectors (~8 values: conductivity, heat capacity, durability, energy density, ...). Agents cannot see them; testing costs energy and compute and returns noisy measurements.
  - Combining 2 or 3 inputs with energy at a site yields a product via hidden, structured rules (some properties add, some take max, some interact), different in every world.
- Structures' effects are fixed physical functions of their materials:

| Structure | Effect | Driven by | Relaxes |
| --- | --- | --- | --- |
| Cooler | Sheds heat at a site | heat capacity x conductivity | heat throttling, heat wear |
| Battery | Stores energy across ticks with a lower leak than carrying | energy density x durability | self-discharge, energy expiry |
| Link | Faster travel between two sites | conductivity, durability | travel time |
| Shielding | Slows wear | durability | compute lost to wear |
| Harvester | More energy drawn from a power site | conductivity | energy intake |
| Record | Stores information at a site | durability | knowledge dying with its owner |

- No technology raises total compute. Technology can only recover losses (heat, wear, leakage, travel).
- Real-efficiency actions (separate from chemistry, proposed): distill own brain into a smaller one (a real training run that lowers per-decision FLOPs).
- **Knowledge** lives in network weights and in **Record** structures. Records hold **entries the agent chooses from its own experiments**, in a fixed format (inputs + measured results). Anyone at the site can read them by paying the compute to perceive them. Records wear and can be destroyed. No free learned vectors.

### 4.10 Social
- **Trust first:** stage 2 social action is **Give** only (unconditional transfer of item/energy/share to a co-located agent). World-enforced offer-and-accept arrives later as a **separate experimental condition**.
- Agents see a stable identity code for each co-located agent.
- **Learned per-individual social memory:** fixed slots keyed by identity code (proposed: 32 slots x 32 floats, least-recently-used overwrite). After an encounter the agent writes a vector from its own network; on the next meeting the slot is read back alongside that agent's features. Slots cost real bytes; reads/writes cost real FLOPs. Practical start: store a summary of the recurrent state at the end of the encounter.

## 5. Proposed designs (defaults; tell Krish when you rely on one)

### 5.1 Learning approach
- Each agent has **its own weights**; all agents execute as **one batched GPU computation** (stack parameters; `torch.func.functional_call` + `vmap`, or `bmm`). Never a Python loop over 50 modules (~10x slower).
- **Per-agent recurrent PPO**: recurrent chunks of 64 to 128 steps, gamma ~0.999, GAE lambda ~0.95, ~4 epochs.
- A learning update happens only when the agent can pay its FLOPs from its share. Learning rate is heritable.
- Plasticity: periodic small shrink-and-perturb of weights.
- Evolution acts on heritable traits: brain size, thinking depth, learning rate, mutation scale, reproduction mode.

### 5.2 Brain
- Inputs: own state; current site; up to 6 neighbour sites (+ edge lengths); up to 8 co-located agents, each with its social-memory slot; pending gives/signals; Record entries when reading. ~20 entities x 32 features, with masks.
- Encoder: per-entity MLP (32 to 64) + attention pooling queried by GRU state.
- Core: GRU, heritable hidden size in {64, 128, 256, 512}.
- Heads (factored): verb (~12), target slot, item type, quantity bin, signal token; value head; memory-write vector.
- **Batch agents by brain-size bucket** so small brains really use less GPU work.
- Thinking depth: 0 to 3 extra GRU steps on the same input before acting; heritable first, later a per-tick choice.

| GRU hidden | Params | FLOPs per decision | Training memory per agent |
| --- | --- | --- | --- |
| 64 | ~40k | ~0.08 M | ~0.6 MB |
| 128 | ~0.12 M | ~0.25 M | ~2 MB |
| 256 | ~0.45 M | ~0.9 M | ~7 MB |
| 512 | ~1.7 M | ~3.4 M | ~27 MB |

### 5.3 Primitive roadmap
| Primitive | Stage |
| --- | --- |
| Move, harvest, build, maintain, claim salvage, experiment, write/read Record, reproduce | 1 to 4 as needed |
| Give | 2 (stage 1 target includes it) |
| Offer/accept (world-enforced), Signal, Attack, Take (as experimental conditions) | 3 |
| Teach (distillation from teacher's policy; both pay compute) | 4 |
| Shared ownership / access rules | 5 |

### 5.4 Software architecture
- **C++20 simulator** (CMake), exposed to Python with **nanobind** (or pybind11), returning observations into preallocated, zero-copy NumPy/torch buffers.
- **Python + PyTorch** for brains and learning, all in **one process** (no RPC, no server).
- **Lockstep world replicas** (e.g. 4 to 16) batched into the same forward pass for throughput and scientific replication.
- CUDA graphs once the loop is stable.
- Logging: per-tick/episode metrics as **Parquet** (pyarrow), sensor traces as Parquet, checkpoints with `torch.save` + simulator state snapshot. SQLite only if a queryable event store is really needed.
- Visualization: **offline** from logs (simple Python plots first). Not in the training loop. React/TypeScript later, if wanted.
- Config: one YAML per run + seed; every run records git commit, config, seed, sensor trace.

## 6. Open questions (do not decide silently; ask Krish one at a time)
1. Can agents rent unused compute share to others?
2. Should idle agents lose ownership itself (a designed rule, not physical)?
3. Exact site count (64 to 256) and any extra crowding cost beyond heat.
4. Communication content and whether Signal tokens exist in stage 3.
5. How agents learn about sites beyond their neighbours (memory, purchased maps, built infrastructure).

## 7. Rejected
- LLM-driven agents or any LLM inference.
- Pure neuroevolution as the main learner.
- Full parameter sharing as default (allowed only as a baseline).
- A fixed tech tree unlocked by collecting resources.
- Designer reward for wealth, trade or technology.
- Site-local-only compute use (credits are portable shares).
- Energy inflow derived from the simulation's own power draw.
- Free learned vectors in Records.
- Fixed maximum lifespan.

## 8. Repository layout (proposed)

```
silicon-society/
  DESIGN_STATUS.md          # Confirmed / Proposed / Open / Rejected, kept current
  README.md
  CMakeLists.txt
  pyproject.toml
  configs/
    stage1.yaml
  sim/                      # C++ simulator
    include/silsoc/
      world.hpp  graph.hpp  site.hpp  agent_state.hpp
      energy.hpp  compute.hpp  heat.hpp  wear.hpp
      chemistry.hpp  structures.hpp  actions.hpp  rng.hpp
    src/ ...
    bindings/silsoc_py.cpp  # nanobind module
    tests/                  # C++ unit tests (Catch2 or GoogleTest)
  silsoc/                   # Python package
    env.py                  # wraps the C++ world, batched replicas
    sensors/
      windows_power.py      # Win32 power status, power mode
      nvml_reader.py        # GPU temp, power, limit
      trace.py              # record + replay
    brains/
      encoder.py  gru_core.py  heads.py  batched.py  flops.py
    learning/
      ppo.py  rollout.py  budget.py   # pays for updates from shares
    evolution/
      genome.py  reproduction.py  diversity.py
    logging/
      parquet_logger.py  checkpoint.py
    analysis/
      metrics.py  baselines.py  plots.py
  scripts/
    run_stage1.py  replay.py  benchmark_loop.py  calibrate_power.py
  tests/                    # pytest
```

## 9. Build order (each step ends with passing tests)

1. **Skeleton and tooling.** CMake + nanobind + pytest; a C++ function callable from Python; CUDA PyTorch sanity check on the RTX 5050.
2. **Deterministic RNG and graph generation.** Seeded random geometric graph, degree cap 6, edge travel times. Test: same seed gives an identical graph.
3. **Sites, energy, heat.** Stocks, regeneration, power sites, heat add/shed. Test conservation (8.1).
4. **Agents' physical state.** Energy store, wear, location/transit, death. Drain formula 4.5. Test an idle agent starves in ~1,000 ticks.
5. **Compute shares and FLOP budget.** Shares sum to B; per-tick allocation; expiry; slow thinking (act every k ticks); salvage on death/wear and reclaiming. Test invariants.
6. **Sensors.** Windows power + NVML readers; trace record; replay mode; inflow mapping. Test replay reproduces inflow exactly; test inflow ignores sim power draw.
7. **Observation and action buffers.** Entity observations with masks, factored actions, Give, harvest, move, maintain, claim salvage. Test with scripted (test-only) policies.
8. **Batched brains.** Encoder + GRU + heads, vmap/bmm over agents, size buckets, analytic FLOP counter. Test FLOP counts against hand calculation; benchmark ticks/s.
9. **PPO paid from shares.** Rollouts, recurrent PPO, budget gate. Test learning on a trivial world variant.
10. **Reproduction and evolution.** Budding, Lamarckian weights + noise, heritable traits, diversity metric.
11. **Logging, checkpoints, resume.** Parquet metrics, deterministic resume test.
12. **Stage 1 experiment** (section 10).

Later stages: chemistry + structures + Records (stage 3 to 4), two-parent reproduction, offer/accept and other primitives, teaching, shared ownership.

### 9.1 Invariants to test continuously
- Energy accounting: inflow = harvested + leaked-to-heat + unharvested loss, and per agent: previous + harvested - drain - given + received = current.
- Compute: sum of owned shares + salvage = total, always; FLOPs spent per tick <= B; no agent spends more than its allocation.
- No negative stocks, energy or shares.
- Determinism: same seed + same sensor trace gives a bit-identical simulator state hash after N ticks (use deterministic torch settings; document any GPU nondeterminism).
- Sensor inflow never reads simulation power draw.
- Masked observation slots never leak data from empty entities.

## 10. Stage 1 target and success criteria
- One world (plus replicas), 50 agents, **Give** as the only social action, **asexual budding** only. Dangers: metabolism, compute starvation, ageing.
- Live sensor reader with per-tick trace logging and replay.
- Success means all of:
  1. At least **50k agent-steps/s** across replicas on the laptop (measure; report honestly if lower and why).
  2. **Survival time improves across generations**, compared with a random-policy baseline under the same world and trace.
  3. **Evolved brain size and thinking depth shift when the price of compute changes** (run two conditions).
  4. **Replay from a logged trace reproduces the run.**
- Always compare emergent claims against null models (random or scripted baselines) and across replicas.

## 11. Feasibility facts to keep in mind
- Memory is not the bottleneck: 50 agents train in ~0.4 to 3 GB of VRAM depending on brain size.
- Bottlenecks, in order: experience per individual, loop throughput (Python/kernel overhead; one world gives only 50 samples per tick), non-stationarity, reward sparsity, measurement, thermals.
- One world caps at roughly 1,000 to 5,000 ticks/s from launch overhead alone; replicas batch nearly for free.
- Realistic outcomes: competent short-horizon strategies, budgeting, spatial niches; with the right mechanics, trade and specialization. Not realistic: language, long-horizon planning, open-ended invention.
- Inequality emerges even from random exchange; it is not by itself evidence of intelligence.
