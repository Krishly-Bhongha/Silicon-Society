# Design status

Source of truth for decisions. Full reasoning: `IMPLEMENTATION_HANDOFF.md` (section numbers below refer to it).
Update this file whenever a decision changes. Last updated: 2026-12-22.

## Confirmed
- Agents pay the analytic FLOP count of everything their brain does; counted, not timed (4.1).
- Fixed per-tick world FLOP budget B; total agent compute per tick never exceeds B (4.1).
- Compute credits are permanent, closed-supply shares of B; capacity expires each tick; no banking (4.2).
- Slow thinking: an allocation below one forward pass means acting every k ticks (principle confirmed, mechanism proposed) (4.2).
- Compute cycle: use burns energy, wear degrades, dead or worn compute becomes site salvage, reclaimed at a limited rate; owned + salvage = B (4.3).
- Energy inflow follows live laptop sensors (charger, battery, power mode, GPU temp/power via NVML); no Ryzen sensors (4.4).
- Sensor traces are recorded every tick and runs are replayable from them (4.4).
- Inflow never depends on the simulation's own power draw (4.4).
- Per-tick drain D = (B_body + rho(T)·E_full)·(1 + a·w) + lambda·E_held + E_compute_used; zero energy is death (4.5).
- World: ~128-site random geometric graph, degree <= 6, edge length sets travel time; heat as the only crowding cost (4.6).
- **Interpretation (Krish, 2026-12-21):** sites are *hosts* (machines) and edges are *network links*; edge length is link latency. Moving = migrating the agent's process to another host; an agent mid-migration cannot compute. Energy, heat, salvage and Records live on hosts.
- **One world per run (Krish, 2026-12-22):** no lockstep replicas. The population grows or shrinks through reproduction up to carrying capacity. Replication = repeating runs with different seeds (sequentially). Replaces the proposed lockstep replicas (5.4).
- **Laptop coupling ON (Krish, 2026-12-22):** the world's weather follows GPU temperature (heat shedding) and battery level (inflow while unplugged), even though the simulation's own load moves both. Krish accepts this self-coupling knowingly: the world feels the laptop's real strain, including the strain it causes. Still negative feedback only (never perpetual motion); GPU power draw is still never an input. Everything is recorded in the trace, so runs stay replayable. Resolves former open question 7.
- **CPU core layout (Krish, 2026-12-22):** main loop 1 core; logger process 1 core (Parquet, trace, checkpoints via a queue); null-model replay workers on spare cores (random / test-only scripted policies replaying the recorded trace, no GPU via CUDA_VISIBLE_DEVICES="", pinned cores, below-normal priority, 1 thread each); remainder for analysis and Windows. Worker setup is recorded in every run's metadata, because with coupling ON the side workload changes the live world's weather (battery drain, shared laptop heat pipes). Multi-threaded physics (hosts split across cores, fixed-order merges for determinism) is designed for but OFF until a benchmark shows physics is a real share of tick time. Crowding cost stays the in-world heat model; real core contention is not used as a cost (4.1: counted, not timed).
- **Population cap and memory budget (Krish, 2026-12-22):** at most 500 living agents (`max_agents = 500` slots), and the counted memory of all living brains must fit a 5 GB world budget (16 bytes per parameter while learning: weight, gradient, two Adam moments; H64 0.41 MB, H128 1.58 MB, H256 4.63 MB, H512 15.46 MB). All brain sizes up to H512 stay allowed. A birth that would exceed either limit fails; nobody is killed to make room. Counted, not measured, so runs stay reproducible, and sized below the GPU's 6.9 GB free so a real out-of-memory crash cannot happen. Binds only for big brains (an all-H512 world tops out at ~323 agents). Energy should normally limit population before the cap does (carrying capacity ~50-150 at default inflow); if the cap is what limits growth, it is shaping evolution, and that must be reported. Will also count social memory and Records once they exist. Replaces the old 1024 slots.
- **Conflict timing (Krish, 2026-12-22):** hostile actions are built in step 10 together with reproduction, earlier than the handoff's stage 3. Proposed set: Take (contested energy theft, contest decided by compute committed, both pay), Attack (adds wear; a death drops the victim's share to salvage, which can be reclaimed), Guard (compute committed to defence), plus a heritable visible kin tag (mutates at birth) so related agents look alike. Stage 1 runs with conflict OFF first (to show learning works), then conflict ON as the comparison condition.
- **Research goal, the gene's-eye view (Krish, 2026-12-22):** the experiment asks which code and weights persist, not which individuals. Agents are temporary carriers of a genome (Lamarckian weights + heritable traits + kin tag). Logging and analysis track lineages of weights and traits (ancestry, drift, surviving lines), not individual identity. Long-term aim: no hardcoded reward for offspring (or anything else); see the reward proposal below.
- **Agent-buildable links (Krish, 2026-12-21):** in a later stage (3 to 4), agents can pay energy to build *new* links between hosts, with upkeep and decay, extending the Link structure (4.9). Not in stage 1. The initial graph stays world-generated.
- **Reward is a heritable genome (Krish, 2026-12-22; replaces the fixed 4.7 reward):** each agent's reward = w · signals, where signals are things it senses about its own body. Starting genome (generation 0): alive this tick = 1, child born = 1000 (= r / (1 - gamma) with relatedness r ~ 1 and gamma 0.999: a child is valued as one more full lifetime of a copy of the genome), own energy level = 0, own wear = 0, host temperature = 0, damage received = 0 (once conflict exists). All six weights are inherited with small mutations from step 10 (small, because children inherit the parent's critic). Deliberately NOT signals: compute share, gifts given or received, kin nearby, age (wealth or social judgements, Rejected list). Only weight ratios matter (PPO normalises returns). Step 9 has no reproduction, so only the alive term is active, but PPO takes the full per-agent vector. Heritable gamma: possible later, not before step 10 works.
- No maximum lifespan; wear makes upkeep rise with age (4.8).
- Reproduction: asexual budding and consenting two-parent, mode heritable; Lamarckian inheritance of current weights + noise (4.8).
- Hidden per-world materials chemistry; structures with fixed physical effects; no technology raises total compute (4.9).
- Records hold fixed-format experiment entries, not free vectors (4.9).
- Social stage 2 is Give only; offer/accept later as a separate condition (4.10).
- Learned per-individual social memory slots keyed by identity code (4.10).

## Proposed (defaults in use; flag when relied on)
- Per-agent recurrent PPO, batched over agents with vmap/bmm (5.1).
- Brain: per-entity MLP + attention pooling + GRU {64..512} + factored heads; brain-size buckets (5.2).
- Wear coefficient a = 1 (4.5).
- Social memory: 32 slots x 32 floats, LRU (4.10).
- C++20 simulator + nanobind + Python/PyTorch in one process; Parquet logging; YAML configs (5.4). (Lockstep replicas dropped: one world per run, confirmed 2026-12-22.)
- **Implementation choice (step 1):** build with scikit-build-core in editable mode; MSVC (VS Build Tools 2022) on Windows; `/fp:precise` for determinism.
- **Implementation choice (step 1):** C++ logic is tested through the Python bindings with pytest; a separate C++ test framework is added only if a component cannot be exercised that way.
- **Initial graph (step 2):** Euclidean MST (guarantees connectivity) + fill with links <= radius 0.15 under the degree cap; speed 0.05 per tick gives migrations of 1 to 4 ticks. Seed 0: mean degree 5.1, 59% of hosts at the cap.
- **Power hosts (step 3):** 12 of 128 hosts; inflow shares uniform weights in [0.5, 1.5) normalised; each stores 20 ticks of its inflow; energy arriving at a full host spills (lost); the world starts full.
- **Calibration (step 4), derived from confirmed targets:**
  - B_body = 0.30, from "idle average agent starves in ~1000 ticks" (c = 1/(e-1) ~= 0.58 incl. rho*E_full = 0.28). Measured: 967 ticks (wear shortens it).
  - B = 5e7 FLOPs/tick, energy_per_flop = 2.8e-6 (average agent E_full = 2.8). Placeholder until GPU calibration (step 6).
  - inflow_total = 250/tick: ~2x the drain of 50 agents at half compute use, ~1.3x at full use.
  - heat_capacity = 13: ~10 agents computing flat out at one host would reach t_hot. Measured: 5 agents reach ~58 C; heat is then capped by the host's energy inflow.
  - Reversible wear base rate = irreversible rate (1/20000 per tick); computing hot adds up to one more rate at t_hot.
- **Agent slots:** fixed slots (now 500 = the population cap, see Confirmed) so buffers never reallocate.
- **Physics choices (step 4):** all drained energy becomes heat at the agent's host (the origin host while migrating); migrating agents cannot harvest or compute; dead agents' shares become salvage at their host.
- **Null baseline observed (step 4):** 50 random-acting agents decline to 3 by tick 3000 (power on only 12/128 hosts).
- **Compute shares (step 5):**
  - Genesis: agents may be spawned only before the first tick; then the supply closes and any unissued share becomes salvage spread evenly over all hosts. owned + salvage == 1 thereafter (tested every tick).
  - Wear -> salvage: an agent loses share * 1e-4 * w per tick to salvage at its host (half-life ~7,000 ticks at w = 1).
  - Reclaiming: at most 1e-4 share per agent per tick, 2,000 energy per unit share (0.02 share = 40 energy); the energy becomes heat. Competing requests at a host are resolved simultaneously and proportionally; an agent gets only what it can pay for.
  - Slow thinking mechanism: each agent has a decision cost F (from its brain); think() spends its allocation on the pending decision; it acts every ceil(F / allocation) ticks; progress pauses while migrating. No fractional carry-over: allocation left in the tick a decision completes is free for other work (learning), then expires.
  - **While still thinking, an agent does nothing** (no repeat-last-action default). Chosen as the default 2026-12-21; Krish did not object.
  - Tick protocol: think() -> brains + actions + learning compute -> tick() physics.
- **Sensors (step 6):**
  - Readers: Win32 GetSystemPowerStatus (charger, battery %, battery saver), effective power mode notifications, NVML (GPU temp, power draw, enforced limit). Sampled by a background thread every 100 ms; each tick reads the cached value and the trace records it.
  - Inflow mapping (proposed values): charger = 1.0; on battery = 0.6 x battery level; times power-mode factor (BatterySaver 0.5, BetterBattery 0.75, Balanced 0.9, others 1.0, unknown 0.9); battery saver caps the factor at 0.5.
  - Heat shedding: shed_scale 1.0 at GPU <= 50 C, falling linearly to 0.5 at 87 C.
  - GPU power draw and power limit are logged, never inputs (structurally enforced and tested).
  - Traces: Parquet with raw readings + mapped Environment + mapping parameters; replay re-verifies the mapping; one trace can drive any number of replays (other seeds, null-model baselines).
  - Coupling switches `use_battery_level` and `use_gpu_temperature` default ON (confirmed); OFF is available as a separate experimental condition.
- **Free-running ticks (2026-12-22):** the loop runs as fast as the hardware allows (no throttling). All physics is per tick, so behaviour does not depend on tick duration. Sensors update on wall-clock time (100 ms), so the laptop climate's speed in ticks scales with simulation speed; every run logs wall-clock ticks/s in its metadata so this is comparable across runs.
- **Observations (step 7, proposed):** 16 entity rows x 32 features: self, current host, up to 6 neighbour hosts, up to 8 co-located agents (random deterministic subset when more), with masks; columns 0-3 are an entity-type one-hot for the shared encoder. Layout constants live in `sim/include/silsoc/obs_layout.hpp`, exported as `silsoc._core.obs_layout`.
  - A row is a snapshot written when a decision BEGINS; slow thinkers act on stale information. Targets are resolved against what the row referred to, so stale targets fail as invalid actions (counted) rather than hitting a different agent.
  - **Visible about other agents:** identity code, age, wear, migrating, what they gave me last tick. **Private:** their energy and share. (Proposed; wealth must be inferred or revealed.)
  - Neighbour hosts' stock, capacity, power rating, temperature, salvage and crowding are visible (5.2 "neighbour sites").
  - Masked rows are exactly zero (tested every 100 ticks in the full loop).
- **Actions (step 7, proposed):** verbs Noop, Harvest, Move, Give, Maintain, Reclaim; quantity bins {0.1, 0.25, 0.5, 1.0}; Give item energy or share. Harvest = fraction of store space; Give = fraction of own energy/share; Maintain = fraction of 10 energy at 1e-3 reversible wear per energy; Reclaim = fraction of the reclaim rate. One `apply_actions()` call per tick reads all buffers; non-decided agents are ignored; buffers reset to Noop.
- **Simultaneous resolution (step 7):** harvests, gifts (receiver store space) and reclaims are resolved from snapshots in tick(). Fixes the slot-order harvest bias found in step 5 (tested: two agents at a scarce host get exactly equal halves).
- **Brains (step 8, proposed per 5.2):** per-agent weights stacked in buckets by BrainSpec (GRU hidden {64,128,256,512} x thinking depth 0..3); entity MLP (embed 32 for GRU-64, else 64) -> attention pooling queried by h -> GRU, repeated 1+depth times -> heads: verb (6), item (2), qty (4), value, and a pointer target head over rows. Target masks depend on the sampled verb (Move -> neighbour rows, Give -> agent rows). Social-memory write vector and Signal head are not built yet (stage 2/3).
  - Analytic FLOPs/decision (depth 0): 0.12M (H64), 0.39M (H128), 0.78M (H256), 2.13M (H512); depth 3 up to 7.7M. Params: 26k, 99k, 290k, 966k. Matmul FLOPs equal PyTorch's FlopCounterMode exactly (tested for 8 specs). Same order as the handoff's estimates, smaller for big brains.
  - World decision cost is set from the brain (set_decision_cost); at the average share (1M FLOPs/tick) H64-H256 decide every tick, H512 every 3 ticks (8 at depth 3).
  - Actions are sampled on the CPU (NumPy, Gumbel-max) from packed logits; log-probs agree with the torch `action_logp` that PPO will use (tested). One seeded NumPy stream, independent of device.
  - GPU inference: one CUDA graph per bucket recorded at capacity, pinned async staging, one sync per tick. Graph replay matches eager execution (tested); GPU runs are bit-identical across repeats (tested). `configure_torch(threads=2, deterministic=True)` in the main process.
- **Throughput (step 8, inference only, no learning; RTX 5050 laptop, Windows, on charger):** 50 agents 610-827 ticks/s = 19-26k agent-steps/s; 200 agents 38-45k; 500 agents (the cap) 160 ticks/s = 42k. The same code varies ~30% between runs with laptop power and heat state (battery fell 89% -> 80% on the charger during one session), so always quote a range or log conditions with the run. **Below the 50k target at 50 agents.** Limits: per-kernel GPU latency with buckets run sequentially (small populations); memory bandwidth from reading every agent's own weights every tick (large populations; inherent to per-agent weights). Next optimisations if needed: buckets on parallel CUDA streams in one graph; run only deciders in big-brain buckets. Windows kernel launch measured at 10.9 us.
- **Baselines (step 7):** `silsoc/analysis/baselines.py` RandomPolicy and ForagerPolicy, for comparison only, never agent behaviour. Measured over 5 seeds at tick 3000 (50 agents): random 3.6 alive, forager 48.8 alive. **Finding:** the current world is generous enough that a three-line rule survives indefinitely (inflow ~3x forager drain). Expected at this stage (world starts generous, reproduction fills capacity), but learned agents must be compared against the forager, not only random.

- **Problem 3 measured (2026-12-22):** foragers paying real brain costs still survive (H512 depth 3: 34/50 at tick 3000), and 65% of inflow is wasted at full power hosts; at a quarter of the inflow 45/50 survive. Cause: energy is abundant and static, not free thinking. Cutting inflow is not a fix.
- **Problem 3, the world is too easy for a fixed rule (raised 2026-12-22, Krish thinking):** the forager survives because its thinking is free (learned brains pay 0.3-6+ energy per decision against 0.58 body drain), power never changes, and there is no reproduction yet. Candidates: (A) head-to-head invasion test, learners vs foragers in one world, as the Step 12 criterion; (B) scarcity from reproduction; (C) power that changes over time (outages, drift, hidden patterns); (D) just cutting inflow, not on its own; (E) hidden host quality. Recommended A + B + C. Success criteria to be written down before Step 12 runs (no tuning until learners win).

## Open (ask Krish, one at a time)
1. Can agents rent unused compute share to others?
2. Should idle agents lose ownership itself?
3. Exact site count (64 to 256) and any extra crowding cost beyond heat.
4. Communication content; whether Signal tokens exist in stage 3.
5. How agents learn about sites beyond their neighbours. (Partly addressed: built links are one channel; memory or purchased maps still undecided.)
6. Exact cost model for building a new link (energy per unit latency? material requirements? who may use it?). Decide before stage 3.
7. Problem 3: which power-over-time mechanisms to build (C1 outages, C2 moving daylight wave, C3 depletion, C4 relocation); recommended C2 + C1. And whether the head-to-head invasion test (forager paying the H64 decision cost) becomes the Step 12 success criterion.

## Rejected
- LLM-driven agents or any LLM inference.
- Pure neuroevolution as the main learner.
- Full parameter sharing as default (baseline only).
- Fixed tech tree unlocked by collecting resources.
- Designer reward for wealth, trade or technology.
- Site-local-only compute use.
- Energy inflow derived from the simulation's own power draw.
- Free learned vectors in Records.
- Fixed maximum lifespan.
