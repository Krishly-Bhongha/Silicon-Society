# Design status

Source of truth for decisions. Full reasoning: `IMPLEMENTATION_HANDOFF.md` (section numbers below refer to it).
Update this file whenever a decision changes. Last updated: 2026-12-21.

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
- **Agent-buildable links (Krish, 2026-12-21):** in a later stage (3 to 4), agents can pay energy to build *new* links between hosts, with upkeep and decay, extending the Link structure (4.9). Not in stage 1. The initial graph stays world-generated.
- Reward: +1 per tick alive plus a bonus per offspring; nothing else (4.7).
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
- C++20 simulator + nanobind + Python/PyTorch in one process; Parquet logging; YAML configs (5.4).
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
- **Physics choices (step 4):** all drained energy becomes heat at the agent's host (the origin host while migrating); migrating agents cannot harvest or compute; dead agents' shares become salvage at their host.
- **Null baseline observed (step 4):** 50 random-acting agents decline to 3 by tick 3000 (power on only 12/128 hosts).
- **Compute shares (step 5):**
  - Genesis: agents may be spawned only before the first tick; then the supply closes and any unissued share becomes salvage spread evenly over all hosts. owned + salvage == 1 thereafter (tested every tick).
  - Wear -> salvage: an agent loses share * 1e-4 * w per tick to salvage at its host (half-life ~7,000 ticks at w = 1).
  - Reclaiming: at most 1e-4 share per agent per tick, 2,000 energy per unit share (0.02 share = 40 energy); the energy becomes heat. Competing requests at a host are resolved simultaneously and proportionally; an agent gets only what it can pay for.
  - Slow thinking mechanism: each agent has a decision cost F (from its brain); think() spends its allocation on the pending decision; it acts every ceil(F / allocation) ticks; progress pauses while migrating. No fractional carry-over: allocation left in the tick a decision completes is free for other work (learning), then expires.
  - **While still thinking, an agent does nothing** (no repeat-last-action default). Chosen as the default 2026-12-21; Krish did not object.
  - Tick protocol: think() -> brains + actions + learning compute -> tick() physics.
- **Known issue (fix in step 7):** agent_harvest applies immediately in slot order, so at a contested host lower slots harvest first. Must become simultaneous proportional resolution like reclaims before any learning run.

## Open (ask Krish, one at a time)
1. Can agents rent unused compute share to others?
2. Should idle agents lose ownership itself?
3. Exact site count (64 to 256) and any extra crowding cost beyond heat.
4. Communication content; whether Signal tokens exist in stage 3.
5. How agents learn about sites beyond their neighbours. (Partly addressed: built links are one channel; memory or purchased maps still undecided.)
6. Exact cost model for building a new link (energy per unit latency? material requirements? who may use it?). Decide before stage 3.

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
