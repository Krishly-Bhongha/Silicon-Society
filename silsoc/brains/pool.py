"""BrainPool: every living agent's brain, grouped into buckets by BrainSpec.

Usable directly as a SiliconEnv policy:  env.step(pool)

Per tick, for each bucket that has at least one decided agent, the whole bucket runs
one batched forward pass on its members' observation rows (their snapshots). Only
decided agents get new actions and an updated GRU state. Agents are charged for their
own decisions through world.set_decision_cost (analytic FLOPs), never for the GPU's
batch work, which is a property of our implementation, not of their brains.
"""

from __future__ import annotations

import numpy as np
import torch

from silsoc.brains.batched import PACKED_WIDTH, BrainBucket, L, init_params, sample_actions_np
from silsoc.brains.flops import HIDDEN_SIZES, MEMORY_BUDGET_BYTES, BrainSpec, decision_flops, memory_bytes


def child_reserve(spec: BrainSpec) -> int:
    """Memory a child of this brain may need: one hidden size up (a size mutation),
    since depth does not change memory. Conservative: a birth never overshoots."""
    i = min(HIDDEN_SIZES.index(spec.hidden) + 1, len(HIDDEN_SIZES) - 1)
    return memory_bytes(BrainSpec(HIDDEN_SIZES[i], spec.depth))


def relative_step(old: dict, new: dict) -> float:
    """Size of a weight change, relative to the weights: |new - old| / |old|."""
    d = sum(float((new[k] - old[k]).pow(2).sum()) for k in old)
    return (d / max(sum(float(t.pow(2).sum()) for t in old.values()), 1e-30)) ** 0.5


class MemoryBudgetExceeded(RuntimeError):
    """A brain would not fit the world's memory budget (a birth must then fail)."""

_M64 = (1 << 64) - 1


def _mix(a: int, b: int) -> int:
    """SplitMix64-style mix of two integers -> 63-bit seed (deterministic, portable)."""
    z = (a * 0x9E3779B97F4A7C15 + b + 0xD1B54A32D192ED03) & _M64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _M64
    return (z ^ (z >> 31)) & 0x7FFF_FFFF_FFFF_FFFF


class BrainPool:
    def __init__(self, world, device: str | torch.device = "cpu", seed: int = 0,
                 memory_budget: int = MEMORY_BUDGET_BYTES, mode_mutation: float | None = None) -> None:
        self.world = world
        self.device = torch.device(device)
        self.seed = int(seed)
        from silsoc.evolution.inherit import P_MODE
        # chance per birth to flip budding/pairing
        self.mode_mutation = P_MODE if mode_mutation is None else float(mode_mutation)
        self.memory_budget = int(memory_budget)
        self.memory_used = 0   # counted bytes of all living brains
        self.buckets: dict[BrainSpec, BrainBucket] = {}
        self.spec_of: dict[int, BrainSpec] = {}   # agent slot -> spec
        self.genome_of: dict = {}                 # agent slot -> Genome (heritable part)
        # Action sampling happens on the CPU (NumPy) from the brains' logits: same
        # random stream whatever device runs the brains.
        self.rng = np.random.default_rng(_mix(self.seed, 1))
        m = world.params.max_agents
        from silsoc.genome import N_SIGNALS
        self.reward_w = np.zeros((m, N_SIGNALS))   # each slot's reward genome (step 9)
        # Per-agent record of the last decision (rollout storage for PPO, step 9).
        self.last_logp = np.zeros(m, np.float32)
        self.last_value = np.zeros(m, np.float32)
        self.last_entropy = np.zeros(m, np.float32)
        # Each agent's hidden state after its latest decision (zero-padded to 512). It is
        # also the state its NEXT decision starts from (h only changes at decisions).
        self.last_h = np.zeros((m, 512), np.float32)
        # Which agent (world id) each slot's brain belongs to; 0 = no brain. A slot whose
        # world id differs holds a stale brain (its owner died) or a newborn without one.
        self.id_of = np.zeros(m, np.uint64)
        self.evo_rng = np.random.default_rng(_mix(self.seed, 2))   # inheritance + mutation
        # Lineage of every genome that ever lived (gene's-eye record, step 10):
        # world id -> (parent ids, founder id, generation, birth tick).
        self.lineage: dict[int, tuple] = {}
        self.births = 0
        self.verb_total = np.zeros(int(L.Verb.Count.value), np.int64)   # decisions per verb so far
        # Births and deaths for the logger, as (tick, "birth" | "death", genome, slot, extra).
        # extra (births): (id of the parent whose weights it got, size of the mutation relative
        # to those weights; nan if the brain changed size). None: not kept.
        self.events: list | None = None
        self._origin: dict[int, tuple] = {}   # extra of children not yet added
        self.world.memory_free = float(self.memory_budget)

    # ---- membership ----
    def fits(self, spec: BrainSpec) -> bool:
        """Would one more brain of this spec fit the memory budget? (birth check)"""
        return self.memory_used + memory_bytes(spec) <= self.memory_budget

    def add_agent(self, agent: int, spec, params: dict | None = None) -> None:
        """Give an agent its brain. `spec` is a Genome, or a BrainSpec (generation-0
        genome with that brain)."""
        from silsoc.genome import Genome
        genome = spec if isinstance(spec, Genome) else Genome(spec=spec)
        spec = genome.spec
        if agent in self.spec_of:
            raise ValueError(f"agent {agent} already has a brain")
        if not self.fits(spec):
            raise MemoryBudgetExceeded(
                f"{memory_bytes(spec)} B brain does not fit: {self.memory_used} of "
                f"{self.memory_budget} B used")
        wid = int(self.world.agent_id[agent])
        if genome.genome_id < 0:   # a founder: its own line
            import dataclasses
            genome = dataclasses.replace(genome, genome_id=wid, founder=wid)
        if genome.kin_tag is None:
            import dataclasses
            from silsoc.genome import KIN_DIMS
            tag = np.random.default_rng([_mix(self.seed, 3), wid]).standard_normal(KIN_DIMS)
            genome = dataclasses.replace(genome, kin_tag=tag)
        self.lineage.setdefault(wid, (genome.parents, genome.founder, genome.generation,
                                      int(self.world.tick_count)))
        if params is None:
            params = init_params(spec, _mix(self.seed, wid))
        b = self.buckets.get(spec)
        if b is None:
            b = self.buckets[spec] = BrainBucket(spec, self.device)
        b.add(agent, params, learning_rate=genome.learning_rate)
        self.spec_of[agent] = spec
        self.genome_of[agent] = genome
        self.reward_w[agent] = genome.reward_w
        self.memory_used += memory_bytes(spec)
        self.id_of[agent] = wid
        self.last_h[agent] = 0.0
        self.world.set_decision_cost(agent, float(decision_flops(spec)))
        self.world.set_repro_mode(agent, genome.repro_mode)
        self.world.set_kin_tag(agent, genome.kin_tag)
        if self.events is not None:
            self.events.append((int(self.world.tick_count), "birth", genome, agent,
                                self._origin.pop(wid, (0, 0.0))))
        self.world.set_child_mem(agent, float(child_reserve(spec)))
        self.world.memory_free = float(self.memory_budget - self.memory_used)

    def remove_agent(self, agent: int) -> None:
        spec = self.spec_of.pop(agent)
        genome = self.genome_of.pop(agent)
        if self.events is not None:
            self.events.append((int(self.world.tick_count), "death", genome, agent, None))
        self.reward_w[agent] = 0.0
        self.last_h[agent] = 0.0
        self.memory_used -= memory_bytes(spec)
        self.id_of[agent] = 0
        b = self.buckets[spec]
        b.remove(b.agents.index(agent))
        self.world.memory_free = float(self.memory_budget - self.memory_used)

    def sync(self) -> None:
        """Bring the brains in line with the world: give newborns their inherited brains,
        then drop the brains of agents that died. Safe to call at any time and any number
        of times; correct even if several ticks passed (newborns are handled in birth
        order, and every child is built BEFORE any stale brain is dropped, because a
        parent may have died in the very tick it gave birth)."""
        w = self.world
        alive = np.asarray(w.agent_alive).astype(bool)
        ids = np.asarray(w.agent_id)
        newborn = np.flatnonzero(alive & (ids != self.id_of))
        stale = np.flatnonzero((self.id_of != 0) & (~alive | (ids != self.id_of)))
        if len(newborn) == 0 and len(stale) == 0:
            return
        children = []
        built: dict[int, tuple] = {}   # world id -> (genome, params) of children built now
        for slot in sorted(newborn.tolist(), key=lambda s: int(ids[s])):
            children.append((slot, *self._build_child(slot, built)))
            built[int(ids[slot])] = children[-1][1:]
        for agent in stale.tolist():
            self.remove_agent(agent)
        for slot, genome, params in children:
            self.add_agent(slot, genome, params)
            self.births += 1

    def _brain_of_id(self, wid: int, built: dict):
        """(genome, CPU params) of the agent with world id wid: a brain in the pool (its
        owner may already be dead in the world), or a child built earlier in this sync."""
        if wid in built:
            return built[wid]
        slots = np.flatnonzero(self.id_of == np.uint64(wid))
        if len(slots) == 0:
            raise RuntimeError(f"parent {wid} has no brain: pool.sync() was skipped too long")
        a = int(slots[0])
        b = self.buckets[self.spec_of[a]]
        r = b.agents.index(a)
        return self.genome_of[a], {k: t[r].detach().cpu() for k, t in b.P.items()}

    def _build_child(self, slot: int, built: dict):
        from silsoc.evolution.inherit import child_genome, child_kin_tag, child_weights
        w = self.world
        pa, pb = int(w.agent_parent_a[slot]), int(w.agent_parent_b[slot])
        if pa == 0:
            raise RuntimeError(f"agent in slot {slot} has no brain and no parent (spawn needs add_agent)")
        parents = [self._brain_of_id(pa, built)] + ([self._brain_of_id(pb, built)] if pb else [])
        genomes = [g for g, _ in parents]
        g = child_genome(genomes, self.evo_rng, self.mode_mutation)
        k = int(self.evo_rng.integers(len(parents)))   # whose weights (one parent, 4.8)
        params = child_weights(parents[k][1], genomes[k].spec, g, self.evo_rng,
                               _mix(self.seed, int(w.agent_id[slot])))
        if self.events is not None:
            step = float("nan")
            if g.spec == genomes[k].spec:
                step = relative_step(parents[k][1], params)
            self._origin[int(w.agent_id[slot])] = (genomes[k].genome_id, step)
        import dataclasses
        g = dataclasses.replace(
            g, genome_id=int(w.agent_id[slot]), parents=tuple(x for x in (pa, pb) if x),
            kin_tag=child_kin_tag(genomes[k].kin_tag, self.evo_rng), founder=genomes[k].founder, generation=1 + max(x.generation for x in genomes))
        return g, params

    def hidden(self, agent: int) -> torch.Tensor:
        b = self.buckets[self.spec_of[agent]]
        return b.h[b.agents.index(agent)]

    def gather_hidden(self, agents: np.ndarray, width: int = 512) -> np.ndarray:
        """Current hidden states of `agents` as a CPU array [k, width], zero-padded."""
        out = np.zeros((len(agents), width), np.float32)
        by_spec: dict[BrainSpec, list[int]] = {}
        for i, a in enumerate(agents):
            by_spec.setdefault(self.spec_of[int(a)], []).append(i)
        for spec, pos in by_spec.items():
            b = self.buckets[spec]
            rows = b.rows_of(agents[pos])
            out[pos, :spec.hidden] = b.h[rows].cpu().numpy()
        return out

    def by_bucket(self, agents) -> dict[BrainSpec, list[int]]:
        """Group agent slots by brain spec, in a fixed (sorted) order for determinism."""
        groups: dict[BrainSpec, list[int]] = {}
        for a in sorted(int(x) for x in agents):
            groups.setdefault(self.spec_of[a], []).append(a)
        return dict(sorted(groups.items(), key=lambda kv: (kv[0].hidden, kv[0].depth)))

    # ---- policy interface ----
    @torch.no_grad()
    def __call__(self, env, idx: np.ndarray) -> None:
        self.sync()
        decided = np.zeros(self.world.params.max_agents, bool)
        decided[idx] = True
        obs_all, mask_all = np.asarray(env.obs), np.asarray(env.mask)

        # 1) launch every bucket that has a decider (on CUDA: async graph replays)
        jobs = []
        for spec in sorted(self.buckets, key=lambda s: (s.hidden, s.depth)):  # fixed order
            b = self.buckets[spec]
            if b.n == 0:
                continue
            agents = np.asarray(b.agents)
            dec = decided[agents]
            if not dec.any():
                continue
            mask = mask_all[agents]
            out = b.launch(obs_all[agents], mask, dec)
            jobs.append((agents, dec, mask, out))
        if not jobs:
            return
        # 2) one synchronisation for all buckets
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        # 3) sample all deciders' actions on the CPU in ONE call (every bucket's packed
        #    output has the same width), then write the action buffers
        who = np.concatenate([agents[dec] for agents, dec, _, _ in jobs])
        rows = [out.numpy()[dec] for _, dec, _, out in jobs]
        packed = np.concatenate([r[:, :PACKED_WIDTH] for r in rows])
        masks = np.concatenate([mask[dec] for _, dec, mask, _ in jobs])
        pair = obs_all[who, L.kSelf, L.kSelfReproMode] > 0.5   # pairing-mode deciders
        conflict = obs_all[who, L.kSelf, L.kSelfConflict] > 0.5
        acts, logp, ent, value = sample_actions_np(packed, masks, self.rng, pair, conflict)
        start = 0
        for r in rows:  # hidden states after this decision
            k, H = r.shape[0], r.shape[1] - PACKED_WIDTH
            self.last_h[who[start:start + k], :H] = r[:, PACKED_WIDTH:]
            start += k
        env.verb[who] = acts["verb"]
        self.verb_total += np.bincount(acts["verb"], minlength=len(self.verb_total))
        env.target[who] = acts["target"]
        env.item[who] = acts["item"]
        env.qty[who] = acts["qty"]
        self.last_logp[who] = logp
        self.last_value[who] = value
        self.last_entropy[who] = ent
