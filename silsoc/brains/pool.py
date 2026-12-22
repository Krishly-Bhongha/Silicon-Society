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

from silsoc.brains.batched import BrainBucket, init_params, sample_actions_np
from silsoc.brains.flops import MEMORY_BUDGET_BYTES, BrainSpec, decision_flops, memory_bytes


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
                 memory_budget: int = MEMORY_BUDGET_BYTES) -> None:
        self.world = world
        self.device = torch.device(device)
        self.seed = int(seed)
        self.memory_budget = int(memory_budget)
        self.memory_used = 0   # counted bytes of all living brains
        self.buckets: dict[BrainSpec, BrainBucket] = {}
        self.spec_of: dict[int, BrainSpec] = {}   # agent slot -> spec
        # Action sampling happens on the CPU (NumPy) from the brains' logits: same
        # random stream whatever device runs the brains.
        self.rng = np.random.default_rng(_mix(self.seed, 1))
        m = world.params.max_agents
        # Per-agent record of the last decision (rollout storage for PPO, step 9).
        self.last_logp = np.zeros(m, np.float32)
        self.last_value = np.zeros(m, np.float32)
        self.last_entropy = np.zeros(m, np.float32)

    # ---- membership ----
    def fits(self, spec: BrainSpec) -> bool:
        """Would one more brain of this spec fit the memory budget? (birth check)"""
        return self.memory_used + memory_bytes(spec) <= self.memory_budget

    def add_agent(self, agent: int, spec: BrainSpec, params: dict | None = None) -> None:
        if agent in self.spec_of:
            raise ValueError(f"agent {agent} already has a brain")
        if not self.fits(spec):
            raise MemoryBudgetExceeded(
                f"{memory_bytes(spec)} B brain does not fit: {self.memory_used} of "
                f"{self.memory_budget} B used")
        if params is None:
            params = init_params(spec, _mix(self.seed, int(self.world.agent_id[agent])))
        b = self.buckets.get(spec)
        if b is None:
            b = self.buckets[spec] = BrainBucket(spec, self.device)
        b.add(agent, params)
        self.spec_of[agent] = spec
        self.memory_used += memory_bytes(spec)
        self.world.set_decision_cost(agent, float(decision_flops(spec)))

    def remove_agent(self, agent: int) -> None:
        spec = self.spec_of.pop(agent)
        self.memory_used -= memory_bytes(spec)
        b = self.buckets[spec]
        b.remove(b.agents.index(agent))

    def sync(self) -> None:
        """Drop the brains of agents that died in the world."""
        alive = np.asarray(self.world.agent_alive)
        for agent in [a for a in self.spec_of if not alive[a]]:
            self.remove_agent(agent)

    def hidden(self, agent: int) -> torch.Tensor:
        b = self.buckets[self.spec_of[agent]]
        return b.h[b.agents.index(agent)]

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
        packed = np.concatenate([out.numpy()[dec] for _, dec, _, out in jobs])
        masks = np.concatenate([mask[dec] for _, dec, mask, _ in jobs])
        acts, logp, ent, value = sample_actions_np(packed, masks, self.rng)
        env.verb[who] = acts["verb"]
        env.target[who] = acts["target"]
        env.item[who] = acts["item"]
        env.qty[who] = acts["qty"]
        self.last_logp[who] = logp
        self.last_value[who] = value
        self.last_entropy[who] = ent
