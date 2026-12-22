"""The budget gate: learning updates are paid from the agent's own compute share (4.1,
5.1: "a learning update happens only when the agent can pay its FLOPs").

An update's cost is its analytic FLOP count (silsoc.brains.flops.update_flops). Like a
slow decision, it is paid progressively: each tick the agent's allocation left over
after thinking goes into the pending update, through World.use_compute, so the
world charges the energy and heat of every FLOP. The update is applied only in the
tick its payment completes. Nothing is banked: payment happens only while an update
is pending, and unused allocation still expires every tick. Migrating agents cannot
compute (use_compute grants 0), so payment pauses while they move.

Update rounds (speed fix 3): a fully paid update waits until the next round (every
round_ticks ticks, the same fixed rule for every agent), so many agents' updates run
as one batched GPU job. If a newer chunk completes while an agent waits, it replaces
the data; the update is already paid.
"""

from __future__ import annotations

import numpy as np


class LearningBudget:
    def __init__(self, max_agents: int) -> None:
        self.cost = np.zeros(max_agents)
        self.paid = np.zeros(max_agents)
        self.pending = np.zeros(max_agents, bool)   # being paid for
        self.waiting = np.zeros(max_agents, bool)   # fully paid, waiting for the next round
        self.total_paid = 0.0       # FLOPs paid for learning so far (all agents)
        self.updates = 0            # updates applied so far

    def start(self, agents: np.ndarray, cost: np.ndarray) -> None:
        """A chunk completed. A replaced (still unpaid) job keeps its progress: same
        work, fresher data. An agent already paid and waiting stays paid."""
        fresh = ~self.pending[agents] & ~self.waiting[agents]
        a = agents[fresh]
        self.paid[a] = 0.0
        self.cost[a] = cost[fresh]
        self.pending[a] = True

    def reset(self, agents: np.ndarray) -> None:
        self.pending[agents] = False
        self.waiting[agents] = False
        self.paid[agents] = 0.0
        self.cost[agents] = 0.0

    def pay(self, world) -> np.ndarray:
        """Spend this tick's leftover allocation on pending updates. Agents whose update
        is now fully paid move to `waiting`; returns them (sorted)."""
        agents = np.flatnonzero(self.pending).astype(np.int32)
        if len(agents) == 0:
            return agents
        want = self.cost[agents] - self.paid[agents]
        granted = np.zeros(len(agents))
        world.use_compute_many(agents, np.ascontiguousarray(want), granted)
        self.paid[agents] += granted
        self.total_paid += float(granted.sum())
        ready = agents[self.paid[agents] >= self.cost[agents] * (1 - 1e-12)]
        self.pending[ready] = False
        self.waiting[ready] = True
        return np.sort(ready)
