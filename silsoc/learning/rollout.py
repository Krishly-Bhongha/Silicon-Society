"""Per-agent rollout storage for recurrent PPO (handoff 5.1).

One RL step = one DECISION, not one tick: slow thinkers decide every k ticks, so the
time between steps varies. The reward of a step is the discounted sum of the per-tick
rewards until the next decision, and its discount is gamma ** (ticks elapsed)
(a semi-Markov decision process). Every agent has its own chunk of T steps.

Double buffering per agent: one buffer collects while the other holds a completed
chunk waiting for its update to be paid (budget gate). If a new chunk completes while
the old one is still unpaid, the newest chunk replaces it (fresher data, same cost).

A chunk completes at the decision AFTER its T-th step, because that decision's value
estimate is the bootstrap for the chunk's last step.

Stored states (speed fix 2): the hidden state at the start of every piece-step piece
is stored, so training runs the T/piece pieces in parallel, each from its stored state
(as in R2D2), instead of one long sequential pass. The stored states come from the
weights that acted, so they are slightly stale after the first epoch; gradients flow
back at most piece steps. Dead agents' data is dropped:
their weights die with them, so there is nobody left to learn from it.
"""

from __future__ import annotations

import numpy as np

from silsoc import _core

L = _core.obs_layout
H_MAX = 512


class RolloutBuffer:
    def __init__(self, max_agents: int, steps: int, gamma: float, piece: int | None = None) -> None:
        m, T, E, F = max_agents, steps, L.kEntities, L.kFeatures
        self.T = T
        self.piece = T if piece is None else piece
        if T % self.piece:
            raise ValueError("steps must be a multiple of piece")
        self.gamma = gamma
        self.obs = np.zeros((m, 2, T, E, F), np.float32)
        self.mask = np.zeros((m, 2, T, E), np.uint8)
        self.acts = {k: np.zeros((m, 2, T), np.int16) for k in ("verb", "target", "item", "qty")}
        self.logp = np.zeros((m, 2, T), np.float32)
        self.value = np.zeros((m, 2, T), np.float32)
        self.rew = np.zeros((m, 2, T), np.float32)
        self.disc = np.zeros((m, 2, T), np.float32)
        self.hs = np.zeros((m, 2, T // self.piece, H_MAX), np.float32)  # state at piece starts
        self.boot = np.zeros((m, 2), np.float32)
        self.cur = np.zeros(m, np.int8)        # which buffer is collecting
        self.ptr = np.zeros(m, np.int32)       # steps stored in the collecting chunk
        self.job = np.full(m, -1, np.int8)     # buffer holding a completed chunk, or -1
        self.acc_r = np.zeros(m)               # discounted reward since the last decision
        self.acc_d = np.ones(m)                # gamma ** ticks since the last decision

    def reset(self, agents: np.ndarray) -> None:
        self.ptr[agents] = 0
        self.job[agents] = -1
        self.acc_r[agents] = 0.0
        self.acc_d[agents] = 1.0

    def accrue(self, agents: np.ndarray, reward: np.ndarray) -> None:
        """Add one tick of reward for agents with an open step."""
        open_ = self.ptr[agents] > 0
        a, r = agents[open_], reward[open_]
        self.acc_r[a] += self.acc_d[a] * r
        self.acc_d[a] *= self.gamma

    def record(self, agents: np.ndarray, obs: np.ndarray, mask: np.ndarray, acts: dict,
               logp: np.ndarray, value: np.ndarray, h_before: np.ndarray) -> np.ndarray:
        """Store this tick's decisions. h_before[i] = agent's hidden state before this
        decision (stored where a piece starts). Returns the agents whose chunk completed
        now (a job to pay for)."""
        T = self.T
        # 1) close the open step: its reward and discount are now known
        a = agents[self.ptr[agents] > 0]
        c, p = self.cur[a], self.ptr[a] - 1
        self.rew[a, c, p] = self.acc_r[a]
        self.disc[a, c, p] = self.acc_d[a]
        # 2) full chunks complete: bootstrap = this decision's value; swap buffers
        full = self.ptr[agents] == T
        done_agents = agents[full]
        self.boot[done_agents, self.cur[done_agents]] = value[full]
        self.job[done_agents] = self.cur[done_agents]
        self.cur[done_agents] = 1 - self.cur[done_agents]
        self.ptr[done_agents] = 0
        # 3) piece starts record the hidden state the piece begins from
        start = self.ptr[agents] % self.piece == 0
        s = agents[start]
        self.hs[s, self.cur[s], self.ptr[s] // self.piece] = h_before[start]
        # 4) store the decision as the new open step
        c, p = self.cur[agents], self.ptr[agents]
        self.obs[agents, c, p] = obs
        self.mask[agents, c, p] = mask
        for k in self.acts:
            self.acts[k][agents, c, p] = acts[k]
        self.logp[agents, c, p] = logp
        self.value[agents, c, p] = value
        self.ptr[agents] += 1
        self.acc_r[agents] = 0.0
        self.acc_d[agents] = 1.0
        return done_agents

    def batch(self, agents: list[int], hidden: int) -> dict[str, np.ndarray]:
        """The completed chunks of `agents` (all with a job), stacked [n, T, ...]."""
        a = np.asarray(agents)
        j = self.job[a]
        if np.any(j < 0):
            raise RuntimeError("batch: agent without a completed chunk")
        out = {
            "obs": self.obs[a, j], "mask": self.mask[a, j], "logp": self.logp[a, j],
            "value": self.value[a, j], "rew": self.rew[a, j], "disc": self.disc[a, j],
            "boot": self.boot[a, j], "hs": self.hs[a, j, :, :hidden],
        }
        for k, v in self.acts.items():
            out[k] = v[a, j]
        return out

    def clear_job(self, agents) -> None:
        self.job[np.asarray(agents)] = -1
