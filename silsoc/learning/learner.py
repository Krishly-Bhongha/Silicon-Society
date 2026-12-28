"""Learner: the tick loop with lifetime learning (step 9).

    learner = Learner(env, pool)
    for _ in range(n):
        learner.step()

Per tick:
  1. think()                      decisions completing this tick (C++)
  2. brains decide                BrainPool samples actions for the deciders
  3. rollouts record              one RL step per decision; full chunks become jobs
  4. actions apply                apply_actions(); hostile acts spend spare compute first
  5. budget gate pays             leftover allocation -> pending updates (World.use_compute)
  6. update round                 every round_ticks ticks, all fully paid updates run as
                                  batched recurrent PPO per bucket (CUDA graphs on GPU)
  7. physics                      tick()
  8. rewards                      reward = genome weights . body signals, for survivors
  9. deaths                       dead agents' rollouts, jobs and brains are dropped

Reward signals (silsoc.genome.REWARD_SIGNALS), all about the agent's own body:
alive (1 for surviving the tick), child (births this tick), energy
(store fraction), wear (reversible + irreversible), heat ((T - ambient) / 60 at its
host), damage (wear received from attacks).
"""

from __future__ import annotations

import numpy as np
import torch

from silsoc import _core
from silsoc.brains.batched import _param_shapes
from silsoc.brains.flops import update_flops
from silsoc.genome import N_SIGNALS
from silsoc.learning.budget import LearningBudget
from silsoc.learning.ppo import PPOConfig, UpdateGraph, dummy_batch, padded_size, ppo_update
from silsoc.learning.rollout import RolloutBuffer

L = _core.obs_layout


class Learner:
    def __init__(self, env, pool, cfg: PPOConfig = PPOConfig()) -> None:
        self.env = env
        self.pool = pool
        self.cfg = cfg
        w = env.world
        m = w.params.max_agents
        self.rollout = RolloutBuffer(m, cfg.steps, cfg.gamma, cfg.piece)
        self.budget = LearningBudget(m)
        self._graphs: dict = {}        # (spec, padded batch size) -> UpdateGraph
        self._graph_bytes: dict = {}   # key -> measured GPU memory of that graph
        self._graph_used: dict = {}    # key -> last use (round counter), for LRU eviction
        self._rounds = 0
        self.use_graphs = True
        # GPU memory allowance for update graphs (memory fix). Next to the 5 GB counted
        # brain budget and the framework's own ~1 GB, this keeps the card from overflowing
        # into system RAM. Least-recently-used graphs are evicted past the allowance.
        self.graph_memory_budget = 2_000_000_000
        self.graph_evictions = 0
        self.reward_scale = 1.0 - cfg.gamma
        self.last_stats: dict[str, float] = {}
        self._alive = np.asarray(w.agent_alive).astype(bool).copy()
        # For the logger (None: not kept): ("chunk", slots, replaced an unlearned one?) and
        # ("update", one dict per agent). Read after every tick.
        self.events: list | None = None

    # ---- reward signals ----
    def signals(self, agents: np.ndarray) -> np.ndarray:
        w = self.env.world
        p = w.params
        sig = np.zeros((len(agents), N_SIGNALS))
        sig[:, 0] = 1.0                                                   # alive
        sig[:, 2] = np.asarray(w.agent_energy)[agents] / p.body.store_max # energy
        sig[:, 3] = (np.asarray(w.agent_wear_rev)[agents]
                     + np.asarray(w.agent_wear_irr)[agents])              # wear
        heat = np.asarray(w.heat)[np.asarray(w.agent_site)[agents]]
        sig[:, 4] = heat / p.heat_capacity / 60.0                         # (T - ambient)/60
        sig[:, 5] = np.asarray(w.agent_recv_damage)[agents] / L.kDamageNorm  # damage received
        return sig                                                        # child: added by step()

    # ---- one tick ----
    def step(self) -> np.ndarray:
        env, pool, ro = self.env, self.pool, self.rollout
        w = env.world
        idx = env.think()
        if len(idx):
            h_before = pool.last_h[idx].copy()   # state this decision starts from
            pool(env, idx)
            acts = {"verb": env.verb[idx], "target": env.target[idx],
                    "item": env.item[idx], "qty": env.qty[idx]}
            obs = np.asarray(env.obs)[idx]
            mask = np.asarray(env.mask)[idx]
            had_job = ro.job >= 0
            done = ro.record(idx, obs, mask, acts, pool.last_logp[idx], pool.last_value[idx], h_before)
            if len(done):
                c = self.cfg
                cost = np.array([update_flops(pool.spec_of[int(a)], c.steps, c.epochs, c.piece)
                                 for a in done], dtype=np.float64)
                self.budget.start(done, cost)
                if self.events is not None:
                    self.events.append(("chunk", done, had_job[done]))

        # Actions first: Take, Attack and Guard spend this tick's spare compute, and
        # learning gets what is left. The other way round, an agent saving for an update
        # could never fight or defend itself.
        env.act()
        self.budget.pay(w)
        if w.tick_count % self.cfg.round_ticks == 0 and self.budget.waiting.any():
            self._update(np.flatnonzero(self.budget.waiting))

        env.tick()
        pool.sync()   # newborns get their inherited brains; the dead lose theirs

        alive_now = np.asarray(w.agent_alive).astype(bool)
        survivors = np.flatnonzero(self._alive & alive_now)
        if len(survivors):
            sig = self.signals(survivors)
            # child signal: births this tick (counted per parent; a pair's child counts for both)
            kids = np.zeros(len(self._alive))
            for _, pa, pb, _, _ in w.births_last:
                kids[pa] += 1
                if pb >= 0:
                    kids[pb] += 1
            sig[:, 1] = kids[survivors]
            r = (pool.reward_w[survivors] * sig).sum(1) * self.reward_scale
            ro.accrue(survivors, r)
        dead = np.flatnonzero(self._alive & ~alive_now)
        if len(dead):
            ro.reset(dead)
            self.budget.reset(dead)
        self._alive = alive_now.copy()
        return idx

    # ---- batched PPO updates, per bucket ----
    def _update(self, ready: np.ndarray) -> None:
        pool, ro, cfg = self.pool, self.rollout, self.cfg
        self._rounds += 1
        stats = []
        for spec, agents in pool.by_bucket(ready).items():
            b = pool.buckets[spec]
            dev = b.device
            for i in range(0, len(agents), cfg.max_batch):
                group = agents[i:i + cfg.max_batch]
                n = len(group)
                rows = torch.tensor(b.rows_of(group), device=dev)
                data = ro.batch(group, spec.hidden)
                batch = {k: torch.from_numpy(np.ascontiguousarray(v)).to(dev) for k, v in data.items()}
                P = {k: t[rows] for k, t in b.P.items()}
                m = {k: t[rows] for k, t in b.adam_m.items()}
                v = {k: t[rows] for k, t in b.adam_v.items()}
                if dev.type == "cuda" and self.use_graphs:
                    out = self._graph_update(spec, n, P, m, v, b.adam_t[rows], b.lr[rows], batch)
                else:
                    out = ppo_update(spec, P, m, v, b.adam_t[rows], b.lr[rows], batch, cfg)
                if self.events is not None:
                    self._report(group, P, out, data["rew"])
                for k in b.P:
                    b.P[k][rows] = out["P"][k][:n]
                    b.adam_m[k][rows] = out["adam_m"][k][:n]
                    b.adam_v[k][rows] = out["adam_v"][k][:n]
                b.adam_t[rows] = out["adam_t"][:n]
                ro.clear_job(group)
                self.budget.reset(np.asarray(group))
                self.budget.updates += len(group)
                stats.append({k: out[k][:n].float().mean().item()
                              for k in ("pg_loss", "v_loss", "entropy", "approx_kl", "clip_frac")})
        if stats:
            self.last_stats = {k: float(np.mean([s[k] for s in stats])) for k in stats[0]}

    def _report(self, group: list[int], P: dict, out: dict, rew: np.ndarray) -> None:
        """One event per updated agent. weight_step: |new - old| / |old|, comparable with the
        mutation step in the births table."""
        n = len(group)
        def sq(x):
            return x.flatten(1).pow(2).sum(1)
        step = (sum(sq(out["P"][k][:n] - P[k]) for k in P) / sum(sq(P[k]) for k in P).clamp(min=1e-30)).sqrt()
        keys = ("pg_loss", "v_loss", "entropy", "approx_kl", "clip_frac")
        rows = torch.stack([step, *(out[k][:n].float() for k in keys)]).cpu().numpy()   # one transfer
        for i, a in enumerate(group):
            self.events.append(("update", {
                "slot": a, "cost_flops": float(self.budget.cost[a]), "weight_step": float(rows[0, i]),
                "chunk_reward": float(rew[i].sum()), **{k: float(rows[j + 1, i]) for j, k in enumerate(keys)}}))

    @property
    def graph_memory(self) -> int:
        return sum(self._graph_bytes.values())

    def _graph(self, spec, size, device) -> UpdateGraph:
        """The update graph for (spec, size): recorded on first use with its own memory
        pool (so evicting it really frees memory), its footprint measured, and older
        graphs evicted least-recently-used first while the total exceeds the allowance."""
        key = (spec, size)
        g = self._graphs.get(key)
        if g is None:
            torch.cuda.synchronize(device)
            before = torch.cuda.memory_reserved(device)
            g = self._graphs[key] = UpdateGraph(spec, size, self.cfg, _param_shapes(spec), device)
            torch.cuda.synchronize(device)
            self._graph_bytes[key] = max(0, torch.cuda.memory_reserved(device) - before)
            while self.graph_memory > self.graph_memory_budget and len(self._graphs) > 1:
                old = min((k for k in self._graphs if k != key), key=lambda k: self._graph_used.get(k, -1))
                del self._graphs[old], self._graph_bytes[old]
                self._graph_used.pop(old, None)
                self.graph_evictions += 1
                torch.cuda.empty_cache()
        self._graph_used[key] = self._rounds
        return g

    def warm_graphs(self, max_size: int | None = None) -> None:
        """Record every update graph the current buckets can need, up front (recording
        takes ~1 s each; otherwise it happens lazily during the run)."""
        from silsoc.learning.ppo import BATCH_SIZES
        for spec, b in self.pool.buckets.items():
            if b.device.type != "cuda":
                continue
            for s in BATCH_SIZES:
                if s <= (max_size or self.cfg.max_batch):
                    self._graph(spec, s, b.device)

    def _graph_update(self, spec, n, P, m, v, t, lr, batch) -> dict:
        """Pad the group to a recorded batch size and replay that size's update graph."""
        size = padded_size(n)
        g = self._graph(spec, size, t.device)
        if size > n:
            pad = size - n
            P = {k: torch.cat([x, x.new_zeros((pad, *x.shape[1:]))]) for k, x in P.items()}
            m = {k: torch.cat([x, x.new_zeros((pad, *x.shape[1:]))]) for k, x in m.items()}
            v = {k: torch.cat([x, x.new_zeros((pad, *x.shape[1:]))]) for k, x in v.items()}
            t = torch.cat([t, t.new_zeros(pad)])
            lr = torch.cat([lr, lr.new_zeros(pad)])
            dummy = dummy_batch(spec, pad, self.cfg, t.device)   # harmless padding rows
            batch = {k: torch.cat([x, dummy[k]]) for k, x in batch.items()}
        return g.run(P, m, v, t, lr, batch)
