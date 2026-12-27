"""One live world plus its environment feed, driven by the tick protocol.

    env = SiliconEnv(params, feed)
    for _ in range(n):
        env.step(policy)          # think -> policy writes actions -> apply -> physics

A policy is any callable policy(env, idx) that writes env.verb/target/qty/item at the
agent indices `idx` (the agents whose decision completed this tick), reading env.obs
and env.mask at those indices. Brains (step 8) and the null-model baselines
(silsoc.analysis.baselines) both use this interface. Nothing here loops over agents.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from silsoc import _core
from silsoc.sensors import EnvironmentFeed

L = _core.obs_layout


class SiliconEnv:
    def __init__(self, params: "_core.WorldParams", feed: EnvironmentFeed) -> None:
        self.world = _core.World(params)
        self.feed = feed
        w = self.world
        # Zero-copy views. The C++ buffers never reallocate, so these stay valid.
        self.obs = w.obs            # [max_agents, E, F] float32, read-only
        self.mask = w.obs_mask      # [max_agents, E] uint8, read-only
        self.ids = w.obs_ids        # [max_agents, E] uint64 identity codes, read-only
        self.verb = w.act_verb      # [max_agents] int32, writable
        self.target = w.act_target
        self.qty = w.act_qty
        self.item = w.act_item

    # ---- tick protocol ----
    def think(self) -> np.ndarray:
        """Spend compute on decisions; return indices of agents that decided this tick."""
        self.world.think()
        return np.flatnonzero(np.asarray(self.world.agent_decided))

    def act(self) -> None:
        self.world.apply_actions()

    def tick(self) -> "_core.Environment":
        env = self.feed.environment(self.world.tick_count)
        self.world.tick(env)
        return env

    def step(self, policy: Callable[["SiliconEnv", np.ndarray], None] | None) -> np.ndarray:
        idx = self.think()
        if policy is not None and len(idx):
            policy(self, idx)
        self.act()
        self.tick()
        # A policy that keeps per-agent state (a BrainPool) catches up with the world's
        # births and deaths right away, so a newborn's first observation already shows
        # its own inherited traits.
        sync = getattr(policy, "sync", None)
        if sync is not None:
            sync()
        return idx
