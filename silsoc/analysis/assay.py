"""Skill assay: how long do these brains live in a fresh, standard world? (step 12)

During a run, lifetimes change for reasons that are not skill: crowding, inherited wealth,
other agents. So saved brains are tested apart from their run: a network they never saw,
founders' starting energy and share, births and learning switched off, constant power.
Comparisons run in the same networks and pay the same price per decision:

  founders   the run's own generation 0
  drift      founders after as many rounds of mutation as the evolved brains, but WITHOUT
             selection: what accumulates by chance alone
  random     uniformly random actions     }  null models, never agent behaviour
  forager    the scripted three-line rule }  (silsoc.analysis.baselines)

Lifetimes are cut off at `ticks`, so a mean is a "mean lifetime up to `ticks`".
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import torch

from silsoc.analysis.baselines import ForagerPolicy, RandomPolicy
from silsoc.brains import BrainPool, configure_torch
from silsoc.brains.flops import decision_flops
from silsoc.config import world_params
from silsoc.env import SiliconEnv
from silsoc.evolution.inherit import child_genome, child_weights
from silsoc.genome import Genome
from silsoc.logging.checkpoint import genome_from_dict
from silsoc.sensors import EnvironmentFeed, InflowMapping, SensorReading

Brain = tuple[Genome, dict[str, torch.Tensor]]


def load_brains(path: str | Path) -> list[Brain]:
    """A weight snapshot of a run (runs/<run>/weights/tick-*.pt)."""
    data = torch.load(path, map_location="cpu", weights_only=True)
    return [(genome_from_dict(b["genome"]), b["params"]) for b in data["brains"]]


def drift(founders: list[Brain], generations: list[int], cfg: dict, seed: int) -> list[Brain]:
    """Lines of descent without selection: each starts at a random founder and mutates once
    per generation, by the same rules as births in the run."""
    rng = np.random.default_rng([seed, 77])
    out = []
    for n in generations:
        g, p = founders[int(rng.integers(len(founders)))]
        for _ in range(n):
            child = child_genome([g], rng, cfg["evolution"]["mode_mutation"])
            p = child_weights(p, g.spec, child, rng, int(rng.integers(2**62)))
            g = child
        out.append((g, p))
    return out


def lifetimes(cfg: dict, brains: list[Brain], seed: int, ticks: int = 3000, policy: str | None = None) -> np.ndarray:
    """Lifetime of every brain, all living together in one fresh world. With policy "random"
    or "forager" the same bodies (same price per decision) act by that rule instead."""
    configure_torch(1)
    p = world_params({**cfg, "seed": seed})
    p.birth_cost = 1e9                       # nobody can afford a child
    reading = SensorReading(**cfg["sensors"]["reading"])
    env = SiliconEnv(p, EnvironmentFeed.scripted(lambda _t: reading, InflowMapping()))
    w, f = env.world, cfg["founders"]
    power = np.flatnonzero(np.asarray(w.is_power))
    order = np.random.default_rng([seed, 78]).permutation(len(brains))   # who starts where
    slots = np.empty(len(brains), int)
    for i, k in enumerate(order):
        slots[k] = w.spawn_agent(int(power[i % len(power)]), f["energy"], f["share"])
    if policy is None:
        act = BrainPool(w, device="cpu", seed=seed)
        for a, (g, params) in zip(slots, brains):
            act.add_agent(int(a), dataclasses.replace(g, genome_id=-1, founder=-1, parents=()), params)
    else:
        act = {"random": RandomPolicy, "forager": ForagerPolicy}[policy](seed)
        for a, (g, _) in zip(slots, brains):
            w.set_decision_cost(int(a), float(decision_flops(g.spec)))
    life = np.zeros(len(brains))
    for _ in range(ticks):
        env.step(act)
        alive = np.asarray(w.agent_alive)[slots].astype(bool)
        life += alive
        if not alive.any():
            break
    if w.total_ledger.births:
        raise RuntimeError("a birth happened in the assay")
    return life


def weight_growth(evolved: list[Brain], founders: list[Brain]) -> float:
    """Median size (RMS) of evolved weights relative to founders'. Relative mutation noise
    makes weights grow over generations; watched here because it must stay moderate."""
    def rms(brains):
        return np.median([np.median([float(t.pow(2).mean().sqrt()) for t in p.values() if t.ndim > 1])
                          for _, p in brains])
    return float(rms(evolved) / rms(founders))
