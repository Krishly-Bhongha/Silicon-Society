"""Null-model baselines for comparison (handoff section 10).

THESE ARE NEVER AGENT BEHAVIOUR. Learning agents' behaviour must come only from
learning and evolution (standing instruction 3). These policies exist so every claim
about learned agents can be compared against agents that do not learn, in the same
world under the same sensor trace:

- RandomPolicy: uniformly random valid-looking actions. The weakest null model.
- ForagerPolicy: a hand-written heuristic (go to power, harvest). A scripted
  baseline: if learned agents cannot beat it, learning has added nothing beyond a
  three-line rule.

Both are vectorised over agents (no Python loop), so they can run fast on spare CPU
cores as replay workers.
"""

from __future__ import annotations

import numpy as np

from silsoc import _core

L = _core.obs_layout
V = L.Verb
_N_VERBS = int(V.Count.value)
_N_PEACEFUL = int(V.Take.value)   # the hostile verbs come last


def _pick_rows(rng: np.random.Generator, mask_rows: np.ndarray, score: np.ndarray | None = None):
    """For each agent, pick one valid row: the highest score, random tie-break.
    Returns (row offset, has_valid)."""
    noise = rng.random(mask_rows.shape)
    s = noise if score is None else score + 1e-3 * noise
    s = np.where(mask_rows.astype(bool), s, -np.inf)
    return np.argmax(s, axis=1), np.isfinite(s.max(axis=1))


class RandomPolicy:
    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def __call__(self, env, idx: np.ndarray) -> None:
        n = len(idx)
        rng = self.rng
        verb = rng.integers(0, _N_VERBS if env.world.params.conflict.enabled else _N_PEACEFUL, size=n)
        mask = np.asarray(env.mask)[idx]
        nbr, _ = _pick_rows(rng, mask[:, L.kNbr0:L.kNbr0 + L.kMaxNbr])
        agt, _ = _pick_rows(rng, mask[:, L.kAgent0:L.kAgent0 + L.kMaxAgents])
        target = np.where(verb == int(V.Move.value), L.kNbr0 + nbr, L.kAgent0 + agt)
        env.verb[idx] = verb
        env.target[idx] = target
        env.qty[idx] = rng.integers(0, L.kQtyBins, size=n)
        env.item[idx] = rng.integers(0, 2, size=n)


class ForagerPolicy:
    """Scripted: harvest when on a stocked power host and not full; otherwise move to
    the neighbour with the most visible energy (power hosts first)."""

    def __init__(self, seed: int = 0, full: float = 0.9) -> None:
        self.rng = np.random.default_rng(seed)
        self.full = full

    def __call__(self, env, idx: np.ndarray) -> None:
        obs = np.asarray(env.obs)[idx]
        mask = np.asarray(env.mask)[idx]
        energy = obs[:, L.kSelf, L.kSelfEnergy]
        host = obs[:, L.kHost]
        here_ok = (host[:, L.kHostIsPower] > 0) & (host[:, L.kHostEnergy] > 0.01)
        nbrs = obs[:, L.kNbr0:L.kNbr0 + L.kMaxNbr]
        score = nbrs[:, :, L.kHostIsPower] * 10.0 + nbrs[:, :, L.kHostEnergy]
        best, _ = _pick_rows(self.rng, mask[:, L.kNbr0:L.kNbr0 + L.kMaxNbr], score)

        harvest = here_ok & (energy < self.full)
        stay = here_ok & ~harvest
        env.verb[idx] = np.where(harvest, int(V.Harvest.value),
                                 np.where(stay, int(V.Noop.value), int(V.Move.value)))
        env.target[idx] = L.kNbr0 + best
        env.qty[idx] = L.kQtyBins - 1  # harvest all the space it can
        env.item[idx] = 0
