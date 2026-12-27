"""Inheritance with mutation (handoff 4.8, step 10a).

Lamarckian only: a child starts from its parent's CURRENT learned weights plus noise,
with a fresh optimizer, zero hidden state and (later) empty social memory. With two
parents, weights come from ONE parent chosen at random (averaging independently trained
networks breaks them); every other trait comes from either parent at random.

Mutation (all probabilities and scales proposed, DESIGN_STATUS step 10a):
  weights          + N(0, 1) * mutation_scale * RMS(tensor)   (relative noise)
  mutation_scale   * exp(N(0, 0.1))                           (log-normal, stays > 0)
  learning_rate    * exp(N(0, 0.1))
  reward weights   + N(0, 0.02 * max(1, |w|))                 (drives can switch on)
  brain size       5%: one size up or down; weights cropped/padded, not re-initialised
  thinking depth   5%: +-1 (weights fit unchanged: depth reuses the same GRU)
  repro mode       1%: flips (a run setting: 0 keeps a budding-only world, stage 1)
  kin tag          + N(0, 0.05)  (from the parent whose weights the child carries;
                   founders' tags are N(0, 1), so lines stay recognisable for ~100s of births)

All randomness comes from one NumPy generator: deterministic given the seed.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import torch

from silsoc.brains.batched import _param_shapes, init_params
from silsoc.brains.flops import HIDDEN_SIZES, MAX_DEPTH, BrainSpec
from silsoc.genome import Genome

P_SIZE = 0.05
P_DEPTH = 0.05
P_MODE = 0.01
SIGMA_LOG = 0.1
SIGMA_REWARD = 0.02
SIGMA_KIN = 0.05

# Axis meaning of every parameter, for cropping/padding when the brain size changes.
# F: observation features (fixed), d: embedding, H: hidden, G: the 3 GRU gates x H, K: heads.
_AXES = {
    "enc_w1": "Fd", "enc_b1": "d", "enc_w2": "dd", "enc_b2": "d", "att_q": "Hd",
    "gru_wi": "dG", "gru_bi": "G", "gru_wh": "HG", "gru_bh": "G",
    "head_w": "HK", "head_b": "K", "tgt_q": "Hd",
}


def mutate_spec(spec: BrainSpec, rng: np.random.Generator) -> BrainSpec:
    hidden, depth = spec.hidden, spec.depth
    if rng.random() < P_SIZE:
        i = HIDDEN_SIZES.index(hidden) + (1 if rng.random() < 0.5 else -1)
        hidden = HIDDEN_SIZES[min(max(i, 0), len(HIDDEN_SIZES) - 1)]
    if rng.random() < P_DEPTH:
        depth = min(max(depth + (1 if rng.random() < 0.5 else -1), 0), MAX_DEPTH)
    return BrainSpec(hidden, depth)


def child_genome(parents: list[Genome], rng: np.random.Generator, p_mode: float = P_MODE) -> Genome:
    """The child's heritable traits (lineage fields are set by the pool). With two
    parents each trait comes from one of them at random; weights' parent is chosen
    separately in child_weights."""
    pick = lambda field: getattr(parents[int(rng.integers(len(parents)))], field)  # noqa: E731
    reward = np.array([pick("reward_w")[k] for k in range(len(parents[0].reward_w))]) \
        if len(parents) > 1 else parents[0].reward_w.copy()
    g = Genome(
        spec=mutate_spec(pick("spec"), rng),
        reward_w=reward + rng.normal(0.0, SIGMA_REWARD * np.maximum(1.0, np.abs(reward))),
        learning_rate=pick("learning_rate") * float(np.exp(rng.normal(0.0, SIGMA_LOG))),
        mutation_scale=pick("mutation_scale") * float(np.exp(rng.normal(0.0, SIGMA_LOG))),
        repro_mode=pick("repro_mode"),
    )
    if rng.random() < p_mode:
        g = dataclasses.replace(g, repro_mode=1 - g.repro_mode)
    return g


def child_kin_tag(tag: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return (tag + rng.normal(0.0, SIGMA_KIN, size=tag.shape)).astype(np.float32)


def _resize(name: str, t: torch.Tensor, old: BrainSpec, new: BrainSpec, fresh: torch.Tensor) -> torch.Tensor:
    """Crop or pad a parameter to the new spec's shape, keeping every overlapping entry
    (GRU gate blocks are resized per gate, never mixed). New entries take the values of
    a fresh initialisation (fresh), so padded units start like a newborn's."""
    dims = {"F": None, "K": None, "d": (old.embed, new.embed), "H": (old.hidden, new.hidden),
            "G": (old.hidden, new.hidden)}
    out = fresh.clone()
    src = t
    dst_idx, src_idx = [], []
    for ax, kind in enumerate(_AXES[name]):
        if kind == "G":
            o, n = dims["G"]
            src = src.reshape(*src.shape[:ax], 3, o, *src.shape[ax + 1:])
            out = out.reshape(*out.shape[:ax], 3, n, *out.shape[ax + 1:])
            m = min(o, n)
            src_idx += [slice(None), slice(0, m)]
            dst_idx += [slice(None), slice(0, m)]
        elif dims[kind] is None:
            src_idx.append(slice(None))
            dst_idx.append(slice(None))
        else:
            m = min(dims[kind])
            src_idx.append(slice(0, m))
            dst_idx.append(slice(0, m))
    out[tuple(dst_idx)] = src[tuple(src_idx)]
    return out.reshape(fresh.shape)


def child_weights(parent_params: dict[str, torch.Tensor], parent_spec: BrainSpec,
                  child: Genome, rng: np.random.Generator, seed: int) -> dict[str, torch.Tensor]:
    """The child's initial weights (CPU): the parent's current weights, resized if the
    brain size mutated, plus relative Gaussian noise at the child's mutation scale."""
    fresh = init_params(child.spec, seed)
    out = {}
    for name, w in parent_params.items():
        w = w.detach().cpu().float()
        if child.spec != parent_spec and _param_shapes(child.spec)[name] != tuple(w.shape):
            w = _resize(name, w, parent_spec, child.spec, fresh[name])
        rms = float(w.pow(2).mean().sqrt()) if w.numel() else 0.0
        noise = rng.standard_normal(tuple(w.shape)).astype(np.float32)
        out[name] = w + torch.from_numpy(noise) * (child.mutation_scale * max(rms, 1e-3))
    return out
