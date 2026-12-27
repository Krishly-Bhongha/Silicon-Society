"""Diversity and lineage measures (gene's-eye view, step 10).

What persists is code and weights, not individuals, so these measure the population
as a gene pool: how many founder lines still carry weights, how spread out the weights
are within each brain size, and how the heritable traits are distributed.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import torch


def weight_spread(pool) -> dict:
    """Per bucket: mean over parameter tensors of (std across members / RMS), a
    scale-free measure of how different the members' weights are (0 = clones)."""
    out = {}
    for spec, b in sorted(pool.buckets.items(), key=lambda kv: (kv[0].hidden, kv[0].depth)):
        if b.n < 2:
            continue
        vals = []
        for t in b.P.values():
            x = t[:b.n].detach().float()
            rms = x.pow(2).mean().sqrt().clamp_min(1e-12)
            vals.append(float(x.std(0).mean() / rms))
        out[f"H{spec.hidden}d{spec.depth}"] = float(np.mean(vals))
    return out


@torch.no_grad()
def diversity_report(pool) -> dict:
    gs = [pool.genome_of[a] for a in sorted(pool.genome_of)]
    if not gs:
        return {"alive": 0}
    founders = Counter(g.founder for g in gs)
    rw = np.stack([g.reward_w for g in gs])
    return {
        "alive": len(gs),
        "founder_lines": len(founders),                 # surviving weight lines
        "largest_line_frac": max(founders.values()) / len(gs),
        "generation_mean": float(np.mean([g.generation for g in gs])),
        "generation_max": int(max(g.generation for g in gs)),
        "pairing_frac": float(np.mean([g.repro_mode for g in gs])),
        "brains": dict(Counter(f"H{g.spec.hidden}d{g.spec.depth}" for g in gs)),
        "lr_median": float(np.median([g.learning_rate for g in gs])),
        "mutation_median": float(np.median([g.mutation_scale for g in gs])),
        "reward_mean": rw.mean(0).round(4).tolist(),
        "reward_std": rw.std(0).round(4).tolist(),
        "weight_spread": weight_spread(pool),
        "births_total": pool.births,
    }
