"""Checkpoints: save a whole run and continue it bit-identically (step 11).

A checkpoint holds everything that can influence the future: the C++ world, every brain
with its optimizer and hidden state, genomes, random generators, unfinished rollouts and
part-paid learning updates. Not saved, because it is rebuilt without changing results:
CUDA graphs and staging buffers.

Bucket row order and capacity ARE saved: a batched matrix product may round differently
when an agent sits in another row or the batch has another size.

Files contain only tensors, numbers, strings and plain containers, so they load with
torch's weights_only mode, which cannot execute code from the file.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from silsoc.brains.batched import BrainBucket
from silsoc.brains.flops import BrainSpec
from silsoc.genome import Genome

FORMAT = 2             # 2: life records (step 13)

# Every attribute of the stateful objects, sorted into saved and rebuilt. A test compares
# these with the live objects, so a new attribute cannot be forgotten silently.
_POOL_ARRAYS = ("reward_w", "last_logp", "last_value", "last_entropy", "last_h", "id_of", "verb_total")
POOL_SAVED = {*_POOL_ARRAYS, "seed", "memory_budget", "memory_used", "buckets", "spec_of", "genome_of",
              "rng", "evo_rng", "lineage", "births"}
POOL_REBUILT = {"world", "device", "events", "mode_mutation", "_origin"}      # _origin: empty between ticks
ROLLOUT_SMALL = ("boot", "cur", "ptr", "job", "acc_r", "acc_d")          # one entry per slot
ROLLOUT_ROWS = ("obs", "mask", "logp", "value", "rew", "disc", "hs")     # big: rows in use only
ROLLOUT_SAVED = {*ROLLOUT_SMALL, *ROLLOUT_ROWS, "acts"}
ROLLOUT_REBUILT = {"T", "piece", "gamma"}                                # from the config
BUDGET_ARRAYS = ("cost", "paid", "pending", "waiting")
BUDGET_SAVED = {*BUDGET_ARRAYS, "total_paid", "updates"}
LEARNER_SAVED = {"rollout", "budget", "_rounds", "_alive", "last_stats", "graph_evictions"}
LEARNER_REBUILT = {"env", "pool", "cfg", "reward_scale", "_graphs", "_graph_bytes", "_graph_used",
                   "use_graphs", "graph_memory_budget", "events"}


def _t(a: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.array(a))          # a copy, detached from live buffers


def _rng_state(rng: np.random.Generator) -> str:
    return json.dumps(rng.bit_generator.state)    # holds 128-bit integers: text is safest


def genome_to_dict(g: Genome) -> dict:
    return {
        "spec": (g.spec.hidden, g.spec.depth), "reward_w": [float(x) for x in g.reward_w],
        "learning_rate": float(g.learning_rate), "mutation_scale": float(g.mutation_scale),
        "repro_mode": int(g.repro_mode),
        "kin_tag": None if g.kin_tag is None else [float(x) for x in g.kin_tag],
        "genome_id": int(g.genome_id), "parents": tuple(int(p) for p in g.parents),
        "founder": int(g.founder), "generation": int(g.generation),
    }


def genome_from_dict(d: dict) -> Genome:
    return Genome(**{**d, "spec": BrainSpec(*d["spec"])})


# ---- the brain pool ---------------------------------------------------------------------

def _bucket_tensors(b: BrainBucket) -> dict[str, torch.Tensor]:
    """Every per-row tensor under a stable name, including any added later."""
    prefix = {id(b.P): "P.", id(b.adam_m): "m.", id(b.adam_v): "v."}
    return {("" if c is None else prefix[id(c)]) + k: b._get(c, k) for c, k in b._row_tensors()}


def pool_state(pool) -> dict:
    return {
        "seed": pool.seed, "memory_budget": pool.memory_budget, "memory_used": int(pool.memory_used),
        "births": int(pool.births), "rng": _rng_state(pool.rng), "evo_rng": _rng_state(pool.evo_rng),
        "arrays": {k: _t(getattr(pool, k)) for k in _POOL_ARRAYS},
        "genomes": {int(a): genome_to_dict(g) for a, g in pool.genome_of.items()},
        "lineage": {int(k): (tuple(int(p) for p in v[0]), int(v[1]), int(v[2]), int(v[3]))
                    for k, v in pool.lineage.items()},
        "buckets": [{"spec": (spec.hidden, spec.depth), "agents": [int(a) for a in b.agents],
                     "capacity": b.capacity,
                     "rows": {k: t[: b.n].detach().cpu().clone() for k, t in _bucket_tensors(b).items()}}
                    for spec, b in pool.buckets.items()],
    }


def load_pool(pool, s: dict) -> None:
    """Restore into a new, empty pool attached to the restored world."""
    if pool.spec_of:
        raise ValueError("load_pool needs an empty pool")
    pool.seed, pool.memory_budget = s["seed"], s["memory_budget"]
    pool.memory_used, pool.births = s["memory_used"], s["births"]
    pool.rng.bit_generator.state = json.loads(s["rng"])
    pool.evo_rng.bit_generator.state = json.loads(s["evo_rng"])
    for k in _POOL_ARRAYS:
        getattr(pool, k)[...] = s["arrays"][k].numpy()
    pool.genome_of = {a: genome_from_dict(d) for a, d in s["genomes"].items()}
    pool.spec_of = {a: g.spec for a, g in pool.genome_of.items()}
    pool.lineage = dict(s["lineage"])
    pool.buckets = {}
    for d in s["buckets"]:
        spec = BrainSpec(*d["spec"])
        b = pool.buckets[spec] = BrainBucket(spec, pool.device, capacity=d["capacity"])
        b.agents, b.n = list(d["agents"]), len(d["agents"])
        for name, t in _bucket_tensors(b).items():
            t[: b.n] = d["rows"][name].to(pool.device)


# ---- the learner ------------------------------------------------------------------------

def learner_state(lrn) -> dict:
    ro, bud = lrn.rollout, lrn.budget
    used = np.flatnonzero((ro.ptr > 0) | (ro.job >= 0))   # rows holding data that will be read
    return {
        "small": {k: _t(getattr(ro, k)) for k in ROLLOUT_SMALL}, "used": _t(used),
        "rows": {k: _t(getattr(ro, k)[used]) for k in ROLLOUT_ROWS},
        "acts": {k: _t(v[used]) for k, v in ro.acts.items()},
        "budget": {k: _t(getattr(bud, k)) for k in BUDGET_ARRAYS},
        "total_paid": float(bud.total_paid), "updates": int(bud.updates),
        "rounds": int(lrn._rounds), "alive": _t(lrn._alive), "graph_evictions": int(lrn.graph_evictions),
        "last_stats": {k: float(v) for k, v in lrn.last_stats.items()},
    }


def load_learner(lrn, s: dict) -> None:
    ro, bud = lrn.rollout, lrn.budget
    for k in ROLLOUT_SMALL:
        getattr(ro, k)[...] = s["small"][k].numpy()
    used = s["used"].numpy()
    for k in ROLLOUT_ROWS:
        getattr(ro, k)[used] = s["rows"][k].numpy()
    for k, v in s["acts"].items():
        ro.acts[k][used] = v.numpy()
    for k in BUDGET_ARRAYS:
        getattr(bud, k)[...] = s["budget"][k].numpy()
    bud.total_paid, bud.updates = s["total_paid"], s["updates"]
    lrn._rounds, lrn.graph_evictions = s["rounds"], s["graph_evictions"]
    lrn._alive = s["alive"].numpy().copy()
    lrn.last_stats = dict(s["last_stats"])


# ---- files ------------------------------------------------------------------------------

def replace_file(tmp: Path, path: Path) -> None:
    """Atomic rename. Retries because Windows refuses while another program (a sync
    client, a virus scanner) briefly holds the file."""
    for attempt in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.1)


def save_checkpoint(path: str | Path, world, pool, learner=None, extra: dict | None = None) -> None:
    """Between ticks only. Written to a temporary file first, so a crash while saving
    can never destroy an existing checkpoint."""
    path = Path(path)
    data = {
        "format": FORMAT, "tick": int(world.tick_count), "world_hash": f"{world.state_hash():016x}",
        "world": torch.frombuffer(bytearray(world.save_state()), dtype=torch.uint8),
        "pool": pool_state(pool), "learner": None if learner is None else learner_state(learner),
        "extra": extra or {},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    replace_file(tmp, path)


def load_checkpoint(path: str | Path, world, pool, learner=None) -> dict:
    """Restore into a freshly built world, pool and learner made from the same config.
    Returns the `extra` dictionary."""
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data["format"] != FORMAT:
        raise RuntimeError(f"checkpoint format {data['format']}, this code reads {FORMAT}")
    if (data["learner"] is None) != (learner is None):
        raise RuntimeError("checkpoint and run disagree on whether learning is enabled")
    world.load_state(data["world"].numpy().tobytes())
    if f"{world.state_hash():016x}" != data["world_hash"]:
        raise RuntimeError("restored world does not match the saved one")
    load_pool(pool, data["pool"])
    if learner is not None:
        load_learner(learner, data["learner"])
    return data["extra"]
