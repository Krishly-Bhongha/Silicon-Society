"""Run logs as Parquet tables (step 11). Reads the simulation, never changes it.

Tables (one folder each under the run directory):
  metrics       one row every `metrics_every` ticks: ledger totals over the interval,
                population, traits, verbs chosen, learning
  births        one row per genome that ever got a brain: lineage and heritable traits
  deaths        genome id, tick, age
  interactions  every gift, theft and attack: who, to whom, how much, kin-tag distance
  agents        every `agents_every` ticks, one row per living agent
  perf          wall-clock time and memory (the only table that differs between replays)

Rows are written only by flush(), which the run calls with every checkpoint: a table is a
sequence of part files, each ending exactly at a checkpoint. A resumed run therefore
continues the log with no missing and no repeated ticks.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from silsoc import _core
from silsoc.brains.flops import HIDDEN_SIZES
from silsoc.evolution.diversity import weight_spread
from silsoc.genome import KIN_DIMS, REWARD_SIGNALS
from silsoc.logging.checkpoint import replace_file

TABLES = ("metrics", "births", "deaths", "interactions", "agents", "perf")
LEDGER = tuple(k for k in dir(_core.EnergyLedger) if not k.startswith("_"))
VERBS = tuple(v.name for v in sorted(_core.obs_layout.Verb, key=lambda v: v.value) if v.name != "Count")


def read_table(run_dir: str | Path, name: str) -> pa.Table:
    """A whole table of a run (all parts, in tick order)."""
    parts = sorted((Path(run_dir) / name).glob("part-*.parquet"))
    if not parts:
        raise FileNotFoundError(f"no '{name}' table in {run_dir}")
    return pa.concat_tables([pq.read_table(p) for p in parts], promote_options="default")


def discard_after(run_dir: str | Path, tick: int) -> int:
    """Set aside log parts written after `tick` (the checkpoint being resumed): those ticks
    will be computed again. Moved to discarded/, not deleted. Returns how many."""
    run_dir, moved = Path(run_dir), 0
    for name in (*TABLES, "weights"):
        for p in sorted((run_dir / name).glob("*-*.*")):
            if int(p.stem.split("-")[1]) > tick:
                dst = run_dir / "discarded" / name / f"{p.stem}-{time.time_ns()}{p.suffix}"
                dst.parent.mkdir(parents=True, exist_ok=True)
                replace_file(p, dst)
                moved += 1
    return moved


class ParquetLogger:
    def __init__(self, run_dir: str | Path, world, pool, learner=None,
                 metrics_every: int = 10, agents_every: int = 500) -> None:
        self.dir = Path(run_dir)
        self.world, self.pool, self.learner = world, pool, learner
        self.metrics_every, self.agents_every = metrics_every, agents_every
        self.rows: dict[str, list[dict]] = {t: [] for t in TABLES}
        if pool.events is None:
            pool.events = []
        self._prev = self._totals()
        self.restart_clock()

    def restart_clock(self) -> None:
        self._t0, self._tick0 = time.perf_counter(), int(self.world.tick_count)

    # ---- cumulative counters: metrics rows hold differences between them ----
    def _totals(self) -> dict[str, float]:
        ledger = self.world.total_ledger
        d = {k: getattr(ledger, k) for k in LEDGER}
        d.update({f"verb_{v}": int(n) for v, n in zip(VERBS, self.pool.verb_total)})
        if self.learner is not None:
            d["updates"] = int(self.learner.budget.updates)
            d["learning_flops"] = float(self.learner.budget.total_paid)
        return d

    def state(self) -> dict:
        """Saved in checkpoints, so an interval cut by a checkpoint still adds up."""
        return dict(self._prev)

    def load_state(self, s: dict) -> None:
        self._prev = dict(s)
        self.restart_clock()

    # ---- called after every tick ----
    def after_tick(self, inflow_scale: float, shed_scale: float) -> None:
        t = int(self.world.tick_count)
        self._interactions(t)
        self._drain_events()
        if t % self.metrics_every == 0:
            self.rows["metrics"].append(self._metrics(t, inflow_scale, shed_scale))
        if t % self.agents_every == 0:
            self._agents(t)

    def _drain_events(self) -> None:
        for tick, what, g in self.pool.events:
            if what == "birth":
                self.rows["births"].append(self._birth(tick, g))
            else:
                born = self.pool.lineage[int(g.genome_id)][3]
                self.rows["deaths"].append({"tick": tick, "id": int(g.genome_id), "founder": int(g.founder),
                                            "age": tick - born})
        self.pool.events.clear()

    @staticmethod
    def _birth(tick: int, g) -> dict:
        r = {"tick": tick, "id": int(g.genome_id),
             "parent_a": int(g.parents[0]) if g.parents else 0,       # 0: a founder
             "parent_b": int(g.parents[1]) if len(g.parents) > 1 else 0,
             "founder": int(g.founder), "generation": int(g.generation),
             "hidden": g.spec.hidden, "depth": g.spec.depth, "repro_mode": int(g.repro_mode),
             "learning_rate": float(g.learning_rate), "mutation_scale": float(g.mutation_scale)}
        r.update({f"reward_{k}": float(x) for k, x in zip(REWARD_SIGNALS, g.reward_w)})
        r.update({f"kin_{i}": float(g.kin_tag[i]) for i in range(KIN_DIMS)})
        return r

    def _interactions(self, t: int) -> None:
        w = self.world
        gifts, strikes = w.gifts_last, w.strikes_last
        if not gifts and not strikes:
            return
        # Deaths come after births within a tick, so a slot freed this tick still holds its
        # owner's id and tag here: right even for a victim that just died.
        ids, tags = np.asarray(w.agent_id), np.asarray(w.agent_kin_tag).reshape(-1, KIN_DIMS)

        def row(kind, a, b, energy, share, damage):
            return {"tick": t, "kind": kind, "from": int(ids[a]), "to": int(ids[b]), "energy": float(energy),
                    "share": float(share), "damage": float(damage),
                    "kin_distance": float(np.linalg.norm(tags[a] - tags[b]))}
        out = self.rows["interactions"]
        out += [row("give", a, b, e, s, 0.0) for a, b, e, s in gifts]
        out += [row("attack" if hit else "take", a, b, e, 0.0, d) for a, b, hit, e, d in strikes]

    def _metrics(self, t: int, inflow: float, shed: float) -> dict:
        w, now = self.world, self._totals()
        r = {"tick": t, "inflow_scale": float(inflow), "shed_scale": float(shed)}
        r.update({k: now[k] - self._prev[k] for k in now})
        self._prev = now
        alive = np.asarray(w.agent_alive).astype(bool)

        def col(name):
            return np.asarray(getattr(w, "agent_" + name))[alive]

        def q(x, p):
            return float(np.quantile(x, p)) if len(x) else 0.0

        def mean(x):
            return float(x.mean()) if len(x) else 0.0

        energy, share, age = col("energy"), col("share"), col("age")
        wear = col("wear_rev") + col("wear_irr")
        temp = w.params.ambient + np.asarray(w.heat) / w.params.heat_capacity
        r.update(alive=int(alive.sum()), host_energy=float(np.sum(w.energy)), owned_share=float(share.sum()),
                 salvage=float(np.sum(w.salvage)), energy_median=q(energy, .5), share_median=q(share, .5),
                 age_median=q(age, .5), age_p90=q(age, .9), age_max=q(age, 1.0), wear_median=q(wear, .5),
                 temp_mean=float(temp.mean()), temp_max=float(temp.max()))
        gs = [self.pool.genome_of[a] for a in sorted(self.pool.genome_of)]

        def trait(f):
            return np.array([f(g) for g in gs], dtype=float)

        lines = np.unique([g.founder for g in gs], return_counts=True)[1] if gs else np.zeros(0)
        hidden, generation = trait(lambda g: g.spec.hidden), trait(lambda g: g.generation)
        r.update(founder_lines=len(lines), largest_line=float(lines.max() / len(gs)) if gs else 0.0,
                 generation_mean=mean(generation), generation_max=q(generation, 1.0),
                 pairing=mean(trait(lambda g: g.repro_mode)), hidden_mean=mean(hidden),
                 depth_mean=mean(trait(lambda g: g.spec.depth)),
                 learning_rate_median=q(trait(lambda g: g.learning_rate), .5),
                 mutation_scale_median=q(trait(lambda g: g.mutation_scale), .5),
                 brain_bytes=int(self.pool.memory_used))
        r.update({f"brains_h{h}": int((hidden == h).sum()) for h in HIDDEN_SIZES})
        r.update({f"reward_{k}_median": q(trait(lambda g, i=i: g.reward_w[i]), .5)
                  for i, k in enumerate(REWARD_SIGNALS)})
        stats = self.learner.last_stats if self.learner is not None else {}
        r.update({f"ppo_{k}": float(stats.get(k, np.nan))
                  for k in ("pg_loss", "v_loss", "entropy", "approx_kl", "clip_frac")})
        return r

    def _agents(self, t: int) -> None:
        w = self.world
        spread = weight_spread(self.pool)
        for a in np.flatnonzero(np.asarray(w.agent_alive)).tolist():
            g = self.pool.genome_of[a]
            self.rows["agents"].append({
                "tick": t, "id": int(w.agent_id[a]), "founder": int(g.founder), "generation": int(g.generation),
                "site": int(w.agent_site[a]), "age": int(w.agent_age[a]), "energy": float(w.agent_energy[a]),
                "share": float(w.agent_share[a]), "wear": float(w.agent_wear_rev[a] + w.agent_wear_irr[a]),
                "hidden": g.spec.hidden, "depth": g.spec.depth,
                # how different the weights are within this brain's bucket (0: clones or alone)
                "weight_spread": float(spread.get(f"H{g.spec.hidden}d{g.spec.depth}", 0.0))})

    # ---- called with every checkpoint ----
    def flush(self) -> None:
        self._drain_events()     # the founders, before the first tick
        t = int(self.world.tick_count)
        cuda, lrn = self.pool.device.type == "cuda", self.learner
        self.rows["perf"].append({
            "tick": t, "wall_time": time.time(),
            "ticks_per_s": (t - self._tick0) / max(time.perf_counter() - self._t0, 1e-9),
            "gpu_reserved": int(torch.cuda.memory_reserved()) if cuda else 0,
            "gpu_free": int(torch.cuda.mem_get_info()[0]) if cuda else 0,
            "graph_bytes": int(lrn.graph_memory) if lrn is not None else 0,
            "graph_evictions": int(lrn.graph_evictions) if lrn is not None else 0})
        for name, rows in self.rows.items():
            if not rows:
                continue
            path = self.dir / name / f"part-{t:010d}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            pq.write_table(pa.Table.from_pylist(rows), tmp, compression="zstd")
            replace_file(tmp, path)
            rows.clear()
        self.restart_clock()
