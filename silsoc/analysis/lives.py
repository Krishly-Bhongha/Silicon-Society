"""Answers from the life records of a run (step 13): who learned how much, where energy and
compute went, what agents died of, why births failed, and how brain sizes compare.

    python scripts/run_experiment.py --stats runs/stage1-s0

Averages "per life" cover finished lives only and lean towards short ones: most lives that end
early have ended, long ones may still be running. Shares of time, energy and compute cover all
time lived, by the dead and the living. Everything here describes one run; differences between
groups of agents in it are not experiments (big brains also differ in ancestry).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from silsoc import _core
from silsoc.logging import read_table

# Largest drain on an agent's energy just before it died -> what we call it.
DRAINS = {
    "staying alive": ("out_body", "out_leak"), "worn body": ("out_wear",), "thinking": ("out_thinking",),
    "learning": ("out_learning",), "fighting": ("out_fighting",), "robbed": ("out_robbed",),
    "having children": ("out_birth_cost", "out_to_children"), "giving": ("out_gifts",),
    "repair and reclaiming": ("out_repair", "out_reclaiming"),
}


def _table(run: Path, name: str) -> dict[str, np.ndarray]:
    try:
        return {k: np.asarray(v) for k, v in read_table(run, name).to_pydict().items()}
    except FileNotFoundError:
        return {}


def last_drain(deaths: dict[str, np.ndarray]) -> np.ndarray:
    """For every death, the largest use of energy over its last moments (half-life 50 ticks).
    Every death is an empty store; this says what emptied it, not what would have saved it."""
    sums = np.stack([sum(deaths[f"recent_{c}"] for c in cols) for cols in DRAINS.values()])
    return np.array(list(DRAINS))[sums.argmax(0)]


def summary(run: str | Path) -> dict:
    run = Path(run)
    dead, births, agents, upd = (_table(run, n) for n in ("deaths", "births", "agents", "updates"))
    m = _table(run, "metrics")
    if "ticks_learning" not in (dead or agents):
        raise ValueError(f"{run} was recorded before life records existed (step 13)")
    if agents:                                        # the living, at the last snapshot
        last = agents["tick"] == agents["tick"].max()
        agents = {k: v[last] for k, v in agents.items()}
        if dead:                                      # a life is counted once
            new = ~np.isin(agents["id"], dead["id"])
            agents = {k: v[new] for k, v in agents.items()}

    def every(k):
        return np.concatenate([np.asarray(t[k], float) for t in (dead, agents) if t] or [np.zeros(0)])

    def total(k):
        return float(every(k).sum())

    def ratio(a, b):
        return float(a / b) if b else float("nan")

    n_dead = len(dead["id"]) if dead else 0
    ticks, owned = total("ticks"), total("flops_owned")
    out = {"lives": {"finished": n_dead, "still running": len(agents["id"]) if agents else 0}}
    if n_dead:
        out["lives"].update({"median length, ticks": float(np.median(dead["age"])),
                             "longest, ticks": int(dead["age"].max()),
                             "ended before the first decision": float(np.mean(dead["decisions"] == 0))})
    flows = {k: total(k) for k in _core.RECENT_COLUMNS}
    spent = sum(v for k, v in flows.items() if k.startswith("out_"))
    got = total("born_energy") + sum(v for k, v in flows.items() if k.startswith("in_"))
    out["learning"] = {
        "share of time spent paying for learning": ratio(total("ticks_learning"), ticks),
        "ticks spent learning, per finished life": float(np.mean(dead["ticks_learning"])) if n_dead else float("nan"),
        "finished lives with at least one update": float(np.mean(dead["updates"] > 0)) if n_dead else float("nan"),
        "updates, per finished life": float(np.mean(dead["updates"])) if n_dead else float("nan"),
        "median age at the first update": float(np.median(first)) if len(
            first := every("first_update_age")[every("first_update_age") >= 0]) else float("nan"),
        "experience batches never learned from": ratio(total("chunks_unused"), total("chunks")),
        "learning compute lost by dying first": ratio(
            float((dead["flops_learning"] - dead["flops_learned"]).sum()), float(dead["flops_learning"].sum()))
        if n_dead else float("nan"),
        "updates inherited, per birth": float(np.mean(births["inherited_updates"][births["weights_from"] > 0]))
        if births and (births["weights_from"] > 0).any() else float("nan"),
        "median weight change of one update": float(np.median(upd["weight_step"])) if upd else float("nan"),
        "median weight change of one mutation": float(np.nanmedian(births["mutation_step"][births["weights_from"] > 0]))
        if births and np.isfinite(births["mutation_step"][births["weights_from"] > 0]).any() else float("nan"),
    }
    used = {k: total(f"flops_{k}") for k in ("thinking", "learning", "fighting")}
    out["use of owned compute"] = {**{k: ratio(v, owned) for k, v in used.items()},
                                   "unused": ratio(owned - sum(used.values()), owned)}
    out["thinking"] = {"ticks per decision": ratio(ticks - total("ticks_migrating"), total("decisions")),
                       "share of time migrating": ratio(total("ticks_migrating"), ticks)}
    out["energy gained"] = {"at birth": ratio(total("born_energy"), got),
                            **{k[3:]: ratio(v, got) for k, v in flows.items() if k.startswith("in_")}}
    out["energy spent"] = {k[4:]: ratio(v, spent) for k, v in flows.items() if k.startswith("out_")}
    if n_dead:
        why, n = np.unique(last_drain(dead), return_counts=True)
        out["largest drain before death"] = {str(w): float(c / n_dead) for w, c in sorted(zip(why, n), key=lambda x: -x[1])}
        out["at death"] = {"host still held energy (over 50)": float(np.mean(dead["host_energy"] > 50)),
                           "median agents left at the host": float(np.median(dead["host_agents"]))}
    if m:
        fails = {k[11:]: float(v.sum()) for k, v in m.items() if k.startswith("birth_fail_")}
        tries = sum(fails.values()) + float(m["births"].sum())
        out["birth requests"] = {"succeeded": ratio(float(m["births"].sum()), tries),
                                 **{f"failed: {k}": ratio(v, tries) for k, v in fails.items()}}
        verbs = [k[5:] for k in m if k.startswith("verb_")]
        out["choices that failed"] = {v: ratio(float(m[f"all_failed_{v.lower()}"].sum()), float(m[f"verb_{v}"].sum()))
                                      for v in verbs if m[f"verb_{v}"].sum() > 0 and v != "Noop"}
    for h in np.unique(every("hidden")).astype(int).tolist():
        me = every("hidden") == h

        def per_1000(k):
            return ratio(1000 * every(k)[me].sum(), every("ticks")[me].sum())
        fin = dead["hidden"] == h if n_dead else np.zeros(0, bool)
        out[f"brains of size {h}"] = {
            "lives": int(me.sum()), "share of all time lived": ratio(every("ticks")[me].sum(), ticks),
            "median finished life, ticks": float(np.median(dead["age"][fin])) if fin.any() else float("nan"),
            "per 1,000 ticks: children": per_1000("children"), "per 1,000 ticks: harvested": per_1000("in_harvest"),
            "per 1,000 ticks: spent thinking": per_1000("out_thinking"), "per 1,000 ticks: updates": per_1000("updates")}
    return out


def format_summary(s: dict) -> str:
    lines = []
    for title, rows in s.items():
        lines += ["", title.capitalize()]
        for k, v in rows.items():
            if isinstance(v, float):
                v = "-" if np.isnan(v) else f"{v:,.0f}" if abs(v) >= 100 else f"{v:.3g}"
            lines.append(f"  {k:<48} {v}")
    return "\n".join(lines[1:])
