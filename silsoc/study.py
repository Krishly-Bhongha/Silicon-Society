"""A replicated experiment: conditions x seeds, skill assays, and a verdict by rules that were
fixed before the first run (step 12). The plan and its rules: docs/stage1_plan.md.

    python scripts/run_study.py configs/stage1_study.yaml --out C:/silsoc-runs/stage1 --jobs 4

Running the same command again continues after a stop or a crash; finished parts are kept.

The first run (first condition, first seed) follows the live laptop sensors. Every other run
gets that run's recorded trace, so all worlds see the same power history, and one more run
repeats the first exactly. All runs use a frozen copy of the code (<out>/code), so the
repository can be edited meanwhile.

The unit of evidence is a RUN: agents within one world share ancestors and are not
independent. Conditions are compared in pairs with the same seed (same network).
"""

from __future__ import annotations

import itertools
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from silsoc import _core
from silsoc.config import load_config
from silsoc.storage import SETTINGS

ALPHA = 0.05
MIN_PAIRS = 6            # fewer surviving pairs: criterion 3 is undecided
TARGET_SPEED = 50_000    # agent-steps/s, handoff section 10


# ---- plan -------------------------------------------------------------------------------

def deep_update(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = deep_update(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_study(path: str | Path) -> dict:
    """The plan, with every condition's complete config (checked) under "configs"."""
    path = Path(path)
    s = yaml.safe_load(path.read_text("utf-8"))
    keys = {"base", "seeds", "conditions", "assay"}
    if set(s) != keys or set(s["assay"]) != {"ticks", "networks"}:
        raise ValueError(f"a study needs exactly {sorted(keys)}, with assay ticks and networks")
    if len(s["conditions"]) != 2:
        raise ValueError("a study compares two conditions")
    if set(s["seeds"]) & set(s["assay"]["networks"]):
        raise ValueError("assay networks must be new to the brains: not among the run seeds")
    base = s["base"] if isinstance(s["base"], dict) else yaml.safe_load((path.parent / s["base"]).read_text("utf-8"))
    s["configs"] = {c: load_config(deep_update(base, over or {})) for c, over in s["conditions"].items()}
    return s


def run_name(condition: str, seed: int) -> str:
    return f"{condition}-s{seed}"


# ---- running ----------------------------------------------------------------------------

def freeze_code(out: Path) -> Path:
    """Copy the package, with its compiled part, to <out>/code. Kept if already there: a
    continued study must not change code halfway."""
    from silsoc.experiment import code_version
    code = out / "code"
    if not (code / "silsoc" / "_frozen.json").exists():
        src = Path(__file__).parent
        shutil.copytree(src, code / "silsoc", dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
        core = Path(_core.__file__)
        shutil.copy2(core, code / "silsoc" / core.name)
        for f in ("run_experiment.py", "run_study.py"):
            shutil.copy2(src.parent / "scripts" / f, code / f)
        version = code_version(out)
        (code / "silsoc" / "_frozen.json").write_text(json.dumps(version, indent=2), "utf-8")
    return code


def _child_env(code: Path) -> dict:
    env = {**os.environ, "PYTHONPATH": str(code), "SILSOC_STORAGE": str(SETTINGS)}
    # An editable install would redirect `import silsoc` to the repository (and rebuild it).
    parents = Path(_core.__file__).parents
    if "SKBUILD_EDITABLE_SKIP" not in env and len(parents) > 3:
        env["SKBUILD_EDITABLE_SKIP"] = str(parents[3])
    return env


class Study:
    def __init__(self, plan: str | Path, out: str | Path, jobs: int = 4) -> None:
        self.out, self.jobs = Path(out).resolve(), jobs
        self.out.mkdir(parents=True, exist_ok=True)
        kept = self.out / "study.json"
        self.s = load_study(plan)
        text = json.dumps(self.s, indent=2)
        if kept.exists() and json.loads(kept.read_text("utf-8")) != json.loads(text):
            raise ValueError(f"{self.out} holds a study with another plan: choose another directory")
        kept.write_text(text, "utf-8")
        self.code = freeze_code(self.out)
        self.runs = [(c, seed) for seed in self.s["seeds"] for c in self.s["configs"]]
        self.first = run_name(*self.runs[0])
        self.repeat = self.first + "-repeat"

    def dir(self, name: str) -> Path:
        return self.out / "runs" / name

    def _call(self, name: str, *args: str) -> None:
        """One child process on the frozen code; its output goes to <out>/output/<name>.txt."""
        log = self.out / "output" / f"{name}.txt"
        log.parent.mkdir(exist_ok=True)
        with open(log, "a", encoding="utf-8") as f:
            r = subprocess.run([sys.executable, "-P", *args], stdout=f, stderr=subprocess.STDOUT,
                               cwd=self.code, env=_child_env(self.code))
        if r.returncode:
            raise RuntimeError(f"{name} failed, see {log}")
        print(f"  {name} finished", flush=True)

    def _run(self, name: str, condition: str, seed: int) -> None:
        d = self.dir(name)
        if (d / "result.json").exists():
            return
        if any((d / "checkpoints").glob("tick-*.pt")):
            self._call(name, "run_experiment.py", "--resume", str(d))
        else:
            if d.exists():       # stopped before its first checkpoint: nothing worth keeping
                shutil.rmtree(d)
            cfg = deep_update(self.s["configs"][condition], {"seed": seed})
            if name != self.first:
                cfg = deep_update(cfg, {"sensors": {"source": "replay",
                                                    "trace": str(self.dir(self.first) / "trace.parquet")}})
            path = self.out / "configs" / f"{name}.yaml"
            path.parent.mkdir(exist_ok=True)
            path.write_text(yaml.safe_dump(cfg, sort_keys=False), "utf-8")
            self._call(name, "run_experiment.py", str(path), "--out", str(d))
        if not (d / "result.json").exists():
            raise KeyboardInterrupt       # stopped by Ctrl+C, saved

    def _parallel(self, tasks: list) -> None:
        with ThreadPoolExecutor(self.jobs) as ex:
            futures = [ex.submit(*t) for t in tasks]
            try:
                for f in futures:
                    f.result()
            except BaseException:
                ex.shutdown(wait=True, cancel_futures=True)     # running children finish or save
                raise

    def run(self) -> dict:
        print(f"1/3 first run, on live sensors: {self.first}", flush=True)
        self._run(self.first, *self.runs[0])
        ticks = json.loads((self.dir(self.first) / "result.json").read_text("utf-8"))["tick"]
        if ticks < self.s["configs"][self.runs[0][0]]["ticks"]:
            raise RuntimeError(f"the first run died out at tick {ticks}: its trace is too short for the others")
        print(f"2/3 {len(self.runs)} more runs on its sensor trace, {self.jobs} at a time", flush=True)
        self._parallel([(self._run, self.repeat, *self.runs[0])]
                       + [(self._run, run_name(c, s), c, s) for c, s in self.runs[1:]])
        print("3/3 skill assays", flush=True)
        plan = str(self.out / "study.json")
        self._parallel([(self._call, f"assay-{run_name(c, s)}", "run_study.py", "--assay", plan, run_name(c, s))
                        for c, s in self.runs if not (self.out / "assay" / f"{run_name(c, s)}.json").exists()])
        return write_report(self.out)


def assay_run(study_json: Path, name: str) -> None:
    """Every weight snapshot of one run, its founders' drift and the null models."""
    from silsoc.analysis.assay import drift, lifetimes, load_brains, weight_growth
    out, s = study_json.parent, json.loads(study_json.read_text("utf-8"))
    cfg = s["configs"][name.rsplit("-s", 1)[0]]
    seed = int(name.rsplit("-s", 1)[1])
    snaps = {int(p.stem.split("-")[1]): load_brains(p)
             for p in sorted((out / "runs" / name / "weights").glob("tick-*.pt"))}
    founders, last = snaps[0], snaps[max(snaps)]
    tests = {f"tick {t}": (b, None) for t, b in snaps.items()}
    tests["drift"] = (drift(founders, [g.generation for g, _ in last], cfg, seed), None)
    tests["random"], tests["forager"] = (last, "random"), (last, "forager")
    each = {k: [lifetimes(cfg, b, net, s["assay"]["ticks"], pol) for net in s["assay"]["networks"]]
            for k, (b, pol) in tests.items()}
    res = {"lifetimes": {k: [float(x.mean()) for x in v] for k, v in each.items()},
           # skill of every single brain, to compare with its size, ancestry and learning
           "brains": [{"tick": t, "id": g.genome_id, "hidden": g.spec.hidden, "depth": g.spec.depth,
                       "generation": g.generation, "lifetimes": [float(x[i]) for x in each[f"tick {t}"]]}
                      for t, b in snaps.items() for i, (g, _) in enumerate(b)], "last_tick": max(snaps), "weight_growth": weight_growth(last, founders),
           "generation": float(np.mean([g.generation for g, _ in last]))}
    path = out / "assay" / f"{name}.json"
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=2), "utf-8")
    os.replace(tmp, path)


# ---- verdict ----------------------------------------------------------------------------

def sign_flip_p(d) -> float:
    """Exact one-sided paired test. If there were no effect, each difference would be as
    likely to have the opposite sign: the share of all 2^n sign choices whose mean is at
    least the observed one."""
    d = np.asarray(d, float)
    if len(d) == 0:
        return 1.0
    signs = np.array(list(itertools.product((1, -1), repeat=len(d))))
    return float(np.mean(signs @ d >= d.sum() - 1e-9 * max(1.0, np.abs(d).sum())))


def _run_summary(out: Path, name: str, jobs_ticks: int) -> dict:
    from silsoc.logging import read_table
    d = out / "runs" / name
    m = {k: np.asarray(v, float) for k, v in read_table(d, "metrics").to_pydict().items()}
    p = {k: np.asarray(v, float) for k, v in read_table(d, "perf").to_pydict().items()}
    a = json.loads((out / "assay" / f"{name}.json").read_text("utf-8"))
    res = json.loads((d / "result.json").read_text("utf-8"))
    late = m["tick"] > jobs_ticks * 2 / 3
    extinct = res["why"] == "extinct"
    life = {k: float(np.mean(v)) for k, v in a["lifetimes"].items()}
    life["founders"] = life["tick 0"]
    # A run that died out has shown no improvement: its evolved brains count as founders.
    life["evolved"] = life["founders"] if extinct else life[f"tick {a['last_tick']}"]
    steps = float(np.sum(m["alive"] * np.diff(m["tick"], prepend=0)))
    dt = np.diff(p["tick"])
    seconds = float(np.sum(dt[dt > 0] / p["ticks_per_s"][1:][dt > 0]))
    return {"extinct": extinct, "end_tick": res["tick"], "hash": res["hash"], "lifetimes": life,
            "hidden": None if extinct else float(m["hidden_mean"][late].mean()),
            "depth": None if extinct else float(m["depth_mean"][late].mean()),
            "alive": float(m["alive"][late].mean()) if late.any() else 0.0,
            "updates": int(m.get("updates", np.zeros(1)).sum()), "generation": a["generation"],
            "weight_growth": a["weight_growth"], "speed": steps / max(seconds, 1e-9)}


def evaluate(out: Path) -> dict:
    s = json.loads((out / "study.json").read_text("utf-8"))
    conds, seeds = list(s["configs"]), s["seeds"]
    cheap, dear = conds
    runs = {c: [_run_summary(out, run_name(c, k), s["configs"][c]["ticks"]) for k in seeds] for c in conds}
    first = runs[cheap][0]
    repeat = json.loads((out / "runs" / f"{run_name(cheap, seeds[0])}-repeat" / "result.json").read_text("utf-8"))
    c2 = {}
    for c in conds:
        for other in ("founders", "random", "drift", "forager"):
            d = [r["lifetimes"]["evolved"] - r["lifetimes"][other] for r in runs[c]]
            c2[f"{c}: evolved - {other}"] = {"mean": float(np.mean(d)), "p": sign_flip_p(d), "runs": d}
    pairs = [(a, b) for a, b in zip(runs[cheap], runs[dear]) if not (a["extinct"] or b["extinct"])]
    c3 = {}
    for trait in ("hidden", "depth"):
        d = [a[trait] - b[trait] for a, b in pairs]
        c3[f"{trait}: {cheap} - {dear}"] = {"mean": float(np.mean(d)) if d else 0.0, "p": sign_flip_p(d), "runs": d}
    needed = [v for k, v in c2.items() if not k.endswith("forager")]
    return {
        "plan": {k: s[k] for k in ("seeds", "conditions", "assay")}, "runs": runs,
        "1 speed": {"agent_steps_per_s_per_world": float(np.mean([r["speed"] for c in conds for r in runs[c]])),
                    "target_total": TARGET_SPEED},
        "2 survival improves": {"pass": all(v["p"] < ALPHA for v in needed), "tests": c2},
        "3 brains follow the price": {
            "pass": None if len(pairs) < MIN_PAIRS else all(v["p"] < ALPHA for v in c3.values()),
            "pairs": len(pairs), "tests": c3},
        "4 replay reproduces the run": {"pass": first["hash"] == repeat["hash"] and first["end_tick"] == repeat["tick"],
                                        "hashes": [first["hash"], repeat["hash"]]},
    }


def write_report(out: Path) -> dict:
    out = Path(out)
    r = evaluate(out)
    (out / "report.json").write_text(json.dumps(r, indent=2), "utf-8")
    word = {True: "PASS", False: "FAIL", None: "UNDECIDED"}
    lines = ["# Study report", "", "Rules fixed in advance: docs/stage1_plan.md. p: exact one-sided paired test over runs.", "",
             "| Criterion | Verdict |", "| --- | --- |",
             f"| 1. {TARGET_SPEED:,} agent-steps/s in total | {r['1 speed']['agent_steps_per_s_per_world']:,.0f} per world, "
             "times the number of worlds running at once |"]
    lines += [f"| {k[0]}. {k[2:]} | {word[r[k]['pass']]} |" for k in r if isinstance(r[k], dict) and "pass" in r[k]]
    lines += ["", "| Test | Mean difference | p |", "| --- | --- | --- |"]
    for k in ("2 survival improves", "3 brains follow the price"):
        lines += [f"| {name} | {t['mean']:.2f} | {t['p']:.4f} |" for name, t in r[k]["tests"].items()]
    lines += ["", "Evolved - forager is reported, not required.", "",
              "| Run | end tick | alive | generation | hidden | depth | PPO updates | weights x | founders | drift "
              "| evolved | random | forager |", "|" + " --- |" * 13]
    for c, rs in r["runs"].items():
        for seed, x in zip(r["plan"]["seeds"], rs):
            lf = x["lifetimes"]
            h, d = (("-", "-") if x["extinct"] else (f"{x['hidden']:.0f}", f"{x['depth']:.2f}"))
            lines.append(f"| {run_name(c, seed)}{' (extinct)' if x['extinct'] else ''} | {x['end_tick']} | {x['alive']:.0f} "
                         f"| {x['generation']:.0f} | {h} | {d} | {x['updates']} | {x['weight_growth']:.1f} | "
                         + " | ".join(f"{lf[k]:.0f}" for k in ("founders", "drift", "evolved", "random", "forager")) + " |")
    (out / "report.md").write_text("\n".join(lines) + "\n", "utf-8")
    return r
