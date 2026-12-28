"""Run, resume, replay, plot or summarise an experiment (step 11).

    python scripts/run_experiment.py configs/stage1.yaml --out runs/stage1-s0 --seed 0
    python scripts/run_experiment.py --resume runs/stage1-s0
    python scripts/run_experiment.py --replay runs/stage1-s0 --out runs/stage1-s0-replay
    python scripts/run_experiment.py --plot runs/stage1-s0
    python scripts/run_experiment.py --stats runs/stage1-s0

Ctrl+C stops after the current tick and saves; --resume continues from there exactly.
"""

import argparse
import json
import signal
import time
from pathlib import Path

from silsoc.config import load_config


def replay_config(source: Path) -> dict:
    """The same run again, fed by its own recorded sensor trace."""
    from silsoc.sensors import TraceReplayer
    cfg = load_config(source / "run.yaml")
    trace = source / "trace.parquet"
    cfg["sensors"].update(source="replay", trace=str(trace.resolve()))
    cfg["ticks"] = len(TraceReplayer(trace))
    cfg["device"] = json.loads((source / "meta.json").read_text("utf-8"))["device"]
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="?", help="YAML file for a new run")
    ap.add_argument("--out", type=Path, help="run directory (new runs and replays)")
    ap.add_argument("--seed", type=int, help="override the config's seed")
    ap.add_argument("--ticks", type=int, help="override the config's length")
    ap.add_argument("--resume", type=Path)
    ap.add_argument("--replay", type=Path)
    ap.add_argument("--plot", type=Path)
    ap.add_argument("--stats", type=Path, help="learning, energy, deaths and births of a recorded run")
    a = ap.parse_args()
    if sum(x is not None for x in (a.config, a.resume, a.replay, a.plot, a.stats)) != 1:
        ap.error("give exactly one of: a config, --resume, --replay, --plot, --stats")
    if (a.resume or a.plot or a.stats) and any(x is not None for x in (a.out, a.seed, a.ticks)):
        ap.error("--resume, --plot and --stats take no --out, --seed or --ticks")
    if not (a.resume or a.plot or a.stats) and a.out is None:
        ap.error("--out is required")

    if a.plot:
        from silsoc.analysis.plots import plot_run
        for p in plot_run(a.plot):
            print(p)
        return

    if a.stats:
        from silsoc.analysis.lives import format_summary, summary
        print(format_summary(summary(a.stats)))
        return

    from silsoc.experiment import Experiment
    if a.resume:
        exp = Experiment.resume(a.resume)
        print(f"resumed at tick {exp.world.tick_count} ({exp.discarded} later log files set aside)")
        for w in exp.warnings:
            print("WARNING:", w)
    else:
        cfg = replay_config(a.replay) if a.replay else load_config(a.config)
        cfg.update({k: v for k, v in (("seed", a.seed), ("ticks", a.ticks)) if v is not None})
        from silsoc.storage import check_start
        check_start(a.out, 1, 1)
        exp = Experiment.create(cfg, a.out)

    from silsoc.storage import StorageGuard
    asked = []
    signal.signal(signal.SIGINT, lambda *_: asked.append(True))
    shown = {"time": time.time(), "tick": exp.world.tick_count}

    def after_tick() -> bool:
        now, tick = time.time(), exp.world.tick_count
        if now - shown["time"] >= 10:
            speed = (tick - shown["tick"]) / (now - shown["time"])
            print(f"tick {tick}/{exp.cfg['ticks']}  alive {exp.world.n_alive}  {speed:.0f} ticks/s", flush=True)
            shown.update(time=now, tick=tick)
        return bool(asked)

    try:
        why = exp.run(stop=after_tick, full=StorageGuard(exp.dir))
        print(f"{why} at tick {exp.world.tick_count}, state {exp.world.state_hash():016x}, in {exp.dir}")
        if why == "full":
            raise SystemExit(f"storage limit: {exp.warnings[-1]}. Saved: free space or change "
                             f"configs/storage.yaml, then --resume {exp.dir}")
    finally:
        exp.close()


if __name__ == "__main__":
    main()
