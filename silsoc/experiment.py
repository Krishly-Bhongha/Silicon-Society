"""One recorded, resumable run: config + seed + sensor trace -> logs and checkpoints (step 11).

    exp = Experiment.create(load_config("configs/stage1.yaml"), "runs/stage1-s0")
    exp.run()
    exp = Experiment.resume("runs/stage1-s0")     # after a stop or a crash
    exp.run()

Run directory:
  run.yaml          the full config, every default written out
  meta.json         git commit, library versions, device, and every resume; code-*.patch
                    holds uncommitted changes to tracked files, if there were any
  trace.parquet     the raw sensor readings of every tick (replay source)
  metrics/ births/ deaths/ interactions/ agents/ updates/ decisions/ hosts/ perf/   see silsoc.logging.parquet_logger
  weights/          brains of a sample of living agents, with their genomes
  checkpoints/      the latest `keep_checkpoints` full states; deleted once the run is over,
                    unless logging.keep_finished
  result.json       written when the run is over: why (done | extinct), tick, world hash
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from pathlib import Path

import numpy as np
import torch
import yaml

from silsoc.brains import BrainPool, configure_torch
from silsoc.brains.flops import BrainSpec
from silsoc.config import load_config, world_params
from silsoc.env import SiliconEnv
from silsoc.genome import Genome
from silsoc.learning import Learner, PPOConfig
from silsoc.logging.checkpoint import genome_to_dict, load_checkpoint, replace_file, save_checkpoint
from silsoc.logging.parquet_logger import ParquetLogger, discard_after
from silsoc.sensors import EnvironmentFeed, InflowMapping, SensorReading, TraceRecorder, TraceReplayer


# ---- provenance -------------------------------------------------------------------------

def _git(*args: str) -> str:
    try:
        r = subprocess.run(["git", *args], cwd=Path(__file__).parent, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=30)
        return r.stdout if r.returncode == 0 else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""


FROZEN = Path(__file__).with_name("_frozen.json")   # written into frozen copies of the code


def code_version(out_dir: Path) -> dict:
    """Which code this is. Uncommitted changes are kept as a patch file in out_dir."""
    if FROZEN.exists():
        return json.loads(FROZEN.read_text("utf-8"))
    diff, patch = _git("diff", "HEAD"), None
    if diff.strip():
        patch = f"code-{hashlib.sha256(diff.encode()).hexdigest()[:12]}.patch"
        (out_dir / patch).write_text(diff, "utf-8", newline="\n")
    new = _git("ls-files", "--others", "--exclude-standard", ":/silsoc", ":/sim", ":/scripts", ":/configs")
    return {"git_commit": _git("rev-parse", "HEAD").strip() or "unknown", "uncommitted_patch": patch,
            "untracked_code": new.split("\n")[:-1]}     # not in the patch: commit before real runs


def _provenance(run_dir: Path, device: str) -> dict:
    return {
        **code_version(run_dir),
        "device": device, "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
    }


# ---- the run ----------------------------------------------------------------------------

class Experiment:
    """Use create() or resume()."""

    def __init__(self, cfg: dict, run_dir: Path, recorder: TraceRecorder | None = None) -> None:
        self.cfg, self.dir = cfg, Path(run_dir)
        self.device = cfg["device"]
        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        configure_torch()
        self.discarded = 0        # log files set aside by resume()
        self.warnings: list[str] = []
        self._sensors = None
        self.env = SiliconEnv(world_params(cfg), self._feed(recorder))
        self.world = self.env.world
        self.pool = BrainPool(self.world, device=self.device, seed=cfg["seed"], **cfg["evolution"])
        self.pool.events = []

    def _feed(self, recorder: TraceRecorder | None) -> EnvironmentFeed:
        s = self.cfg["sensors"]
        trace = TraceReplayer(s["trace"]) if s["source"] == "replay" else None
        if trace is not None and len(trace) < self.cfg["ticks"]:
            raise ValueError(f"the trace has {len(trace)} ticks, the run needs {self.cfg['ticks']}")
        self.recorder = recorder or TraceRecorder(trace.mapping if trace else InflowMapping(),
                                                  {"seed": self.cfg["seed"]})
        mapping = self.recorder.mapping
        if trace is not None:
            return EnvironmentFeed.replay(trace, recorder=self.recorder)
        if s["source"] == "fixed":
            reading = SensorReading(**s["reading"])
            return EnvironmentFeed.scripted(lambda _t: reading, mapping, self.recorder)
        if s["source"] == "live":
            from silsoc.sensors.live import LiveSensors
            self._sensors = LiveSensors()
            return EnvironmentFeed.live(self._sensors, mapping, self.recorder)
        raise ValueError(f"sensors.source must be live, fixed or replay, got {s['source']!r}")

    def _attach(self) -> None:
        """Learner and logger."""
        d, g = dict(self.cfg["learning"]), self.cfg["logging"]
        self.learner = Learner(self.env, self.pool, PPOConfig(**d)) if d.pop("enabled") else None
        if self.learner is not None:
            self.learner.graph_memory_budget = int(self.cfg["graph_memory_gb"] * 1e9)
        self.log = ParquetLogger(self.dir, self.world, self.pool, self.learner,
                                 g["metrics_every"], g["agents_every"], g["decisions_every"])

    @classmethod
    def create(cls, cfg: dict, run_dir: str | Path) -> "Experiment":
        run_dir = Path(run_dir)
        if run_dir.exists() and any(run_dir.iterdir()):
            raise FileExistsError(f"{run_dir} is not empty: resume it, or choose another directory")
        self = cls(cfg, run_dir)
        f, w = cfg["founders"], self.world
        power = np.flatnonzero(np.asarray(w.is_power))
        n, n_pair = f["count"], round(f["pairing_fraction"] * f["count"])
        # Shuffled, or each brain type would always start on the same power hosts.
        kind = np.random.default_rng([cfg["seed"], 12]).permutation(n) % len(f["brains"])
        for i in range(n):
            a = w.spawn_agent(int(power[i % len(power)]), f["energy"], f["share"])
            if a < 0:
                raise ValueError("more founders than world.max_agents")
            mode = int((i + 1) * n_pair // n > i * n_pair // n)     # pairing founders evenly spread
            self.pool.add_agent(a, Genome(spec=BrainSpec(*f["brains"][kind[i]]), repro_mode=mode,
                                          learning_rate=f["learning_rate"], mutation_scale=f["mutation_scale"]))
        self._attach()
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "run.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), "utf-8")
        meta = {**_provenance(run_dir, self.device), "resumes": []}
        (run_dir / "meta.json").write_text(json.dumps(meta, indent=2), "utf-8")
        if cfg["logging"]["weights_every"]:
            self._save_weights()  # the founders, to compare later brains with
        self.checkpoint()         # tick 0: even an early crash can be resumed
        return self

    @classmethod
    def resume(cls, run_dir: str | Path) -> "Experiment":
        run_dir = Path(run_dir)
        found = sorted((run_dir / "checkpoints").glob("tick-*.pt"))
        if not found:
            over = " (the run is over and its checkpoints were deleted)" if (run_dir / "result.json").exists() else ""
            raise FileNotFoundError(f"no checkpoint in {run_dir}{over}")
        tick = int(found[-1].stem.split("-")[1])
        self = cls(load_config(run_dir / "run.yaml"), run_dir,
                   TraceRecorder.resume(run_dir / "trace.parquet", tick))
        meta = json.loads((run_dir / "meta.json").read_text("utf-8"))
        if meta["device"] != self.device:
            raise RuntimeError(f"the run was made on {meta['device']}, this is {self.device}: "
                               "results would not continue identically")
        self._attach()
        extra = load_checkpoint(found[-1], self.world, self.pool, self.learner)
        self.log.load_state(extra["log"])
        self.discarded = discard_after(run_dir, tick)
        now = _provenance(run_dir, self.device)
        before = (meta["resumes"] or [meta])[-1]
        self.warnings = [f"{k} changed since the last session: {before[k]} -> {now[k]}"
                         for k in now if before[k] != now[k]]
        meta["resumes"].append({"tick": tick, **now})
        tmp = run_dir / "meta.tmp"
        tmp.write_text(json.dumps(meta, indent=2), "utf-8")
        replace_file(tmp, run_dir / "meta.json")
        return self

    # ---- running ----
    def step(self) -> None:
        if self.learner is not None:
            self.learner.step()
        else:
            self.env.step(self.pool)
        self.log.after_tick(*self.recorder.last_scales())
        t, g = self.world.tick_count, self.cfg["logging"]
        if g["weights_every"] and t % g["weights_every"] == 0:
            self._save_weights()
        if t % g["checkpoint_every"] == 0:
            self.checkpoint()

    def run(self, until: int | None = None, stop=lambda: False, full=lambda: "") -> str:
        """Run to `until` ticks (default: the config's). stop() is asked after every tick.
        full() is asked at the start and after every regular checkpoint: a reason to stop, or
        "" (silsoc.storage.StorageGuard). Ends with a checkpoint. Returns "done", "stopped",
        "extinct" or "full" (the reason is then in self.warnings)."""
        until = self.cfg["ticks"] if until is None else until
        why, every, first = "done", self.cfg["logging"]["checkpoint_every"], True
        while self.world.tick_count < until:
            if self.world.n_alive == 0:
                why = "extinct"
                break
            if first or self.world.tick_count % every == 0:
                first, reason = False, full()
                if reason:
                    why = "full"
                    self.warnings.append(reason)
                    break
            self.step()
            if stop():
                why = "stopped"
                break
        self.checkpoint()
        if why == "extinct" or (why == "done" and self.world.tick_count >= self.cfg["ticks"]):
            result = {"why": why, "tick": int(self.world.tick_count), "hash": f"{self.world.state_hash():016x}"}
            (self.dir / "result.json").write_text(json.dumps(result), "utf-8")
            if not self.cfg["logging"]["keep_finished"]:
                self._delete_checkpoints()
        return why

    def _delete_checkpoints(self) -> None:
        """The run is over: its logs, trace and weight samples stay, its full states go."""
        g, t = self.cfg["logging"], int(self.world.tick_count)
        if g["weights_every"] and not (self.dir / "weights" / f"tick-{t:010d}.pt").exists():
            self._save_weights()      # or the final brains would be lost
        for p in (self.dir / "checkpoints").glob("tick-*.pt"):
            p.unlink()

    def checkpoint(self) -> None:
        """Logs, then the trace, then the state: whatever a crash interrupts, the newest
        complete checkpoint always has the logs and trace leading up to it."""
        path = self.dir / "checkpoints" / f"tick-{int(self.world.tick_count):010d}.pt"
        if path.exists():
            return
        self.log.flush()
        tmp = self.dir / "trace.tmp"
        self.recorder.save(tmp)
        replace_file(tmp, self.dir / "trace.parquet")
        save_checkpoint(path, self.world, self.pool, self.learner, {"log": self.log.state()})
        for old in sorted(path.parent.glob("tick-*.pt"))[:-max(1, self.cfg["logging"]["keep_checkpoints"])]:
            old.unlink()

    def _save_weights(self) -> None:
        """Brains of a random sample of living agents. The sample has its own random
        generator: taking it must not change the run."""
        t, k = int(self.world.tick_count), self.cfg["logging"]["weights_sample"]
        agents = np.array(sorted(self.pool.genome_of))
        if len(agents) == 0:
            return
        if len(agents) > k:
            agents = np.sort(np.random.default_rng([self.cfg["seed"], t]).choice(agents, k, replace=False))
        out = []
        for a in agents.tolist():
            b = self.pool.buckets[self.pool.spec_of[a]]
            out.append({"genome": genome_to_dict(self.pool.genome_of[a]),
                        "params": {n: x.cpu() for n, x in b.agent_params(b.agents.index(a)).items()}})
        path = self.dir / "weights" / f"tick-{t:010d}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"tick": t, "brains": out}, path)

    def close(self) -> None:
        if self._sensors is not None:
            self._sensors.close()
            self._sensors = None
