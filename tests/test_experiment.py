"""Step 11: checkpoints, logs, config, replay, plots.

The test world is small and violent on purpose: within 120 ticks it has births, deaths,
thefts, attacks and learning updates, so a resume must restore all of them.
"""

import json

import numpy as np
import pytest
import torch
import yaml

from silsoc import _core
from silsoc.config import DEFAULTS, load_config, world_params
from silsoc.experiment import Experiment
from silsoc.logging import checkpoint as ck
from silsoc.logging import read_table
from silsoc.logging.parquet_logger import TABLES
from silsoc.storage import StorageGuard, check_start

BUSY = {
    "ticks": 120, "device": "cpu",
    "sensors": {"source": "fixed"},
    "founders": {"count": 24, "brains": [[64, 0], [64, 1], [128, 0]], "share": 0.03},
    "world": {"max_agents": 64, "min_child_energy": 20, "birth_cost": 10,
              "conflict": {"enabled": True, "toughness": 1e4}, "compute": {"budget_flops": 6e7}},
    "learning": {"steps": 8, "piece": 4, "epochs": 2, "round_ticks": 4},
    # 45 is not a multiple of metrics_every: checkpoints cut metrics intervals in two
    "logging": {"metrics_every": 10, "agents_every": 30, "decisions_every": 5, "weights_every": 50, "weights_sample": 4,
                "checkpoint_every": 45, "keep_finished": True},
}


def config(**over):
    return load_config({**BUSY, **over})


def brains(pool) -> dict:
    """Every per-agent tensor of every brain, by agent slot."""
    out = {}
    for spec, b in pool.buckets.items():
        for k, t in ck._bucket_tensors(b).items():
            for r, a in enumerate(b.agents):
                out[a, spec, k] = t[r].cpu()
    return out


def assert_same_run(a: Experiment, b: Experiment) -> None:
    assert a.world.tick_count == b.world.tick_count
    assert a.world.state_hash() == b.world.state_hash()
    x, y = brains(a.pool), brains(b.pool)
    assert x.keys() == y.keys() and all(torch.equal(x[k], y[k]) for k in x)
    assert a.pool.rng.bit_generator.state == b.pool.rng.bit_generator.state
    assert a.pool.evo_rng.bit_generator.state == b.pool.evo_rng.bit_generator.state
    for name in TABLES:
        if name == "perf" or (name == "updates" and a.learner is None):
            continue
        p, q = read_table(a.dir, name).to_pydict(), read_table(b.dir, name).to_pydict()
        assert p.keys() == q.keys()
        for col in p:
            np.testing.assert_array_equal(np.array(p[col]), np.array(q[col]), err_msg=f"{name}.{col}")


@pytest.fixture(scope="module")
def full(tmp_path_factory):
    """The uninterrupted run, shared by the tests that only read it."""
    e = Experiment.create(config(), tmp_path_factory.mktemp("run") / "full")
    assert e.run() == "done"
    return e


# ---- resume -----------------------------------------------------------------------------

def test_the_test_run_exercises_everything(full):
    m = read_table(full.dir, "metrics").to_pydict()
    for k in ("births", "deaths", "takes", "attacks", "updates", "given_energy"):
        assert sum(m[k]) > 0, k


def test_resumed_run_is_bit_identical(full, tmp_path):
    a = Experiment.create(config(), tmp_path / "r")
    a.run(until=63)
    assert a.learner.budget.pending.any() or a.learner.budget.waiting.any()   # part-paid work
    assert (a.learner.rollout.ptr > 0).any()                                  # open rollouts
    b = Experiment.resume(tmp_path / "r")
    assert b.world.tick_count == 63 and b.discarded == 0 and not b.warnings
    assert b.run() == "done"
    assert_same_run(full, b)


def test_crash_after_a_checkpoint_loses_nothing(full, tmp_path):
    a = Experiment.create(config(), tmp_path / "r")
    a.run(until=100)                              # checkpoints at 45, 90, 100; weights at 50, 100
    (tmp_path / "r/checkpoints/tick-0000000100.pt").unlink()       # as if it crashed while saving
    b = Experiment.resume(tmp_path / "r")
    assert b.world.tick_count == 90
    assert b.discarded >= 4                       # part files of ticks 91..100 and the weights
    b.run()
    assert_same_run(full, b)
    ticks = read_table(b.dir, "metrics")["tick"].to_pylist()
    assert ticks == list(range(10, 121, 10))      # none missing, none twice


def test_crash_before_the_first_tick_keeps_the_founders(full, tmp_path):
    Experiment.create(config(), tmp_path / "r")
    b = Experiment.resume(tmp_path / "r")
    b.run()
    assert_same_run(full, b)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_resumed_run_is_bit_identical_on_cuda(tmp_path):
    # tiny graph allowance in one of them: evicting graphs must not change results
    a = Experiment.create(config(device="cuda", ticks=80, graph_memory_gb=0.05), tmp_path / "a")
    a.run()
    b = Experiment.create(config(device="cuda", ticks=80), tmp_path / "b")
    b.run(until=37)
    c = Experiment.resume(tmp_path / "b")
    c.run()
    assert c.learner.budget.updates > 0 and a.learner.graph_evictions > 0 == c.learner.graph_evictions
    assert_same_run(a, c)


def test_resume_without_learning(tmp_path):
    cfg = {"learning": {"enabled": False}, "ticks": 50}
    a = Experiment.create(config(**cfg), tmp_path / "a")
    a.run()
    b = Experiment.create(config(**cfg), tmp_path / "b")
    b.run(until=21)
    c = Experiment.resume(tmp_path / "b")
    c.run()
    assert_same_run(a, c)


def test_every_attribute_is_saved_or_rebuilt(full):
    """A new attribute must be sorted into SAVED or REBUILT in checkpoint.py."""
    lrn = full.learner
    for obj, saved, rebuilt in ((full.pool, ck.POOL_SAVED, ck.POOL_REBUILT),
                                (lrn, ck.LEARNER_SAVED, ck.LEARNER_REBUILT),
                                (lrn.rollout, ck.ROLLOUT_SAVED, ck.ROLLOUT_REBUILT),
                                (lrn.budget, ck.BUDGET_SAVED, set())):
        assert not saved & rebuilt
        assert set(vars(obj)) == saved | rebuilt, type(obj).__name__


# ---- world state ------------------------------------------------------------------------

def test_world_state_round_trip_keeps_views_valid(full):
    w = _core.World(world_params(full.cfg))
    energy, obs = w.agent_energy, w.obs              # views taken BEFORE loading
    w.load_state(full.world.save_state())
    assert w.state_hash() == full.world.state_hash()
    np.testing.assert_array_equal(np.asarray(energy), np.asarray(full.world.agent_energy))
    np.testing.assert_array_equal(np.asarray(obs), np.asarray(full.world.obs))
    assert w.save_state() == full.world.save_state()


def test_damaged_or_foreign_state_is_refused_unchanged(full):
    good = full.world.save_state()
    w = _core.World(world_params(full.cfg))
    before = w.state_hash()
    flipped = bytearray(good)
    flipped[len(good) // 2] ^= 1
    for bad in (bytes(flipped), good[:-9], b""):
        with pytest.raises(Exception):
            w.load_state(bad)
        assert w.state_hash() == before
    other = _core.World(world_params(config(seed=1)))       # another network
    before = other.state_hash()
    with pytest.raises(Exception):
        other.load_state(good)
    assert other.state_hash() == before


# ---- logs -------------------------------------------------------------------------------

def test_logging_does_not_change_the_run(full, tmp_path):
    quiet = {"metrics_every": 1000, "agents_every": 1000, "decisions_every": 1000, "weights_every": 0, "checkpoint_every": 1000}
    b = Experiment.create(config(logging=quiet), tmp_path / "q")
    b.run()
    assert b.world.state_hash() == full.world.state_hash()


def test_logs_add_up_to_the_ledger(full):
    m = read_table(full.dir, "metrics").to_pydict()
    total = full.world.total_ledger
    for k in ("births", "deaths", "decisions", "takes", "attacks"):
        assert sum(m[k]) == getattr(total, k), k
    assert sum(m["flops"]) == pytest.approx(total.flops)
    assert sum(sum(v) for k, v in m.items() if k.startswith("verb_")) == total.decisions
    i = read_table(full.dir, "interactions").to_pydict()
    kind, energy = np.array(i["kind"]), np.array(i["energy"])
    assert energy[kind == "give"].sum() == pytest.approx(total.given_energy)
    assert energy[kind == "take"].sum() == pytest.approx(total.taken_energy)
    assert np.array(i["damage"]).sum() == pytest.approx(total.damage)
    assert set(i["from"]) | set(i["to"]) <= set(read_table(full.dir, "births")["id"].to_pylist())


def test_lineage_tables_reconstruct_the_population(full):
    b = read_table(full.dir, "births").to_pydict()
    d = read_table(full.dir, "deaths").to_pydict()
    assert len(set(b["id"])) == len(b["id"]) == 24 + full.pool.births
    alive = set(b["id"]) - set(d["id"])
    assert alive == {g.genome_id for g in full.pool.genome_of.values()}
    line = dict(zip(b["id"], b["founder"]))
    for i, pa, pb, f in zip(b["id"], b["parent_a"], b["parent_b"], b["founder"]):
        assert f in ({line[pa], line.get(pb)} if pa else {i})
    from silsoc.analysis.plots import line_sizes
    _, sizes = line_sizes(full.dir)
    assert sum(int(s[-1]) for s in sizes.values()) == full.world.n_alive


def test_weight_snapshot_holds_real_brains(full, tmp_path):
    e = Experiment.create(config(ticks=50, logging={**BUSY["logging"]}), tmp_path / "w")
    e.run()
    snap = torch.load(tmp_path / "w/weights/tick-0000000050.pt", weights_only=True)
    assert snap["tick"] == 50 and len(snap["brains"]) == 4
    slot = {g.genome_id: a for a, g in e.pool.genome_of.items()}
    for s in snap["brains"]:
        g = ck.genome_from_dict(s["genome"])
        b = e.pool.buckets[g.spec]
        r = b.agents.index(slot[g.genome_id])
        assert all(torch.equal(s["params"][k], b.P[k][r]) for k in b.P)


# ---- replay and config ------------------------------------------------------------------

def test_replaying_the_recorded_trace_reproduces_the_run(full, tmp_path):
    cfg = config(sensors={"source": "replay", "trace": str(full.dir / "trace.parquet")})
    b = Experiment.create(cfg, tmp_path / "replay")
    b.run()
    assert_same_run(full, b)
    with pytest.raises(ValueError, match="trace has 120 ticks"):
        Experiment.create({**cfg, "ticks": 121}, tmp_path / "long")


def test_run_directory_records_what_was_run(full):
    assert load_config(full.dir / "run.yaml") == full.cfg
    meta = json.loads((full.dir / "meta.json").read_text("utf-8"))
    assert meta["device"] == "cpu" and meta["torch"] == torch.__version__
    with pytest.raises(FileExistsError):
        Experiment.create(full.cfg, full.dir)      # never overwrites a run
    assert len(list((full.dir / "checkpoints").iterdir())) == 2


@pytest.mark.parametrize("bad", [
    {"tick": 5}, {"world": {"complict": {}}}, {"world": {"conflict": {"enabeld": True}}},
    {"learning": {"stepz": 1}}, {"ticks": 1.5}, {"ticks": "many"}, {"world": {"graph": {"seed": 3}}},
    {"world": {"conflict": {"enabled": "yes"}}}, {"world": {"conflict": True}}, {"seed": None}, {"logging": 3},
])
def test_config_mistakes_are_errors(bad):
    with pytest.raises(ValueError):
        load_config(bad)


def test_config_reads_yaml_numbers_and_leaves_the_defaults_alone(tmp_path):
    before = json.dumps(DEFAULTS)
    (tmp_path / "c.yaml").write_text("seed: 7\nworld:\n  compute: {reclaim_rate: 2e-3}\n  conflict:\n"
                                     "learning: {eps: 1e-7}\n")       # YAML reads 2e-3 as text
    cfg = load_config(tmp_path / "c.yaml")
    p = world_params(cfg)
    assert p.graph.seed == 7 and p.compute.reclaim_rate == 2e-3 and cfg["learning"]["eps"] == 1e-7
    assert json.dumps(DEFAULTS) == before


def test_stage1_config_is_valid():
    from pathlib import Path
    path = Path(__file__).parents[1] / "configs/stage1.yaml"
    cfg = load_config(path)
    assert not world_params(cfg).conflict.enabled
    assert cfg["founders"]["pairing_fraction"] == 0
    assert yaml.safe_load(path.read_text("utf-8"))["sensors"]["source"] == "live"


def test_plots_are_written(full):
    pytest.importorskip("matplotlib")
    from silsoc.analysis.plots import plot_run
    for p in plot_run(full.dir):
        assert p.stat().st_size > 10_000


# ---- storage ----------------------------------------------------------------------------

def test_finished_run_deletes_its_checkpoints_but_keeps_the_final_brains(tmp_path):
    e = Experiment.create(config(ticks=20, logging={**BUSY["logging"], "keep_finished": False}), tmp_path / "r")
    e.run(until=10)
    assert list((e.dir / "checkpoints").glob("tick-*.pt"))         # stopped, not over: can be resumed
    e.run()
    assert not list((e.dir / "checkpoints").glob("tick-*.pt"))
    assert (e.dir / "weights/tick-0000000020.pt").exists() and (e.dir / "trace.parquet").exists()
    with pytest.raises(FileNotFoundError, match="over"):
        Experiment.resume(e.dir)


def limits(tmp_path, **over):
    """A settings file whose project is tmp_path/data, holding 2 MB."""
    (tmp_path / "data").mkdir(exist_ok=True)
    (tmp_path / "data/x").write_bytes(bytes(2_000_000))
    f = tmp_path / "storage.yaml"
    f.write_text(yaml.safe_dump({"limit_gb": 0.01, "folders": [str(tmp_path / "data")], "max_world_gb": 0.003,
                                 "finished_world_gb": 0.001, **over}), "utf-8")
    return f


def test_storage_limit_refuses_runs_that_could_pass_it(tmp_path, monkeypatch):
    f, out = limits(tmp_path), tmp_path / "data/out"
    check_start(out, 4, 2, settings=f)                              # 2 + 2 x 3 + 2 x 1 = 10 MB
    for worlds, at_once, keep in ((5, 2, False), (4, 3, False), (4, 2, True)):
        with pytest.raises(SystemExit, match="storage limit"):
            check_start(out, worlds, at_once, keep, settings=f)
    monkeypatch.setenv("OneDrive", str(tmp_path))
    with pytest.raises(SystemExit, match="OneDrive"):
        check_start(out, 1, 1, settings=f)


@pytest.mark.parametrize("limit", ["max_world_gb", "limit_gb"])
def test_running_world_stops_at_the_limit_and_resumes_identically(full, tmp_path, limit):
    plenty, d = {"limit_gb": 100, "max_world_gb": 100}, tmp_path / "data/r"
    a = Experiment.create(config(), d)
    f = limits(tmp_path, **plenty)
    calls = []

    def guard() -> str:
        calls.append(a.world.tick_count)
        if a.world.tick_count == 90:                                # the disk fills up while running
            limits(tmp_path, **{**plenty, limit: 0.001})
        return StorageGuard(d, f)()

    assert a.run(full=guard) == "full" and calls == [0, 45, 90]
    assert limit in a.warnings[-1] and not (d / "result.json").exists()
    assert [p.stem for p in (d / "checkpoints").glob("tick-*.pt")] == ["tick-0000000090"]   # older one dropped first
    limits(tmp_path, **plenty)
    b = Experiment.resume(d)
    assert b.run(full=StorageGuard(d, f)) == "done"
    assert_same_run(full, b)
