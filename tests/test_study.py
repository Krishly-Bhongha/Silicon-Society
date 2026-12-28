"""Step 12: skill assay, study runner, and the statistics behind the verdict."""

import json

import numpy as np
import pytest
import torch
import yaml

from silsoc.analysis.assay import drift, lifetimes, weight_growth
from silsoc.brains.batched import init_params
from silsoc.brains.flops import BrainSpec
from silsoc.config import load_config
from silsoc.evolution.inherit import child_genome
from silsoc.genome import GEN0_MUTATION_SCALE, Genome
from silsoc.study import Study, evaluate, load_study, sign_flip_p, write_report

CFG = load_config({"sensors": {"source": "fixed"}, "evolution": {"mode_mutation": 0.0}})
SPECS = [BrainSpec(64, 0), BrainSpec(64, 1)]


def founders(n=12, seed=0):
    return [(Genome(spec=SPECS[i % 2]), init_params(SPECS[i % 2], seed + i)) for i in range(n)]


# ---- assay ------------------------------------------------------------------------------

def test_assay_ranks_the_forager_above_random_and_is_deterministic():
    b = founders()
    fo, ra = (lifetimes(CFG, b, 1000, 4000, p).mean() for p in ("forager", "random"))
    assert fo > 1.5 * ra
    x, y = lifetimes(CFG, b[:4], 1000, 300), lifetimes(CFG, b[:4], 1000, 300)
    np.testing.assert_array_equal(x, y)


def test_assay_charges_the_brains_price():
    """The same bodies live shorter when compute costs more: assays compare at equal price."""
    dear = load_config({"sensors": {"source": "fixed"}, "world": {"compute": {"energy_per_flop": 2e-5}}})
    b = founders()
    assert lifetimes(dear, b, 1000, 1500, "random").mean() < 0.7 * lifetimes(CFG, b, 1000, 1500, "random").mean()


def test_drift_mutates_once_per_generation_without_touching_the_founders():
    b = founders(4)
    before = [{k: v.clone() for k, v in p.items()} for _, p in b]
    out = drift(b, [0, 1, 30], CFG, seed=3)
    assert all(torch.equal(p[k], q[k]) for (_, p), q in zip(b, before) for k in q)
    assert any(all(torch.equal(out[0][1][k], p[k]) for k in p) for _, p in b if out[0][1]["head_w"].shape == p["head_w"].shape)
    assert out[2][0].mutation_scale != GEN0_MUTATION_SCALE and out[2][0].repro_mode == 0
    assert weight_growth(out[2:], b) > weight_growth(out[1:2], b) * 1.2      # relative noise adds up


def test_budding_only_setting():
    rng = np.random.default_rng(0)
    assert not any(child_genome([Genome()], rng, 0.0).repro_mode for _ in range(2000))
    a, b = np.random.default_rng(1), np.random.default_rng(1)
    child_genome([Genome()], a, 0.0), child_genome([Genome()], b, 0.01)
    assert a.random() == b.random()                    # same random stream either way


# ---- statistics -------------------------------------------------------------------------

def test_sign_flip_test_is_exact():
    assert sign_flip_p([1, 2, 3]) == 1 / 8             # only the observed signs reach the sum
    assert sign_flip_p([-1, -2, -3]) == 1.0
    assert sign_flip_p([3, -1]) == 0.5                 # 3-1 and 3+1 of the four
    assert sign_flip_p([0, 0, 0]) == 1.0 and sign_flip_p([]) == 1.0
    rng = np.random.default_rng(0)
    false_alarms = np.mean([sign_flip_p(rng.normal(size=8)) < 0.05 for _ in range(2000)])
    assert 0.03 < false_alarms < 0.07


def test_study_plan_mistakes_are_errors(tmp_path):
    good = {"base": {}, "seeds": [0], "conditions": {"a": {}, "b": {}}, "assay": {"ticks": 10, "networks": [9]}}
    for change in ({"seeds": [0, 9]}, {"conditions": {"a": {}}}, {"extra": 1}, {"conditions": {"a": {"tick": 1}, "b": {}}}):
        (tmp_path / "s.yaml").write_text(yaml.safe_dump({**good, **change}))
        with pytest.raises(ValueError):
            load_study(tmp_path / "s.yaml")


def test_stage1_study_plan_is_valid():
    from pathlib import Path
    s = load_study(Path(__file__).parents[1] / "configs/stage1_study.yaml")
    from silsoc.config import world_params
    a, b = (world_params(s["configs"][c]).compute for c in ("efficient", "normal"))
    assert a.budget_flops == 8 * b.budget_flops
    assert a.budget_flops * a.energy_per_flop == pytest.approx(b.budget_flops * b.energy_per_flop)   # same power bill
    for c in s["configs"].values():
        assert c["evolution"]["mode_mutation"] == 0 == c["founders"]["pairing_fraction"]


# ---- the whole pipeline -----------------------------------------------------------------

@pytest.fixture(scope="module")
def study(tmp_path_factory):
    d = tmp_path_factory.mktemp("study")
    plan = {
        "base": {"ticks": 40, "device": "cpu", "sensors": {"source": "fixed"}, "founders": {"count": 8},
                 "world": {"max_agents": 32}, "logging": {"weights_every": 20, "weights_sample": 6}},
        "seeds": [0, 1], "assay": {"ticks": 30, "networks": [1000]},
        "conditions": {"cheap": {"world": {"compute": {"energy_per_flop": "1e-7"}}}, "dear": {}},
    }
    (d / "plan.yaml").write_text(yaml.safe_dump(plan))
    st = Study(d / "plan.yaml", d / "out", jobs=4)
    st.run()
    return st


def test_study_runs_everything_on_one_trace(study):
    names = {p.name for p in (study.out / "runs").iterdir()}
    assert names == {"cheap-s0", "cheap-s0-repeat", "cheap-s1", "dear-s0", "dear-s1"}
    for n in names:
        cfg = load_config(study.dir(n) / "run.yaml")
        assert cfg["world"].get("compute", {}).get("energy_per_flop") == ("1e-7" if n[0] == "c" else None)
        assert cfg["sensors"]["source"] == ("fixed" if n == "cheap-s0" else "replay")
        meta = json.loads((study.dir(n) / "meta.json").read_text("utf-8"))
        frozen = json.loads((study.code / "silsoc/_frozen.json").read_text("utf-8"))
        assert meta["git_commit"] == frozen["git_commit"]
    r = json.loads((study.out / "report.json").read_text("utf-8"))
    assert r["4 replay reproduces the run"]["pass"]
    assert r["3 brains follow the price"]["pass"] is None       # two pairs are too few to decide
    assert "| 2. survival improves |" in (study.out / "report.md").read_text("utf-8")


def test_study_plots(study):
    pytest.importorskip("matplotlib")
    from silsoc.analysis.plots import plot_study
    assert all(p.stat().st_size > 10_000 for p in plot_study(study.out))


def test_study_continues_and_refuses_another_plan(study, tmp_path):
    before = {p: p.stat().st_mtime_ns for p in study.out.glob("runs/*/result.json")}
    (study.out / "assay/dear-s1.json").unlink()                 # as if stopped before it
    again = Study(study.out.parent / "plan.yaml", study.out, jobs=2)
    again.run()
    assert (study.out / "assay/dear-s1.json").exists()
    assert before == {p: p.stat().st_mtime_ns for p in study.out.glob("runs/*/result.json")}
    plan = yaml.safe_load((study.out.parent / "plan.yaml").read_text())
    (tmp_path / "other.yaml").write_text(yaml.safe_dump({**plan, "seeds": [0, 2]}))
    with pytest.raises(ValueError, match="another plan"):
        Study(tmp_path / "other.yaml", study.out)


def test_extinct_runs_cannot_count_as_success(study, tmp_path):
    import shutil
    out = tmp_path / "copy"
    shutil.copytree(study.out, out, ignore=shutil.ignore_patterns("code", "checkpoints"))
    for p in out.glob("assay/*.json"):                          # brilliant brains ...
        a = json.loads(p.read_text("utf-8"))
        a["lifetimes"][f"tick {a['last_tick']}"] = [1e6]
        p.write_text(json.dumps(a), "utf-8")
    p = out / "runs/dear-s1/result.json"                        # ... in a world that died out
    p.write_text(json.dumps({**json.loads(p.read_text("utf-8")), "why": "extinct"}), "utf-8")
    r = evaluate(out)
    assert r["2 survival improves"]["tests"]["cheap: evolved - founders"]["mean"] > 1e5
    assert r["2 survival improves"]["tests"]["dear: evolved - founders"]["runs"][1] == 0.0
    assert r["3 brains follow the price"]["pairs"] == 1
    write_report(out)
    assert "dear-s1 (extinct)" in (out / "report.md").read_text("utf-8")
