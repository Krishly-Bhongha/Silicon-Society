"""Step 13: life records. They must be complete books, must not influence the run, and must
survive a checkpoint."""

import numpy as np
import pytest
from test_experiment import BUSY, config

from silsoc import _core
from silsoc.analysis.lives import DRAINS, format_summary, last_drain, summary
from silsoc.brains.pool import relative_step
from silsoc.experiment import Experiment
from silsoc.logging import read_table

LIFE = list(_core.LIFE_COLUMNS)


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    e = Experiment.create(config(), tmp_path_factory.mktemp("lives") / "r")
    assert e.run() == "done"
    return e


def tab(e, name):
    return {k: np.array(v) for k, v in read_table(e.dir, name).to_pydict().items()}


def balance(t):
    gain = t["born_energy"] + sum(t[k] for k in LIFE if k.startswith("in_"))
    return gain - sum(t[k] for k in LIFE if k.startswith("out_"))


def share_balance(t):
    return (t["born_share"] + t["share_reclaimed"] + t["share_received"] - t["share_gave"]
            - t["share_to_children"] - t["share_worn"])


def test_every_life_is_a_balanced_book(run):
    """What an agent got minus what it spent is what it holds: nothing is missed or counted twice."""
    d, a = tab(run, "deaths"), tab(run, "agents")
    assert len(d["id"]) > 20
    np.testing.assert_allclose(balance(d), 0, atol=1e-6)               # death: an empty store
    np.testing.assert_allclose(balance(a), a["energy"], atol=1e-6)
    np.testing.assert_allclose(share_balance(d), d["share_at_death"], atol=1e-12)
    np.testing.assert_allclose(share_balance(a), a["share"], atol=1e-12)
    # age counts from the end of the tick of birth, in which a child already lives and pays
    np.testing.assert_array_equal(d["ticks"], d["age"] + (d["id"] != d["founder"]))
    for flow in ("in_gifts", "in_theft", "out_robbed", "out_fighting", "out_learning", "out_repair",
                 "out_reclaiming", "out_birth_cost", "out_wear"):
        assert d[flow].sum() > 0, flow                                 # the test run exercises it


def test_lives_add_up_to_the_ledger(run):
    d, w = tab(run, "deaths"), run.world
    alive = np.asarray(w.agent_alive).astype(bool)
    total, led = dict(zip(LIFE, np.asarray(w.life_total))), w.total_ledger

    def both(k):
        return d[k].sum() + np.asarray(w.life)[alive, LIFE.index(k)].sum()
    for k in LIFE:
        assert both(k) == pytest.approx(total[k], rel=1e-9, abs=1e-9), k
    for k, x in {"in_harvest": led.harvested, "in_theft": led.taken_energy, "out_robbed": led.taken_energy,
                 "in_gifts": led.given_energy, "out_repair": led.maintain_energy, "out_birth_cost": led.birth_cost,
                 "out_to_children": led.born_energy, "born_energy": led.born_energy + led.endowed,
                 "share_reclaimed": led.share_reclaimed, "decisions": led.decisions, "damage_taken": led.damage,
                 "children": led.births, "flops_fighting": led.conflict_flops}.items():
        if k == "children":              # a pair's child counts for both parents
            assert total[k] >= x
        else:
            assert total[k] == pytest.approx(x), k
    assert total["flops_learning"] == pytest.approx(run.learner.budget.total_paid)
    assert total["flops_thinking"] + total["flops_learning"] + total["flops_fighting"] == pytest.approx(led.flops)
    drained = sum(total[f"out_{k}"] for k in ("body", "wear", "leak", "thinking", "learning", "fighting", "repair",
                                              "reclaiming", "birth_cost"))
    assert drained == pytest.approx(led.drained)
    assert sum(total[k] for k in LIFE if k.startswith("did_")) == led.decisions
    assert sum(total[k] for k in LIFE if k.startswith("failed_") and k != "failed_births") == led.invalid_actions
    assert int(np.sum(w.birth_fails)) == led.failed_births > 0


def test_learning_records(run):
    u, b, d = tab(run, "updates"), tab(run, "births"), tab(run, "deaths")
    assert len(u["id"]) == run.learner.budget.updates > 0
    assert (u["weight_step"] > 0).all() and np.isfinite(u["weight_step"]).all()
    learned = {i: r for i, r in zip(d["id"], d["updates"])} | {i: r["updates"] for i, r in run.log.learned.items()}
    ids, n = np.unique(u["id"], return_counts=True)
    assert {i: k for i, k in learned.items() if k} == dict(zip(ids, n))
    assert set(run.log.learned) == {g.genome_id for g in run.pool.genome_of.values()}
    # paid for applied updates never exceeds paid for learning; the rest was lost or is in progress
    assert (d["flops_learned"] <= d["flops_learning"] * (1 + 1e-9)).all()
    assert (d["flops_learning"] > d["flops_learned"]).any()
    # inherited updates: recount them from the tables along each line of weights
    source, born = dict(zip(b["id"], b["weights_from"])), dict(zip(b["id"], b["tick"]))
    when = {}
    for i, t in zip(u["id"], u["tick"]):
        when.setdefault(i, []).append(t)
    for i, claimed in zip(b["id"], b["inherited_updates"]):
        count, x = 0, i
        while source[x]:
            count += sum(t <= born[x] for t in when.get(source[x], []))
            x = source[x]
        assert count == claimed
    assert b["inherited_updates"].max() > 0
    child = b["weights_from"] > 0
    assert np.isnan(b["mutation_step"][child]).any() or (b["mutation_step"][child] > 0).all()


def test_decisions_and_hosts(run):
    d, h = tab(run, "decisions"), tab(run, "hosts")
    assert set(np.unique(d["tick"] % 5)) == {0} and (d["took_ticks"] >= 1).all() and (d["took_ticks"] > 1).any()
    assert (d["saw_energy"] > 0).all() and not d["ok"].all()
    assert len(h["site"]) == 4 * len(run.world.energy)                 # ticks 30, 60, 90, 120
    last = h["tick"] == 120
    np.testing.assert_allclose(h["host_energy"][last], np.asarray(run.world.energy))
    assert h["host_agents"][last].sum() == run.world.n_alive


def test_strikes_record_both_sides(run):
    i = tab(run, "interactions")
    hit = i["kind"] == "attack"
    c = run.world.params.conflict
    s = i["flops"][hit] / (i["flops"][hit] + i["guard"][hit] + c.toughness)
    np.testing.assert_allclose(i["damage"][hit], s * c.attack_wear)    # the rule, from the log alone
    assert (i["guard"][hit | (i["kind"] == "take")] > 0).any() and (i["flops"][i["kind"] == "give"] == 0).all()


def test_records_continue_after_a_resume(run, tmp_path):
    a = Experiment.create(config(), tmp_path / "r")
    a.run(until=63)
    b = Experiment.resume(tmp_path / "r")
    b.run()
    assert b.world.save_measures() == run.world.save_measures()
    assert b.log.learned == run.log.learned


def test_measures_are_not_world_state(run):
    w = _core.World(run.world.params)
    before = w.state_hash()
    w.load_measures(run.world.save_measures())
    assert w.state_hash() == before and w.save_measures() == run.world.save_measures()
    with pytest.raises(Exception):
        w.load_measures(b"short")


def test_last_drain_and_summary(run):
    n = 2
    d = {f"recent_{k}": np.zeros(n) for cols in DRAINS.values() for k in cols}
    d["recent_out_body"][:] = 5
    d["recent_out_robbed"][1] = 9
    assert last_drain(d).tolist() == ["staying alive", "robbed"]
    s = summary(run.dir)
    for part in ("use of owned compute", "energy gained", "energy spent", "largest drain before death", "birth requests"):
        assert sum(s[part].values()) == pytest.approx(1), part
    assert 0 < s["learning"]["share of time spent paying for learning"] < 1
    assert "Learning" in format_summary(s)


def test_summary_without_learning(tmp_path):
    e = Experiment.create(config(learning={"enabled": False}, ticks=60), tmp_path / "n")
    e.run()
    s = summary(e.dir)
    assert s["learning"]["updates, per finished life"] == 0 and s["use of owned compute"]["learning"] == 0
    format_summary(s)


def test_relative_step():
    import torch
    old = {"a": torch.tensor([3.0, 0.0]), "b": torch.tensor([4.0])}
    assert relative_step(old, {"a": torch.tensor([3.0, 1.0]), "b": torch.tensor([4.0])}) == pytest.approx(0.2)


def test_busy_config_is_busy():
    assert BUSY["world"]["conflict"]["enabled"]
