"""Step 3: hosts, energy, heat. Conservation is the central invariant (handoff 9.1)."""

import numpy as np
import pytest

from silsoc import _core

REL = 1e-9


def make_world(seed=0, **kw):
    p = _core.WorldParams()
    p.graph.seed = seed
    for k, v in kw.items():
        setattr(p, k, v)
    return _core.World(p)


def random_harvests(w, rng, n_calls=40, max_amount=400.0):
    """Stand-in for agents (test only): random harvest attempts at random hosts."""
    n = w.graph.n_sites
    got = 0.0
    for _ in range(n_calls):
        got += w.harvest(int(rng.integers(n)), float(rng.uniform(0, max_amount)))
    return got


# ---- setup ------------------------------------------------------------------

def test_power_hosts_setup():
    w = make_world(seed=3, n_power_sites=12)
    isp = np.asarray(w.is_power).astype(bool)
    assert isp.sum() == 12
    assert np.asarray(w.inflow_share).sum() == pytest.approx(1.0, rel=REL)
    assert np.all(np.asarray(w.inflow_share)[~isp] == 0)
    assert np.all(np.asarray(w.energy_cap)[~isp] == 0)
    np.testing.assert_array_equal(w.energy, w.energy_cap)  # starts full


def test_views_are_zero_copy_and_read_only():
    w = make_world()
    e = np.asarray(w.energy)
    assert not e.flags.writeable
    s = int(np.argmax(e))
    before = e[s]
    w.harvest(s, 1.0)
    assert e[s] == before - 1.0  # the same view sees C++ changes: no copy


def test_same_seed_same_state():
    a, b = make_world(seed=11), make_world(seed=11)
    for _ in range(50):
        a.tick(); b.tick()
    assert a.state_hash() == b.state_hash()
    assert make_world(seed=12).state_hash() != make_world(seed=11).state_hash()


# ---- energy conservation ---------------------------------------------------------

@pytest.mark.parametrize("inflow_scale", [1.0, 0.4, 0.0])
def test_energy_conserved_every_tick(inflow_scale):
    w = make_world(seed=5)
    rng = np.random.default_rng(0)
    env = _core.Environment(inflow_scale=inflow_scale)
    start = float(np.sum(w.energy))
    for _ in range(500):
        before = float(np.sum(w.energy))
        got = random_harvests(w, rng)
        w.tick(env)
        led = w.last_ledger
        after = float(np.sum(w.energy))
        assert led.harvested == pytest.approx(got, rel=REL, abs=1e-9)
        assert after - before == pytest.approx(led.inflow - led.spilled - led.harvested,
                                               rel=REL, abs=1e-6)
    t = w.total_ledger
    end = float(np.sum(w.energy))
    assert end - start == pytest.approx(t.inflow - t.spilled - t.harvested, rel=REL, abs=1e-6)


def test_inflow_matches_environment_exactly():
    w = make_world(seed=1, inflow_total=1000.0)
    w.tick(_core.Environment(inflow_scale=0.25))
    assert w.last_ledger.inflow == pytest.approx(250.0, rel=REL)
    w.tick(_core.Environment(inflow_scale=0.0))
    assert w.last_ledger.inflow == 0.0


def test_full_hosts_spill_everything():
    w = make_world(seed=2)  # starts full, nobody harvests
    w.tick()
    led = w.last_ledger
    assert led.spilled == pytest.approx(led.inflow, rel=REL)
    np.testing.assert_allclose(w.energy, w.energy_cap, rtol=REL)


def test_stocks_never_negative_or_over_cap():
    w = make_world(seed=7)
    rng = np.random.default_rng(1)
    for _ in range(300):
        random_harvests(w, rng, n_calls=80, max_amount=2000.0)
        w.tick(_core.Environment(inflow_scale=float(rng.uniform(0, 1))))
        e, cap = np.asarray(w.energy), np.asarray(w.energy_cap)
        assert np.all(e >= 0)
        assert np.all(e <= cap * (1 + REL))


def test_harvest_takes_at_most_what_exists():
    w = make_world(seed=4)
    s = int(np.argmax(w.energy))
    stock = float(w.energy[s])
    assert w.harvest(s, stock * 10) == pytest.approx(stock)
    assert w.harvest(s, 5.0) == 0.0
    assert w.harvest(s, -3.0) == 0.0


# ---- heat ------------------------------------------------------------------

def test_heat_decays_exponentially_and_is_conserved():
    w = make_world(seed=0, shed_rate=0.1, heat_capacity=100.0, ambient=25.0)
    w.add_heat(5, 1000.0)
    assert w.temperature(5) == pytest.approx(35.0)
    for _ in range(10):
        w.tick()
    assert w.heat[5] == pytest.approx(1000.0 * 0.9**10, rel=REL)
    t = w.total_ledger
    assert float(np.sum(w.heat)) == pytest.approx(t.heat_added - t.heat_shed, rel=REL)


def test_hot_laptop_sheds_heat_slower():
    cool, hot = make_world(seed=0), make_world(seed=0)
    for w in (cool, hot):
        w.add_heat(0, 500.0)
    for _ in range(20):
        cool.tick(_core.Environment(shed_scale=1.0))
        hot.tick(_core.Environment(shed_scale=0.5))
    assert hot.heat[0] > cool.heat[0]
