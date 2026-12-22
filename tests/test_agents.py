"""Step 4: agent bodies. Drain formula (4.5), starvation calibration, wear, migration,
death -> salvage, and full energy/compute conservation under random (test-only) behaviour."""

import math

import numpy as np
import pytest

from silsoc import _core

REL = 1e-9


def make_world(seed=0, **kw):
    p = _core.WorldParams()
    p.graph.seed = seed
    # Mechanism tests pin the original compute calibration (B = 5e7, so a 1/50 share
    # is 1e6 FLOPs/tick) to keep their FLOP arithmetic readable; the default
    # calibration itself is tested in test_learning.py.
    p.compute.budget_flops = 5e7
    p.compute.energy_per_flop = 2.8e-6
    for k, v in kw.items():
        setattr(p, k, v)
    return _core.World(p)


def non_power_site(w):
    return int(np.flatnonzero(np.asarray(w.is_power) == 0)[0])


def power_site(w):
    return int(np.flatnonzero(np.asarray(w.is_power) == 1)[0])


# ---- the drain formula -----------------------------------------------------------

def test_idle_fraction_interpolates_between_cool_and_hot():
    b = _core.BodyParams()
    assert _core.idle_fraction(b, 0.0) == pytest.approx(0.10)
    assert _core.idle_fraction(b, 25.0) == pytest.approx(0.10)
    assert _core.idle_fraction(b, 55.0) == pytest.approx(0.15)
    assert _core.idle_fraction(b, 85.0) == pytest.approx(0.20)
    assert _core.idle_fraction(b, 200.0) == pytest.approx(0.20)


def test_drain_matches_hand_calculation():
    b = _core.BodyParams()  # B_body .30, a = 1, lambda = .001
    d = _core.compute_drain(b, temperature=55.0, e_full=2.8, wear=0.5, e_held=400.0,
                            e_compute_used=1.2)
    idle = (0.30 + 0.15 * 2.8) * (1 + 1.0 * 0.5)
    assert d.idle == pytest.approx(idle)
    assert d.leak == pytest.approx(0.4)
    assert d.compute == pytest.approx(1.2)
    assert d.total == pytest.approx(idle + 0.4 + 1.2)


# ---- calibration: idle agent starves in ~1000 ticks (confirmed target) ---------

def ticks_until_death(w, a, limit=100_000):
    while w.agent_alive[a]:
        w.tick()
        assert w.tick_count < limit
    return w.tick_count


def test_average_idle_agent_starves_in_about_1000_ticks():
    w = make_world(seed=0)
    a = w.spawn_agent(non_power_site(w), 1000.0, 1 / 50)
    t = ticks_until_death(w, a)
    assert 900 <= t <= 1100, t


def test_starvation_matches_closed_form_without_wear():
    # Without wear and heat, dE/dt = -(c + lambda*E)  =>  t = ln(1 + lambda*E0/c) / lambda.
    p = _core.WorldParams()
    body = p.body
    p.body.irr_wear_rate = 0.0
    p.body.rev_wear_rate = 0.0
    p.heat_capacity = 1e12  # host temperature stays at ambient
    w = _core.World(p)
    a = w.spawn_agent(non_power_site(w), 1000.0, 1 / 50)
    c = body.body_drain + body.rho_cool * w.e_full(a)
    lam = body.self_discharge
    predicted = math.log(1 + lam * 1000.0 / c) / lam
    # discrete ticks vs continuous ODE: within a few ticks
    assert abs(ticks_until_death(w, a) - predicted) < 5


# ---- wear ------------------------------------------------------------------

def test_irreversible_wear_reaches_one_after_20000_ticks():
    w = make_world(seed=0)
    s = power_site(w)
    a = w.spawn_agent(s, 1000.0, 1 / 50)
    for _ in range(20_000):
        w.agent_harvest(a, 1000.0)  # keep it fed so it lives
        w.tick()
    assert w.agent_alive[a]
    assert w.agent_wear_irr[a] == pytest.approx(1.0, rel=1e-6)


def test_wear_raises_idle_cost():
    b = _core.BodyParams()
    d0 = _core.compute_drain(b, 25.0, 2.8, 0.0, 0.0, 0.0)
    d1 = _core.compute_drain(b, 25.0, 2.8, 1.0, 0.0, 0.0)
    assert d1.idle == pytest.approx(2 * d0.idle)  # a = 1: idle cost doubles at w = 1


def test_computing_hot_wears_faster():
    cool, hot = make_world(seed=0), make_world(seed=0)
    s = power_site(cool)
    ca = cool.spawn_agent(s, 1000.0, 1 / 50)
    ha = hot.spawn_agent(s, 1000.0, 1 / 50)
    hot.add_heat(s, 60 * hot.params.heat_capacity)  # +60 degrees
    for w, a in ((cool, ca), (hot, ha)):
        w.use_compute(a, w.allocation_flops(a))
        w.tick()
    assert hot.agent_wear_rev[ha] > cool.agent_wear_rev[ca]


# ---- compute use -------------------------------------------------------------

def test_compute_is_capped_by_allocation_and_costs_energy():
    w = make_world(seed=0)
    s = non_power_site(w)
    a = w.spawn_agent(s, 1000.0, 1 / 50)
    alloc = w.allocation_flops(a)
    assert alloc == pytest.approx(1e6)
    assert w.use_compute(a, 0.7 * alloc) == pytest.approx(0.7 * alloc)
    assert w.use_compute(a, 0.7 * alloc) == pytest.approx(0.3 * alloc)  # only what is left
    assert w.use_compute(a, 1.0) == 0.0
    idle = make_world(seed=0)
    b = idle.spawn_agent(s, 1000.0, 1 / 50)
    w.tick(); idle.tick()
    extra = w.agent_last_drain[a] - idle.agent_last_drain[b]
    assert extra == pytest.approx(w.e_full(a), rel=1e-6)  # flat out costs exactly E_full


# ---- migration ---------------------------------------------------------------

def test_migration_takes_travel_ticks_and_blocks_work():
    w = make_world(seed=0)
    g = w.graph
    s = power_site(w)
    nbrs = g.nbr[g.offsets[s]:g.offsets[s + 1]]
    to = int(nbrs[0])
    non_nbr = next(i for i in range(g.n_sites) if i != s and i not in nbrs)
    a = w.spawn_agent(s, 500.0, 1 / 50)
    assert not w.start_move(a, non_nbr)
    assert w.start_move(a, to)
    assert not w.start_move(a, to)  # already migrating
    eidx = next(k for k, (x, y, _) in enumerate(g.edges) if {x, y} == {s, to})
    ticks = g.travel_ticks[eidx]
    for t in range(ticks):
        assert w.agent_site[a] == s and w.agent_dest[a] == to
        assert w.agent_harvest(a, 10.0) == 0.0
        assert w.use_compute(a, 10.0) == 0.0
        w.tick()
    assert w.agent_site[a] == to and w.agent_dest[a] == -1


# ---- death and compute shares --------------------------------------------------

def test_death_turns_share_into_salvage_at_host():
    w = make_world(seed=0)
    s = non_power_site(w)
    a = w.spawn_agent(s, 5.0, 0.03)
    ticks_until_death(w, a)
    assert not w.agent_alive[a]
    assert w.agent_share[a] == 0.0 and w.agent_energy[a] == 0.0
    # genesis spread the unissued 0.97 evenly over all hosts; death added 0.03 here
    # (minus the tiny part already lost to wear, which also went to this host)
    assert w.salvage[s] == pytest.approx(0.03 + 0.97 / w.graph.n_sites, rel=1e-9)
    assert w.total_shares() == pytest.approx(1.0, rel=1e-12)
    assert w.total_ledger.deaths == 1


def test_population_limits():
    w = make_world(seed=0, max_agents=2)
    assert w.spawn_agent(0, 10.0, 0.5) == 0
    assert w.spawn_agent(0, 10.0, 0.5) == 1
    assert w.spawn_agent(0, 10.0, 0.0) == -1  # slots full
    w2 = make_world(seed=0)
    w2.spawn_agent(0, 10.0, 0.7)
    with pytest.raises(ValueError):
        w2.spawn_agent(0, 10.0, 0.4)  # would issue more than 100% of B
    with pytest.raises(ValueError):
        w2.spawn_agent(0, 5000.0, 0.0)  # above store_max


# ---- full conservation under a random (test-only) population ---------------------

def populate(w, rng, n=50):
    sites = rng.integers(0, w.graph.n_sites, size=n)
    for s in sites:
        w.spawn_agent(int(s), float(rng.uniform(200, 1000)), 1 / n)


def random_agent_phase(w, rng):
    g = w.graph
    for a in np.flatnonzero(np.asarray(w.agent_alive)):
        a = int(a)
        r = rng.random()
        if r < 0.4:
            w.agent_harvest(a, float(rng.uniform(0, 50)))
        elif r < 0.6:
            s = int(w.agent_site[a])
            nb = g.nbr[g.offsets[s]:g.offsets[s + 1]]
            w.start_move(a, int(nb[rng.integers(len(nb))]))
        w.use_compute(a, float(rng.uniform(0, 1.2)) * w.allocation_flops(a))


def world_energy(w):
    return float(np.sum(w.energy) + np.sum(w.agent_energy) + np.sum(w.heat))


def test_energy_and_shares_conserved_with_random_population():
    w = make_world(seed=21)
    rng = np.random.default_rng(5)
    populate(w, rng)
    w.tick()  # close the spawn tick (endowment)
    for _ in range(1500):
        hosts0 = float(np.sum(w.energy))
        agents0 = float(np.sum(w.agent_energy))
        heat0 = float(np.sum(w.heat))
        random_agent_phase(w, rng)
        w.tick(_core.Environment(inflow_scale=float(rng.uniform(0.3, 1.0))))
        L = w.last_ledger
        hosts1, agents1, heat1 = (float(np.sum(w.energy)), float(np.sum(w.agent_energy)),
                                  float(np.sum(w.heat)))
        assert hosts1 - hosts0 == pytest.approx(L.inflow - L.spilled - L.harvested, abs=1e-6)
        assert agents1 - agents0 == pytest.approx(L.harvested + L.endowed - L.drained, abs=1e-6)
        assert heat1 - heat0 == pytest.approx(L.heat_added - L.heat_shed, abs=1e-6)
        assert L.heat_added == pytest.approx(L.drained, rel=REL, abs=1e-12)
        assert w.total_shares() == pytest.approx(1.0, rel=1e-12)
        assert np.all(np.asarray(w.agent_energy) >= 0)
        assert np.all(np.asarray(w.agent_energy) <= w.params.body.store_max * (1 + REL))
        assert L.flops <= w.params.compute.budget_flops * (1 + REL)  # never above B
    # Whole-world law since creation (the world started with full power hosts).
    T = w.total_ledger
    initial_host_energy = float(np.sum(w.energy_cap))
    assert world_energy(w) == pytest.approx(
        initial_host_energy + T.inflow + T.endowed - T.spilled - T.heat_shed, rel=1e-9)


def test_same_seed_and_actions_give_identical_hash():
    hashes = []
    for _ in range(2):
        w = make_world(seed=8)
        rng = np.random.default_rng(99)
        populate(w, rng)
        for _ in range(300):
            random_agent_phase(w, rng)
            w.tick()
        hashes.append(w.state_hash())
    assert hashes[0] == hashes[1]
