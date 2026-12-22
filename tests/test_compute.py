"""Step 5: closed share supply, wear -> salvage, reclaiming, slow thinking (4.2, 4.3)."""

import numpy as np
import pytest

from silsoc import _core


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


def power_site(w):
    return int(np.flatnonzero(np.asarray(w.is_power))[0])


def non_power_site(w):
    return int(np.flatnonzero(np.asarray(w.is_power) == 0)[0])


# ---- closed supply ---------------------------------------------------------------

def test_genesis_closes_supply_and_spreads_unissued_share():
    w = make_world()
    w.spawn_agent(0, 500.0, 0.2)
    w.spawn_agent(1, 500.0, 0.3)
    assert not w.genesis_done
    w.tick()
    assert w.genesis_done
    assert w.total_shares() == pytest.approx(1.0, rel=1e-12)
    np.testing.assert_allclose(w.salvage, 0.5 / w.graph.n_sites, rtol=1e-6)
    with pytest.raises(RuntimeError):  # std::logic_error -> RuntimeError
        w.spawn_agent(2, 500.0, 0.0)


# ---- wear -> salvage ---------------------------------------------------------------

def test_worn_agents_leak_share_to_their_host():
    w = make_world()
    s = power_site(w)
    a = w.spawn_agent(s, 1000.0, 0.5)
    w.tick()  # genesis; wear is still 0 on the first tick, so nothing lost yet
    salvage_here0 = float(w.salvage[s])
    for _ in range(2000):
        w.agent_harvest(a, 1000.0)
        w.tick()
    lost = 0.5 - float(w.agent_share[a])
    assert lost > 0
    # every unit lost landed at this agent's host, and the ledger saw all of it
    assert float(w.salvage[s]) - salvage_here0 == pytest.approx(lost, rel=1e-9)
    assert w.total_ledger.share_to_salvage == pytest.approx(lost, rel=1e-9)
    assert w.total_shares() == pytest.approx(1.0, rel=1e-12)


def test_young_agents_lose_almost_nothing():
    w = make_world()
    a = w.spawn_agent(power_site(w), 1000.0, 0.02)
    w.tick()
    assert w.agent_share[a] == 0.02  # w = 0 on the first tick: no loss at all


# ---- reclaiming ----------------------------------------------------------------

def test_reclaim_is_rate_limited_and_costs_energy():
    w = make_world()
    s = non_power_site(w)
    a = w.spawn_agent(s, 1000.0, 0.01)
    w.tick()  # genesis: this host now holds 0.99/128 ~= 0.0077 salvage
    rate = w.params.compute.reclaim_rate
    assert w.request_reclaim(a, 1.0) == pytest.approx(rate)  # capped
    e0, sh0 = float(w.agent_energy[a]), float(w.agent_share[a])
    w.tick()
    L = w.last_ledger
    assert L.share_reclaimed == pytest.approx(rate)
    assert L.reclaim_energy == pytest.approx(rate * w.params.compute.reclaim_energy_per_share)
    # + rate reclaimed, minus a ~1e-10 wear loss in the same tick
    assert float(w.agent_share[a]) == pytest.approx(sh0 + rate, rel=1e-7)
    assert float(w.agent_share[a]) < sh0 + rate
    assert float(w.agent_energy[a]) < e0 - L.reclaim_energy + 1e-9


def test_competing_reclaims_split_proportionally_not_by_slot_order():
    p = _core.WorldParams()
    p.compute.reclaim_rate = 1.0  # no rate cap, so only salvage limits
    p.compute.reclaim_energy_per_share = 0.0
    w = _core.World(p)
    s = non_power_site(w)
    a = w.spawn_agent(s, 1000.0, 0.0)
    b = w.spawn_agent(s, 1000.0, 0.0)
    w.tick()
    avail = float(w.salvage[s])
    w.request_reclaim(a, avail)       # each asks for everything
    w.request_reclaim(b, 3 * avail)   # b asks for 3x as much
    w.tick()
    # The pool was emptied; the only salvage left is what a and b lost to wear
    # after reclaiming, in the same tick.
    assert float(w.salvage[s]) == pytest.approx(w.last_ledger.share_to_salvage, rel=1e-9)
    assert float(w.agent_share[a]) == pytest.approx(avail * 1 / 4, rel=1e-6)
    assert float(w.agent_share[b]) == pytest.approx(avail * 3 / 4, rel=1e-6)


def test_poor_agents_get_only_what_they_can_pay_for():
    w = make_world()
    s = non_power_site(w)
    a = w.spawn_agent(s, 0.05, 0.0)  # 0.05 energy buys 2.5e-5 share at 2000/share
    w.tick()
    w.request_reclaim(a, 1.0)
    e_before = float(w.agent_energy[a])
    w.tick()
    got = w.last_ledger.share_reclaimed
    assert got == pytest.approx(e_before / w.params.compute.reclaim_energy_per_share, rel=1e-9)


# ---- slow thinking -----------------------------------------------------------------

def decision_ticks(w, a, n_ticks):
    out = []
    for t in range(n_ticks):
        w.think()
        if w.agent_decided[a]:
            out.append(t)
        w.tick()
    return out


def test_fast_brain_decides_every_tick_and_leaves_room():
    w = make_world()
    a = w.spawn_agent(power_site(w), 1000.0, 1 / 50)   # allocation 1e6 FLOPs
    w.set_decision_cost(a, 0.25e6)                       # GRU-128-sized decision
    w.think()
    assert w.agent_decided[a] == 1
    assert w.agent_flops_used[a] == pytest.approx(0.25e6)
    assert w.use_compute(a, 1e9) == pytest.approx(0.75e6)  # rest is free for learning
    w.tick()
    assert decision_ticks(w, a, 5) == [0, 1, 2, 3, 4]


def test_slow_brain_decides_every_ceil_k_ticks():
    w = make_world()
    a = w.spawn_agent(power_site(w), 1000.0, 1 / 50)    # allocation 1e6
    w.set_decision_cost(a, 3.4e6)                        # GRU-512-sized decision
    ticks = decision_ticks(w, a, 12)
    assert ticks == [3, 7, 11]                           # every ceil(3.4) = 4 ticks
    assert w.total_ledger.decisions == 3


def test_thinking_never_exceeds_allocation_and_costs_energy():
    w = make_world()
    s = power_site(w)
    a = w.spawn_agent(s, 1000.0, 1 / 50)
    w.set_decision_cost(a, 3.4e6)
    for _ in range(3):
        w.think()
        assert w.agent_flops_used[a] == pytest.approx(w.allocation_flops(a))  # flat out
        assert w.use_compute(a, 1.0) == 0.0  # nothing left, no banking
        w.tick()
        assert w.last_ledger.flops == pytest.approx(w.allocation_flops(a))


def test_thinking_pauses_while_migrating():
    w = make_world()
    s = power_site(w)
    g = w.graph
    to = int(g.nbr[g.offsets[s]])
    a = w.spawn_agent(s, 1000.0, 1 / 50)
    w.set_decision_cost(a, 3.4e6)
    w.think(); w.tick()                       # progress 1e6
    assert w.start_move(a, to)
    while w.agent_dest[a] != -1:
        w.think()
        assert w.agent_progress[a] == pytest.approx(1e6)  # frozen, not lost
        w.tick()


def test_zero_cost_brain_decides_every_tick_for_free():
    w = make_world()
    a = w.spawn_agent(power_site(w), 1000.0, 1 / 50)
    w.think()
    assert w.agent_decided[a] == 1 and w.agent_flops_used[a] == 0.0


def test_think_twice_in_one_tick_is_an_error():
    w = make_world()
    w.think()
    with pytest.raises(RuntimeError):
        w.think()


# ---- all compute invariants together, random (test-only) population --------------

def test_compute_invariants_with_random_population():
    w = make_world(seed=13)
    rng = np.random.default_rng(3)
    n = 50
    for s in rng.integers(0, w.graph.n_sites, size=n):
        a = w.spawn_agent(int(s), float(rng.uniform(300, 1000)), 0.9 / n)
        w.set_decision_cost(a, float(rng.choice([0.08e6, 0.25e6, 0.9e6, 3.4e6])))
    g = w.graph
    B = w.params.compute.budget_flops
    for _ in range(2000):
        w.think()
        alive = np.flatnonzero(np.asarray(w.agent_alive))
        for a in alive:
            a = int(a)
            if not w.agent_decided[a]:
                continue  # proposed rule: a thinking agent does nothing
            r = rng.random()
            if r < 0.4:
                w.agent_harvest(a, 50.0)
            elif r < 0.6:
                st = int(w.agent_site[a])
                nb = g.nbr[g.offsets[st]:g.offsets[st + 1]]
                w.start_move(a, int(nb[rng.integers(len(nb))]))
            elif r < 0.8:
                w.request_reclaim(a, 1.0)
            w.use_compute(a, float(rng.uniform(0, 1)) * w.allocation_flops(a))
        used = np.asarray(w.agent_flops_used).copy()
        alloc = np.asarray(w.agent_share) * B
        assert np.all(used <= alloc * (1 + 1e-12) + 1e-9)    # nobody above allocation
        w.tick()
        L = w.last_ledger
        assert L.flops <= B * (1 + 1e-12)                     # world never above B
        assert w.total_shares() == pytest.approx(1.0, rel=1e-12)
        assert np.all(np.asarray(w.salvage) >= -1e-15)
        assert np.all(np.asarray(w.agent_share) >= 0)
    T = w.total_ledger
    assert T.share_reclaimed > 0 and T.share_to_salvage > 0 and T.decisions > 0
