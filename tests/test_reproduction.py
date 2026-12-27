"""Step 10a: reproduction (budding and consensual pairing), inheritance with mutation,
lineage, the population cap and the memory veto on births."""

import numpy as np
import pytest
import torch

from silsoc import _core
from silsoc.brains import BrainPool
from silsoc.brains.batched import _param_shapes, init_params
from silsoc.brains.flops import BrainSpec, memory_bytes
from silsoc.brains.pool import child_reserve
from silsoc.env import SiliconEnv
from silsoc.evolution import child_genome, child_weights, diversity_report
from silsoc.evolution.inherit import _AXES
from silsoc.genome import Genome
from silsoc.learning import Learner, PPOConfig
from silsoc.sensors import EnvironmentFeed, InflowMapping, SensorReading

L = _core.obs_layout
V = L.Verb
PLUGGED = SensorReading(ac_online=1, battery_pct=100.0, battery_saver=0, power_mode=4, gpu_temp_c=45.0)
QTY = {0.1: 0, 0.25: 1, 0.5: 2, 1.0: 3}


def make_world(seed=0, **kw):
    p = _core.WorldParams()
    p.graph.seed = seed
    for k, v in kw.items():
        setattr(p, k, v)
    return _core.World(p)


def site(w):
    return int(np.flatnonzero(np.asarray(w.is_power) == 0)[0])


def act(w, a, verb, target=0, qty=0, item=0):
    w.act_verb[a] = int(verb.value)
    w.act_target[a] = target
    w.act_qty[a] = qty
    w.act_item[a] = item


def row_of(w, a, b):
    """Observation row in which agent a sees agent b."""
    return L.kAgent0 + list(np.asarray(w.obs_ids)[a, L.kAgent0:]).index(w.agent_id[b])


def step(w, acts=()):
    """One tick in which only the given (agent, verb, target, qty) act."""
    w.think()
    finish(w, acts)


def finish(w, acts=()):
    """The rest of a tick whose think() already ran (rows of the snapshot are known)."""
    for a in range(w.params.max_agents):
        w.act_verb[a] = int(V.Noop.value)
    for a, verb, target, qty in acts:
        act(w, a, verb, target, qty)
    w.apply_actions()
    w.tick()


# ---- world: budding ---------------------------------------------------------------------

def test_budding_moves_energy_and_share_and_pays_the_birth_cost():
    w = make_world()
    s = site(w)
    a = w.spawn_agent(s, 800.0, 0.04)
    step(w)   # genesis tick (books the endowment)
    e_a = float(w.agent_energy[a])
    e0 = float(np.sum(w.energy) + np.sum(w.agent_energy) + np.sum(w.heat))
    step(w, [(a, V.Reproduce, 0, QTY[0.25])])
    (child, pa, pb, e, sh), = w.births_last
    assert (pa, pb) == (a, -1)
    assert e == pytest.approx(0.25 * (e_a - 50.0)) and sh == pytest.approx(0.01)
    assert w.agent_alive[child] and w.agent_site[child] == s
    assert int(w.agent_parent_a[child]) == int(w.agent_id[a]) and int(w.agent_parent_b[child]) == 0
    Ld = w.last_ledger
    assert Ld.births == 1 and Ld.birth_cost == pytest.approx(50.0)
    assert Ld.born_energy == pytest.approx(e) and Ld.born_share == pytest.approx(sh)
    assert w.total_shares() == pytest.approx(1.0, rel=1e-12)
    e1 = float(np.sum(w.energy) + np.sum(w.agent_energy) + np.sum(w.heat))
    assert e1 - e0 == pytest.approx(Ld.inflow + Ld.endowed - Ld.spilled - Ld.heat_shed, abs=1e-6)


def test_budding_everything_is_giving_your_life_for_the_child():
    w = make_world()
    a = w.spawn_agent(site(w), 400.0, 0.02)
    step(w, [(a, V.Reproduce, 0, QTY[1.0])])
    (child, *_), = w.births_last
    assert not w.agent_alive[a] and w.agent_alive[child]
    assert w.last_ledger.born_energy == pytest.approx(350.0)


def test_child_energy_is_capped_by_its_store_and_the_rest_stays_with_the_parent():
    w = make_world()
    a = w.spawn_agent(site(w), 1000.0, 0.02)
    b = w.spawn_agent(site(w), 1000.0, 0.02)
    w.set_repro_mode(a, 1)
    w.set_repro_mode(b, 1)
    w.think()
    finish(w, [(a, V.Reproduce, row_of(w, a, b), QTY[1.0])])
    w.think()
    finish(w, [(b, V.Reproduce, row_of(w, b, a), QTY[1.0])])
    (child, _, _, e, _), = w.births_last
    assert e == pytest.approx(w.params.body.store_max)   # 2 x 975 offered, 1000 fits
    assert w.agent_alive[a] and w.agent_alive[b]         # the excess stayed home


@pytest.mark.parametrize("why", ["full", "memory", "poor", "migrating"])
def test_failed_births_cost_nothing(why):
    w = make_world(max_agents=1 if why == "full" else 500)
    s = site(w)
    a = w.spawn_agent(s, 30.0 if why == "poor" else 800.0, 0.02)
    if why == "memory":
        w.set_child_mem(a, 100.0)
        w.memory_free = 99.0
    if why == "migrating":
        nb = int(w.graph.nbr[w.graph.offsets[s]])
    w.think()
    if why == "migrating":
        w.start_move(a, nb)
    e_before = float(w.agent_energy[a])
    finish(w, [(a, V.Reproduce, 0, QTY[0.5])])
    assert w.births_last == []
    Ld = w.last_ledger
    assert Ld.births == 0 and Ld.birth_cost == 0
    if why != "migrating":   # a migrating agent cannot even ask (invalid action)
        assert Ld.failed_births == 1
        assert float(w.agent_energy[a]) == pytest.approx(e_before - Ld.drained)


@pytest.mark.parametrize("energy,think_share,born", [
    (260.0, 0.0099, True),    # 0.5 * (260 - 50) = 105 energy, 0.01 share: viable
    (240.0, 0.0099, False),   # 95 energy: too little
    (260.0, 0.0101, False),   # 0.01 share cannot run one decision per tick
])
def test_a_child_that_could_not_run_is_never_born(energy, think_share, born):
    w = make_world()
    a = w.spawn_agent(site(w), energy, 0.02)
    w.set_decision_cost(a, think_share * w.params.compute.budget_flops)
    step(w, [(a, V.Reproduce, 0, QTY[0.5])])
    Ld = w.last_ledger
    assert (Ld.births, Ld.failed_births) == ((1, 0) if born else (0, 1))
    if not born:   # a failed birth moves nothing and costs nothing
        assert Ld.birth_cost == 0 and Ld.born_energy == 0 and Ld.born_share == 0
        assert float(w.agent_energy[a]) == pytest.approx(energy - Ld.drained)


def test_a_pair_can_pool_a_viable_child_neither_could_afford():
    w, a, b = pair_world()
    for x in (a, b):   # the child needs 0.012 share: a gives 0.01, b gives 0.004
        w.set_decision_cost(x, 0.0)
    finish(w, [(a, V.Reproduce, row_of(w, a, b), QTY[0.5])])
    for x in (a, b):
        w.set_decision_cost(x, 0.012 * w.params.compute.budget_flops)
    w.think()
    assert w.agent_decided[b]                 # b's own 0.04 share affords the decision
    finish(w, [(b, V.Reproduce, row_of(w, b, a), QTY[0.1])])
    assert w.last_ledger.births == 1          # 0.01 + 0.004 = 0.014 share


def test_each_birth_draws_its_childs_memory():
    w = make_world()
    a = w.spawn_agent(site(w), 1000.0, 0.02)
    w.set_child_mem(a, 100.0)
    w.memory_free = 250.0
    for _ in range(3):
        step(w, [(a, V.Reproduce, 0, QTY[0.25])])
    assert 0.25 * (float(w.agent_energy[a]) - 50.0) > 100.0   # memory failed, not energy
    assert w.total_ledger.births == 2 and w.total_ledger.failed_births == 1
    assert w.memory_free == pytest.approx(50.0)


# ---- world: pairing with consent --------------------------------------------------------

def pair_world():
    w = make_world()
    s = site(w)
    a = w.spawn_agent(s, 600.0, 0.02)
    b = w.spawn_agent(s, 400.0, 0.04)
    w.set_repro_mode(a, 1)
    w.set_repro_mode(b, 1)
    w.think()   # the caller finishes this tick
    return w, a, b


def test_pairing_needs_both_to_choose_each_other():
    w, a, b = pair_world()
    finish(w, [(a, V.Reproduce, row_of(w, a, b), QTY[0.5])])      # a offers
    assert w.births_last == [] and w.last_ledger.births == 0
    w.think()
    ob = np.asarray(w.obs)
    assert ob[b, row_of(w, b, a), L.kAgentOffersMe] == 1.0        # b sees the offer
    assert ob[a, L.kSelf, L.kSelfOfferOpen] == 1.0
    assert ob[a, L.kSelf, L.kSelfReproMode] == 1.0
    ea, eb = float(w.agent_energy[a]), float(w.agent_energy[b])   # a paid a tick of upkeep
    finish(w, [(b, V.Reproduce, row_of(w, b, a), QTY[0.25])])     # b accepts
    (child, pa, pb, e, sh), = w.births_last
    assert (pa, pb) == (a, b)
    assert e == pytest.approx(0.5 * (ea - 25) + 0.25 * (eb - 25))    # cost split evenly
    assert sh == pytest.approx(0.5 * 0.02 + 0.25 * 0.04)
    assert w.last_ledger.birth_cost == pytest.approx(50.0)
    w.think()
    assert np.asarray(w.obs)[a, L.kSelf, L.kSelfOfferOpen] == 0.0  # consumed


def test_unanswered_offers_expire():
    w, a, b = pair_world()
    finish(w, [(a, V.Reproduce, row_of(w, a, b), QTY[0.5])])
    for _ in range(w.params.offer_ticks + 1):
        step(w)
    w.think()
    assert np.asarray(w.obs)[b, row_of(w, b, a), L.kAgentOffersMe] == 0.0
    finish(w, [(b, V.Reproduce, row_of(w, b, a), QTY[0.5])])        # now only b's own offer
    assert w.births_last == []


def test_a_pairing_agent_cannot_bud():
    w, a, b = pair_world()
    finish(w, [(a, V.Reproduce, L.kSelf, QTY[0.5])])   # target is not an agent row
    assert w.births_last == [] and w.last_ledger.invalid_actions == 1


# ---- inheritance and mutation -----------------------------------------------------------

def test_mutation_rates_match_their_settings():
    rng = np.random.default_rng(0)
    parent = Genome(spec=BrainSpec(128, 1))
    kids = [child_genome([parent], rng) for _ in range(4000)]
    size = np.mean([k.spec.hidden != 128 for k in kids])
    depth = np.mean([k.spec.depth != 1 for k in kids])
    flip = np.mean([k.repro_mode != 0 for k in kids])
    assert 0.035 < size < 0.065 and 0.035 < depth < 0.065 and flip < 0.02
    lr = np.log([k.learning_rate / parent.learning_rate for k in kids])
    assert abs(lr.mean()) < 0.01 and 0.09 < lr.std() < 0.11
    assert all(k.learning_rate > 0 and k.mutation_scale > 0 for k in kids)


def test_two_parents_traits_come_from_either_parent():
    rng = np.random.default_rng(1)
    p1 = Genome(spec=BrainSpec(64, 0), learning_rate=1e-4)
    p2 = Genome(spec=BrainSpec(256, 2), learning_rate=1e-2)
    kids = [child_genome([p1, p2], rng) for _ in range(400)]
    small = np.mean([k.learning_rate < 1e-3 for k in kids])
    assert 0.4 < small < 0.6


def test_child_weights_are_parent_weights_plus_relative_noise():
    spec = BrainSpec(128, 0)
    P = init_params(spec, 5)
    g = Genome(spec=spec, mutation_scale=0.01)
    child = child_weights(P, spec, g, np.random.default_rng(0), seed=9)
    for k in P:
        if P[k].abs().max() == 0:
            continue
        rel = ((child[k] - P[k]).pow(2).mean().sqrt() / P[k].pow(2).mean().sqrt()).item()
        assert 0.008 < rel < 0.012
    g0 = Genome(spec=spec, mutation_scale=0.0)
    same = child_weights(P, spec, g0, np.random.default_rng(0), seed=9)
    assert all(torch.equal(same[k], P[k]) for k in P)


@pytest.mark.parametrize("old,new", [(128, 256), (256, 128), (64, 128), (128, 64)])
def test_resizing_keeps_every_overlapping_weight_per_gate(old, new):
    so, sn = BrainSpec(old, 1), BrainSpec(new, 1)
    P = init_params(so, 3)
    P = {k: v + 0.1 * torch.randn(v.shape, generator=torch.Generator().manual_seed(1)) for k, v in P.items()}
    g = Genome(spec=sn, mutation_scale=0.0)
    out = child_weights(P, so, g, np.random.default_rng(0), seed=4)
    fresh = init_params(sn, 4)
    for k, axes in _AXES.items():
        assert tuple(out[k].shape) == _param_shapes(sn)[k]
        o, n = P[k], out[k]
        if "G" in axes:   # compare gate by gate
            ax = axes.index("G")
            o = o.reshape(*o.shape[:ax], 3, -1, *o.shape[ax + 1:])
            n = n.reshape(*n.shape[:ax], 3, -1, *n.shape[ax + 1:])
        idx = tuple(slice(0, min(a, b)) for a, b in zip(o.shape, n.shape))
        assert torch.equal(n[idx], o[idx]), k
    if new > old:   # padded hidden units start like a newborn's
        assert torch.equal(out["gru_wh"][old:, :], fresh["gru_wh"][old:, :])


# ---- the brain pool: newborns get inherited brains ---------------------------------------

def make_pool(n=2, spec=BrainSpec(64, 0), **kw):
    w = make_world(**{k: v for k, v in kw.items() if k != "memory_budget"})
    pool = BrainPool(w, seed=0, **({"memory_budget": kw["memory_budget"]} if "memory_budget" in kw else {}))
    s = site(w)
    agents = [w.spawn_agent(s, 800.0, 0.02) for _ in range(n)]
    for a in agents:
        pool.add_agent(a, Genome(spec=spec, mutation_scale=0.01))
    return w, pool, agents


def test_newborn_gets_its_parents_current_weights_with_a_fresh_optimizer():
    w, pool, (a, _) = make_pool()
    b = pool.buckets[BrainSpec(64, 0)]
    b.adam_t[b.agents.index(a)] = 7                     # the parent has been learning
    b.h[b.agents.index(a)] = 1.0
    step(w, [(a, V.Reproduce, 0, QTY[0.25])])
    pool.sync()
    (child, *_), = w.births_last
    g, gp = pool.genome_of[child], pool.genome_of[a]
    assert g.parents == (int(w.agent_id[a]),) and g.founder == gp.founder == int(w.agent_id[a])
    assert g.generation == 1 and g.genome_id == int(w.agent_id[child])
    cb = pool.buckets[g.spec]
    r = cb.agents.index(child)
    assert cb.adam_t[r] == 0 and torch.all(cb.h[r] == 0) and np.all(pool.last_h[child] == 0)
    if g.spec == gp.spec:
        pa = b.P["head_w"][b.agents.index(a)]
        rel = ((cb.P["head_w"][r] - pa).norm() / pa.norm()).item()
        assert 0 < rel < 0.05
    assert w.agent_repro_mode[child] == g.repro_mode
    assert w.agent_child_mem[child] == child_reserve(g.spec)
    assert int(w.agent_id[child]) in pool.lineage


def test_a_parent_that_dies_giving_birth_still_passes_on_its_brain():
    w, pool, (a, _) = make_pool()
    step(w, [(a, V.Reproduce, 0, QTY[1.0])])
    assert not w.agent_alive[a]
    pool.sync()
    (child, *_), = w.births_last
    assert child in pool.genome_of and a not in pool.genome_of
    assert pool.memory_used == sum(memory_bytes(s) for s in pool.spec_of.values())


def test_sync_catches_up_with_several_generations_and_reused_slots():
    w, pool, (a, b) = make_pool()
    step(w, [(a, V.Reproduce, 0, QTY[1.0])])          # a dies; child c
    (c, *_), = w.births_last
    step(w, [(c, V.Reproduce, 0, QTY[0.5])])          # c (no brain yet) buds g, maybe into a's slot
    (g, *_), = w.births_last
    pool.sync()
    assert pool.genome_of[g].generation == 2
    assert pool.genome_of[g].founder == pool.genome_of[c].founder == int(pool.lineage[int(w.agent_id[c])][1])
    assert pool.births == 2 and set(pool.genome_of) == {b, c, g}


def test_pool_memory_vetoes_births_that_would_not_fit():
    spec = BrainSpec(64, 0)
    budget = 2 * memory_bytes(spec) + child_reserve(spec) - 1   # one child short
    w, pool, (a, _) = make_pool(memory_budget=budget)
    step(w, [(a, V.Reproduce, 0, QTY[0.25])])
    assert w.births_last == [] and w.last_ledger.failed_births == 1
    pool.sync()
    assert pool.memory_used <= pool.memory_budget


# ---- the learner: the child signal, and determinism with births --------------------------

class ForcedPool(BrainPool):
    """Samples as usual, then makes agent 0 bud (test only)."""
    def __call__(self, env, idx):
        super().__call__(env, idx)
        if 0 in idx:
            env.verb[0] = int(V.Reproduce.value)
            env.qty[0] = QTY[0.25]


def make_env_pool(seed=0, n=6, cls=BrainPool):
    p = _core.WorldParams()
    p.graph.seed = seed
    env = SiliconEnv(p, EnvironmentFeed.scripted(lambda t: PLUGGED, InflowMapping()))
    pool = cls(env.world, seed=seed)
    power = np.flatnonzero(np.asarray(env.world.is_power))
    for i in range(n):
        a = env.world.spawn_agent(int(power[i % len(power)]), 600.0, 1 / 50)
        pool.add_agent(a, Genome(spec=BrainSpec(64, 0)))
    return env, pool


def test_parents_are_rewarded_for_children_through_their_genome():
    env, pool = make_env_pool(cls=ForcedPool)
    lrn = Learner(env, pool, PPOConfig(steps=8, epochs=1, piece=4, round_ticks=4))
    before = lrn.rollout.acc_r[0]
    lrn.step()
    assert any(pa == 0 for _, pa, _, _, _ in env.world.births_last)
    gained = lrn.rollout.acc_r[0] - before
    # alive (1) + child (1000), both scaled by (1 - gamma), plus nothing else in gen 0
    assert gained == pytest.approx((1.0 + 1000.0) * lrn.reward_scale, rel=1e-6)


def run(seed, ticks=60):
    env, pool = make_env_pool(seed=seed, n=10)
    for _ in range(ticks):
        env.step(pool)
    return env.world.state_hash(), pool


def test_reproduction_is_deterministic_and_actually_happens():
    h1, p1 = run(3)
    h2, p2 = run(3)
    assert h1 == h2 and p1.births > 0
    assert sorted(p1.lineage) == sorted(p2.lineage)
    for spec, b in p1.buckets.items():
        assert torch.equal(b.P["head_w"][: b.n], p2.buckets[spec].P["head_w"][: b.n])
    rep = diversity_report(p1)
    assert rep["alive"] == len(p1.genome_of) and rep["births_total"] == p1.births
    assert 1 <= rep["founder_lines"] <= 10 and rep["generation_max"] >= 1
