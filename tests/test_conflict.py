"""Step 10b: Take, Attack, Guard (decided by committed compute), the kin tag, and the
conflict OFF / ON conditions."""

import numpy as np
import pytest
import torch

from silsoc import _core
from silsoc.analysis.baselines import RandomPolicy
from silsoc.brains import BrainPool
from silsoc.brains.batched import PACKED, PACKED_WIDTH, action_logp, sample_actions_np
from silsoc.brains.flops import BrainSpec
from silsoc.env import SiliconEnv
from silsoc.genome import KIN_DIMS, Genome
from silsoc.learning import Learner, PPOConfig
from silsoc.sensors import EnvironmentFeed, InflowMapping, SensorReading

L = _core.obs_layout
V = L.Verb
PLUGGED = SensorReading(ac_online=1, battery_pct=100.0, battery_saver=0, power_mode=4, gpu_temp_c=45.0)
FULL, HALF = 3, 2   # quantity bins 1.0 and 0.5
B = _core.WorldParams().compute.budget_flops
K = _core.WorldParams().conflict.toughness


def make_world(agents, conflict=True, **conflict_params):
    """World with `agents` = [(energy, share), ...] together at one host without power."""
    p = _core.WorldParams()
    p.conflict.enabled = conflict
    for k, v in conflict_params.items():
        setattr(p.conflict, k, v)
    w = _core.World(p)
    s = int(np.flatnonzero(np.asarray(w.is_power) == 0)[0])
    ids = [w.spawn_agent(s, e, sh) for e, sh in agents]
    w.think()
    w.tick()                     # genesis tick
    w.think()
    return w, ids


def row_of(w, a, b):
    return L.kAgent0 + list(np.asarray(w.obs_ids)[a, L.kAgent0:]).index(w.agent_id[b])


def finish(w, acts):
    """Rest of a tick whose think() already ran. acts: (agent, verb, victim or None, qty)."""
    for a, verb, victim, qty in acts:
        w.act_verb[a] = int(verb.value)
        w.act_target[a] = 0 if victim is None else row_of(w, a, victim)
        w.act_qty[a] = qty
    w.apply_actions()
    w.tick()


def total_energy(w):
    return float(np.sum(w.energy) + np.sum(w.agent_energy) + np.sum(w.heat))


# ---- the mechanics ----------------------------------------------------------------------

def test_take_moves_energy_in_proportion_to_committed_compute():
    w, (thief, victim) = make_world([(500.0, 0.02), (500.0, 0.02)])
    e0, p = total_energy(w), 0.5 * float(w.agent_share[thief]) * B
    finish(w, [(thief, V.Take, victim, HALF)])
    Ld = w.last_ledger
    assert Ld.takes == 1 and Ld.taken_energy == pytest.approx(100.0 * p / (p + K))
    assert Ld.conflict_flops == pytest.approx(p) and Ld.flops == pytest.approx(p)   # paid for
    assert float(w.agent_stolen[victim]) == pytest.approx(Ld.taken_energy)
    assert total_energy(w) - e0 == pytest.approx(Ld.inflow - Ld.spilled - Ld.heat_shed, abs=1e-6)
    w.think()
    ob = np.asarray(w.obs)[victim]                                   # the victim sees who
    assert ob[row_of(w, victim, thief), L.kAgentTookEnergy] == pytest.approx(Ld.taken_energy / L.kGiftNorm, rel=1e-5)
    assert ob[L.kSelf, L.kSelfStolen] == pytest.approx(Ld.taken_energy / L.kGiftNorm, rel=1e-5)


def test_attack_adds_repairable_wear_and_the_victim_sees_who():
    w, (a, b) = make_world([(500.0, 0.02), (500.0, 0.02)])
    p = float(w.agent_share[a]) * B
    finish(w, [(a, V.Attack, b, FULL)])
    dmg = 0.1 * p / (p + K)
    assert w.last_ledger.attacks == 1 and w.last_ledger.damage == pytest.approx(dmg)
    assert float(w.agent_recv_damage[b]) == pytest.approx(dmg) and float(w.agent_wear_rev[b]) > dmg
    w.think()
    assert np.asarray(w.obs)[b, row_of(w, b, a), L.kAgentHurtMe] == pytest.approx(dmg / L.kDamageNorm, rel=1e-5)
    worn = float(w.agent_wear_rev[b])
    finish(w, [(b, V.Maintain, None, FULL)])
    assert float(w.agent_wear_rev[b]) < worn
    assert float(w.agent_recv_damage[b]) == 0.0      # "last tick" only


def test_guard_weakens_strikes_while_it_holds_and_then_expires():
    w, (a, b) = make_world([(500.0, 0.02), (500.0, 0.04)], guard_ticks=3)
    g = float(w.agent_share[b]) * B
    p = float(w.agent_share[a]) * B
    finish(w, [(a, V.Take, b, FULL), (b, V.Guard, None, FULL)])      # guards the tick it is raised
    assert w.last_ledger.taken_energy == pytest.approx(100.0 * p / (p + g + K), rel=1e-6)
    assert w.last_ledger.guards == 1 and w.last_ledger.conflict_flops == pytest.approx(p + g)
    taken = []
    for _ in range(3):
        w.think()
        guard_seen = np.asarray(w.obs)[a, row_of(w, a, b), L.kAgentGuarding]
        finish(w, [(a, V.Take, b, FULL)])
        taken.append((guard_seen, w.last_ledger.taken_energy))
    assert [x for x, _ in taken] == [1.0, 1.0, 0.0]
    assert taken[2][1] > 2 * taken[1][1]


def test_thieves_split_a_poor_victim_equally_whatever_their_slots():
    w, (a, victim, b) = make_world([(500.0, 0.02), (40.0, 0.02), (500.0, 0.02)])
    held = float(w.agent_energy[victim])
    finish(w, [(a, V.Take, victim, FULL), (b, V.Take, victim, FULL)])
    assert w.last_ledger.taken_energy == pytest.approx(held)         # never more than it had
    assert float(w.agent_energy[a]) == pytest.approx(float(w.agent_energy[b]), rel=1e-12)
    assert not w.agent_alive[victim]                                 # robbed of everything


def test_mutual_robbery_is_symmetric():
    w, (a, b) = make_world([(500.0, 0.02), (500.0, 0.02)])
    finish(w, [(a, V.Take, b, FULL), (b, V.Take, a, FULL)])
    assert w.last_ledger.takes == 2
    assert float(w.agent_energy[a]) == pytest.approx(float(w.agent_energy[b]), rel=1e-12)


@pytest.mark.parametrize("victim_first", [True, False])
def test_a_victim_that_leaves_this_tick_escapes_whatever_its_slot(victim_first):
    w, ids = make_world([(500.0, 0.02), (500.0, 0.02)])
    victim, thief = ids if victim_first else ids[::-1]
    w.act_verb[victim] = int(V.Move.value)
    w.act_target[victim] = L.kNbr0
    finish(w, [(thief, V.Take, victim, FULL)])
    Ld = w.last_ledger
    assert w.agent_dest[victim] >= 0 and Ld.taken_energy == 0 and Ld.escaped == 1
    assert Ld.conflict_flops > 0                                     # the effort is wasted


def test_an_agent_without_spare_compute_cannot_strike_or_guard():
    w, (a, b) = make_world([(500.0, 0.02), (500.0, 0.02)])
    for x in (a, b):
        w.use_compute(x, 1e18)                                       # allocation used up
    finish(w, [(a, V.Take, b, FULL), (b, V.Guard, None, FULL)])
    assert w.last_ledger.invalid_actions == 2 and w.last_ledger.conflict_flops == 0


def make_env(conflict, seed=0, n=40, pool=False):
    p = _core.WorldParams()
    p.graph.seed = seed
    p.conflict.enabled = conflict
    env = SiliconEnv(p, EnvironmentFeed.scripted(lambda t: PLUGGED, InflowMapping()))
    w = env.world
    power = np.flatnonzero(np.asarray(w.is_power))
    brains = BrainPool(w, seed=seed) if pool else None
    for i in range(n):
        a = w.spawn_agent(int(power[i % 4]), 600.0, 1 / 50)          # crowded: they meet
        if pool:
            brains.add_agent(a, Genome(spec=BrainSpec(64, 0)))
        else:
            w.set_decision_cost(a, 118574.0)
    return env, brains


def test_a_violent_population_conserves_energy_and_shares():
    env, _ = make_env(True)
    w, pol = env.world, RandomPolicy(seed=2)
    env.step(pol)
    for _ in range(500):
        e0 = total_energy(w)
        env.step(pol)
        Ld = w.last_ledger
        assert total_energy(w) - e0 == pytest.approx(Ld.inflow - Ld.spilled - Ld.heat_shed, abs=1e-6)
        assert w.total_shares() == pytest.approx(1.0, rel=1e-12)
        assert np.min(w.agent_energy) >= 0 and np.max(w.agent_energy) <= w.params.body.store_max * (1 + 1e-12)
    T = w.total_ledger
    assert T.takes > 100 and T.attacks > 100 and T.guards > 100


# ---- the OFF condition ------------------------------------------------------------------

def test_conflict_is_off_by_default_and_then_strikes_are_impossible():
    assert not _core.WorldParams().conflict.enabled
    w, (a, b) = make_world([(500.0, 0.02), (500.0, 0.02)], conflict=False)
    finish(w, [(a, V.Take, b, FULL), (b, V.Guard, None, FULL)])
    Ld = w.last_ledger
    assert Ld.invalid_actions == 2 and Ld.conflict_flops == 0 and Ld.taken_energy == 0


@pytest.mark.parametrize("conflict", [False, True])
def test_brains_use_hostile_verbs_only_where_they_exist(conflict):
    def run():
        env, pool = make_env(conflict, seed=1, n=20, pool=True)
        for _ in range(60):
            env.step(pool)
        return env.world
    w = run()
    T = w.total_ledger
    assert (T.takes + T.attacks + T.guards > 0) == conflict
    assert w.state_hash() == run().state_hash()                      # deterministic


def test_masked_verbs_have_no_probability_and_sampler_agrees_with_ppo():
    n = 400
    gen = torch.Generator().manual_seed(0)
    packed = torch.randn((n, PACKED_WIDTH), generator=gen, dtype=torch.float64)
    packed[:, PACKED["verb"]][:, int(V.Take.value):] += 3.0          # brains that love violence
    mask = torch.ones((n, L.kEntities), dtype=torch.bool)
    conflict = torch.arange(n) % 2 == 0
    pair = torch.arange(n) % 3 == 0
    acts, logp, ent, _ = sample_actions_np(packed.numpy(), mask.numpy(), np.random.default_rng(0),
                                           pair.numpy(), conflict.numpy())
    hostile = acts["verb"] >= int(V.Take.value)
    assert not hostile[~conflict.numpy()].any() and hostile[conflict.numpy()].mean() > 0.5
    x = packed.clone().requires_grad_(True)
    o = {k: x[:, PACKED[k]] for k in ("verb", "item", "qty", "target")}
    lp, en = action_logp(o, mask, {k: torch.from_numpy(v) for k, v in acts.items()}, pair, conflict)
    np.testing.assert_allclose(lp.detach().numpy(), logp, atol=1e-6)
    np.testing.assert_allclose(en.detach().numpy(), ent, atol=1e-6)
    (lp.sum() + en.sum()).backward()
    assert torch.isfinite(x.grad).all()
    assert torch.all(x.grad[~conflict][:, int(V.Take.value):V.Count.value] == 0)


# ---- kin tags ---------------------------------------------------------------------------

def test_kin_tag_is_visible_and_inherited_with_the_weights():
    assert KIN_DIMS == L.kKinDims
    p = _core.WorldParams()
    w = _core.World(p)
    pool = BrainPool(w, seed=0)
    s = int(np.flatnonzero(np.asarray(w.is_power) == 0)[0])
    a, b = (w.spawn_agent(s, 900.0, 0.04) for _ in range(2))
    for x in (a, b):
        pool.add_agent(x, Genome(spec=BrainSpec(64, 0), repro_mode=1))
    ta, tb = pool.genome_of[a].kin_tag, pool.genome_of[b].kin_tag
    assert np.linalg.norm(ta - tb) > 0.5                              # founders look different
    w.think()
    ob = np.asarray(w.obs)
    np.testing.assert_array_equal(ob[a, L.kSelf, L.kSelfKin0:L.kSelfKin0 + KIN_DIMS], ta)
    np.testing.assert_array_equal(ob[a, row_of(w, a, b), L.kAgentKin0:L.kAgentKin0 + KIN_DIMS], tb)
    carriers = set()
    finish(w, [])
    for _ in range(30):                                               # children of the same pair
        w.think()
        w.act_verb[a], w.act_target[a], w.act_qty[a] = int(V.Reproduce.value), row_of(w, a, b), 1
        w.apply_actions(); w.tick()
        w.think()
        w.act_verb[b], w.act_target[b], w.act_qty[b] = int(V.Reproduce.value), row_of(w, b, a), 1
        w.apply_actions(); w.tick()
        if not w.births_last:
            break
        pool.sync()
        g = pool.genome_of[w.births_last[0][0]]
        parent_tag, other = (ta, tb) if g.founder == int(w.agent_id[a]) else (tb, ta)
        assert np.linalg.norm(g.kin_tag - parent_tag) < 0.3 < np.linalg.norm(g.kin_tag - other)
        carriers.add(g.founder)
    assert len(carriers) >= 1 and w.total_ledger.births >= 2


# ---- the learner ------------------------------------------------------------------------

class Brawler(BrainPool):
    """Samples as usual, then agent 0 attacks agent 1 (test only)."""
    def __call__(self, env, idx):
        super().__call__(env, idx)
        w = env.world
        if 0 in idx:
            env.verb[0], env.qty[0], env.target[0] = int(V.Attack.value), FULL, row_of(w, 0, 1)
        if 1 in idx:
            env.verb[1] = int(V.Noop.value)


def test_damage_is_a_body_signal_and_fighting_comes_before_learning():
    p = _core.WorldParams()
    p.conflict.enabled = True
    env = SiliconEnv(p, EnvironmentFeed.scripted(lambda t: PLUGGED, InflowMapping()))
    w = env.world
    pool = Brawler(w, seed=0)
    s = int(np.flatnonzero(np.asarray(w.is_power))[0])
    for _ in range(2):
        a = w.spawn_agent(s, 600.0, 0.02)
        pool.add_agent(a, Genome(spec=BrainSpec(64, 0), reward_w=[0, 0, 0, 0, 0, -1.0]))
    lrn = Learner(env, pool, PPOConfig(steps=8, epochs=1, piece=4, round_ticks=4))
    lrn.budget.start(np.array([0]), np.array([1e12]))                 # wants all spare compute
    lrn.step()
    dmg = float(w.agent_recv_damage[1])
    assert dmg > 0                                                    # the attack still got compute
    assert lrn.rollout.acc_r[1] == pytest.approx(-dmg / L.kDamageNorm * lrn.reward_scale)
    assert lrn.rollout.acc_r[0] == 0.0
