"""Step 7: observation buffers, batched actions, simultaneous resolution."""

import numpy as np
import pytest

from silsoc import _core
from silsoc.analysis.baselines import ForagerPolicy, RandomPolicy
from silsoc.env import SiliconEnv
from silsoc.sensors import EnvironmentFeed, InflowMapping, SensorReading

L = _core.obs_layout
V = L.Verb
PLUGGED = SensorReading(ac_online=1, battery_pct=100.0, battery_saver=0, power_mode=4, gpu_temp_c=45.0)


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


def nbrs(w, s):
    g = w.graph
    return list(g.nbr[g.offsets[s]:g.offsets[s + 1]])


def act(w, a, verb, target=0, qty=3, item=0):
    w.act_verb[a] = int(verb.value)
    w.act_target[a] = target
    w.act_qty[a] = qty
    w.act_item[a] = item


# ---- observation layout and content -----------------------------------------------

def test_buffer_shapes_and_layout_constants():
    w = make_world()
    assert np.asarray(w.obs).shape == (500, L.kEntities, L.kFeatures) == (500, 16, 32)
    assert np.asarray(w.obs_mask).shape == (500, 16)
    assert L.kNbr0 + L.kMaxNbr == L.kAgent0 and L.kAgent0 + L.kMaxAgents == L.kEntities
    assert np.asarray(w.act_verb).dtype == np.int32 and np.asarray(w.act_verb).flags.writeable
    assert not np.asarray(w.obs).flags.writeable


def test_observation_content_for_lone_agent():
    w = make_world()
    s = power_site(w)
    a = w.spawn_agent(s, 500.0, 0.02)
    w.think()
    o, m = np.asarray(w.obs)[a], np.asarray(w.obs_mask)[a]
    deg = w.graph.degree(s)
    assert m[L.kSelf] == 1 and m[L.kHost] == 1
    assert m[L.kNbr0:L.kNbr0 + L.kMaxNbr].sum() == deg
    assert m[L.kAgent0:].sum() == 0
    assert o[L.kSelf, L.kTypeSelf] == 1 and o[L.kHost, L.kTypeHost] == 1
    assert o[L.kSelf, L.kSelfEnergy] == pytest.approx(0.5)
    assert o[L.kSelf, L.kSelfShare] == pytest.approx(1.0)
    assert o[L.kHost, L.kHostIsPower] == 1
    assert o[L.kHost, L.kHostEnergy] == pytest.approx(w.energy[s] / L.kHostEnergyNorm, rel=1e-6)
    assert np.asarray(w.obs_ids)[a, L.kSelf] == w.agent_id[a]


def test_masked_rows_are_exactly_zero():
    w = make_world()
    for s in range(0, 40, 3):
        w.spawn_agent(s, 400.0, 0.01)
    w.think()
    o, m = np.asarray(w.obs), np.asarray(w.obs_mask)
    assert np.all(o[m == 0] == 0.0)
    assert np.all(np.asarray(w.obs_ids)[m == 0] == 0)


def test_others_energy_and_share_are_private():
    w = make_world()
    s = power_site(w)
    a = w.spawn_agent(s, 900.0, 0.05)
    b = w.spawn_agent(s, 10.0, 0.001)
    w.think()
    row = np.asarray(w.obs)[b, L.kAgent0]
    assert row[L.kTypeAgent] == 1
    # only type, age, wear, migrating and gift columns may be non-zero
    visible = {L.kTypeAgent, L.kAgentAge, L.kAgentWear, L.kAgentMigrating,
               L.kAgentGaveEnergy, L.kAgentGaveShare}
    for col in range(L.kFeatures):
        if col not in visible:
            assert row[col] == 0.0


def test_crowded_host_shows_random_8_deterministically():
    def run():
        w = make_world(seed=3)
        s = power_site(w)
        agents = [w.spawn_agent(s, 400.0, 0.01) for _ in range(12)]
        w.think()
        return w, agents
    w1, ag = run()
    w2, _ = run()
    ids1 = np.asarray(w1.obs_ids)[ag][:, L.kAgent0:]
    np.testing.assert_array_equal(ids1, np.asarray(w2.obs_ids)[ag][:, L.kAgent0:])
    for i, a in enumerate(ag):
        seen = ids1[i]
        assert (seen > 0).sum() == 8
        assert w1.agent_id[a] not in seen
        assert len(set(seen)) == 8


def test_slow_thinker_acts_on_its_snapshot():
    w = make_world()
    s = power_site(w)
    a = w.spawn_agent(s, 500.0, 1 / 50)
    w.set_decision_cost(a, 3.4e6)  # decides at ticks 3, 7, ...
    w.think()
    snap = np.asarray(w.obs)[a].copy()
    w.apply_actions(); w.tick()
    w.harvest(s, 1e9)  # empty the host behind the agent's back
    for _ in range(2):
        w.think()
        np.testing.assert_array_equal(np.asarray(w.obs)[a], snap)  # still the old view
        w.apply_actions(); w.tick()
    w.think()  # tick 3: decision completes, still on the snapshot
    assert w.agent_decided[a] == 1
    np.testing.assert_array_equal(np.asarray(w.obs)[a], snap)
    w.apply_actions(); w.tick()
    w.think()  # tick 4: a new decision begins -> fresh observation
    assert np.asarray(w.obs)[a, L.kHost, L.kHostEnergy] < snap[L.kHost, L.kHostEnergy]


# ---- each verb ---------------------------------------------------------------

def test_harvest_action():
    w = make_world()
    s = power_site(w)
    a = w.spawn_agent(s, 100.0, 0.02)
    w.think()
    act(w, a, V.Harvest, qty=1)  # 25% of store space = 225
    w.apply_actions(); w.tick()
    assert w.last_ledger.harvested == pytest.approx(225.0)
    assert w.last_ledger.actions == 1


def test_contested_harvest_is_split_fairly_not_by_slot_order():
    w = make_world()
    s = power_site(w)
    a = w.spawn_agent(s, 1.0, 0.01)
    b = w.spawn_agent(s, 1.0, 0.01)
    w.think()
    w.harvest(s, float(w.energy[s]) - 100.0)  # leave only 100 at the host
    act(w, a, V.Harvest, qty=3)               # both ask for ~999
    act(w, b, V.Harvest, qty=3)
    w.apply_actions(); w.tick()
    # energy now = 1 + harvested - drain paid this tick
    got_a = float(w.agent_energy[a]) + float(w.agent_last_drain[a]) - 1.0
    got_b = float(w.agent_energy[b]) + float(w.agent_last_drain[b]) - 1.0
    assert got_a == pytest.approx(50.0, rel=1e-9)
    assert got_b == pytest.approx(50.0, rel=1e-9)  # slot 0 no longer wins


def test_move_action_targets_the_observed_neighbour():
    w = make_world()
    s = power_site(w)
    a = w.spawn_agent(s, 500.0, 0.02)
    w.think()
    act(w, a, V.Move, target=L.kNbr0 + 1)
    w.apply_actions()
    assert w.agent_dest[a] == nbrs(w, s)[1]


def test_give_energy_and_its_visibility_to_the_receiver():
    w = make_world()
    s = non_power_site(w)
    a = w.spawn_agent(s, 800.0, 0.02)
    b = w.spawn_agent(s, 100.0, 0.02)
    w.think()
    row_of_b = L.kAgent0 + list(np.asarray(w.obs_ids)[a, L.kAgent0:]).index(w.agent_id[b])
    act(w, a, V.Give, target=row_of_b, qty=2, item=0)  # half of 800
    w.apply_actions()
    before = float(w.agent_energy[a] + w.agent_energy[b])
    w.tick()
    L1 = w.last_ledger
    assert L1.given_energy == pytest.approx(400.0)
    assert float(w.agent_energy[a] + w.agent_energy[b]) == pytest.approx(before - L1.drained)
    w.think()
    ob = np.asarray(w.obs)[b]
    assert ob[L.kSelf, L.kSelfRecvEnergy] == pytest.approx(400.0 / L.kGiftNorm, rel=1e-6)
    row_of_a = L.kAgent0 + list(np.asarray(w.obs_ids)[b, L.kAgent0:]).index(w.agent_id[a])
    assert ob[row_of_a, L.kAgentGaveEnergy] == pytest.approx(400.0 / L.kGiftNorm, rel=1e-6)


def test_give_share_moves_ownership():
    w = make_world()
    s = non_power_site(w)
    a = w.spawn_agent(s, 500.0, 0.04)
    b = w.spawn_agent(s, 500.0, 0.0)
    w.think()
    act(w, a, V.Give, target=L.kAgent0, qty=1, item=1)  # 25% of 0.04
    w.apply_actions(); w.tick()
    assert w.last_ledger.given_share == pytest.approx(0.01)
    assert w.total_shares() == pytest.approx(1.0, rel=1e-12)
    assert float(w.agent_share[b]) == pytest.approx(0.01, rel=1e-6)


def test_gift_to_full_receiver_only_moves_what_fits():
    w = make_world()
    s = non_power_site(w)
    a = w.spawn_agent(s, 800.0, 0.02)
    b = w.spawn_agent(s, 990.0, 0.02)
    w.think()
    act(w, a, V.Give, target=L.kAgent0, qty=3, item=0)
    w.apply_actions(); w.tick()
    assert w.last_ledger.given_energy == pytest.approx(10.0)  # b had 10 space


def test_stale_or_bad_targets_are_invalid_and_harmless():
    w = make_world()
    s = power_site(w)
    a = w.spawn_agent(s, 500.0, 0.02)
    b = w.spawn_agent(s, 500.0, 0.02)
    w.think()
    w.start_move(b, nbrs(w, s)[0])  # b leaves after a's snapshot
    act(w, a, V.Give, target=L.kAgent0, qty=3, item=0)
    w.apply_actions(); w.tick()
    assert w.last_ledger.invalid_actions == 1 and w.last_ledger.given_energy == 0
    w.think()
    act(w, a, V.Move, target=L.kAgent0)       # an agent row is not a host
    w.apply_actions(); w.tick()
    w.think()
    act(w, a, V.Harvest, qty=7)               # qty out of range
    w.apply_actions(); w.tick()
    assert w.total_ledger.invalid_actions == 3


def test_maintain_reduces_reversible_wear_and_makes_heat():
    w = make_world()
    s = power_site(w)
    a = w.spawn_agent(s, 900.0, 0.02)
    for _ in range(200):
        w.agent_harvest(a, 100.0)
        w.tick()
    wear0 = float(w.agent_wear_rev[a])
    w.think()
    act(w, a, V.Maintain, qty=3)
    w.apply_actions()
    assert float(w.agent_wear_rev[a]) == pytest.approx(max(0.0, wear0 - 10 * 1e-3), abs=1e-12)
    w.tick()
    assert w.last_ledger.maintain_energy == pytest.approx(min(10.0, wear0 / 1e-3))


def test_reclaim_action():
    w = make_world()
    s = non_power_site(w)
    a = w.spawn_agent(s, 500.0, 0.01)
    w.tick()
    w.think()
    act(w, a, V.Reclaim, qty=3)
    w.apply_actions(); w.tick()
    assert w.last_ledger.share_reclaimed == pytest.approx(w.params.compute.reclaim_rate)


def test_undecided_agents_do_nothing_and_buffers_reset():
    w = make_world()
    s = power_site(w)
    a = w.spawn_agent(s, 100.0, 1 / 50)
    w.set_decision_cost(a, 3.4e6)  # not decided on tick 0
    w.think()
    act(w, a, V.Harvest, qty=3)
    w.apply_actions()
    assert np.asarray(w.act_verb)[a] == 0  # reset after apply
    w.tick()
    assert w.last_ledger.harvested == 0 and w.last_ledger.actions == 0


def test_protocol_errors():
    w = make_world()
    with pytest.raises(RuntimeError):
        w.apply_actions()  # before think()
    w.think()
    w.apply_actions()
    with pytest.raises(RuntimeError):
        w.apply_actions()  # twice


# ---- full loop with the baselines -----------------------------------------------------

def make_env(seed, n=50, birth_cost=50.0):
    p = _core.WorldParams()
    p.birth_cost = birth_cost
    p.graph.seed = seed
    env = SiliconEnv(p, EnvironmentFeed.scripted(lambda t: PLUGGED, InflowMapping()))
    rng = np.random.default_rng(seed)
    for s in rng.integers(0, env.world.graph.n_sites, size=n):
        a = env.world.spawn_agent(int(s), 600.0, 1 / n)
        env.world.set_decision_cost(a, float(rng.choice([0.08e6, 0.25e6, 0.9e6, 3.4e6])))
    return env


def test_random_population_full_loop_conserves_everything():
    env = make_env(seed=31)
    w = env.world
    policy = RandomPolicy(seed=1)
    env.step(policy)  # genesis tick: closes the endowment (already in agents' stores)
    for t in range(1500):
        e0 = float(np.sum(w.energy) + np.sum(w.agent_energy) + np.sum(w.heat))
        env.step(policy)
        Ld = w.last_ledger
        e1 = float(np.sum(w.energy) + np.sum(w.agent_energy) + np.sum(w.heat))
        assert e1 - e0 == pytest.approx(Ld.inflow + Ld.endowed - Ld.spilled - Ld.heat_shed, abs=1e-6)
        assert w.total_shares() == pytest.approx(1.0, rel=1e-12)
        assert Ld.flops <= w.params.compute.budget_flops * (1 + 1e-12)
        if t % 100 == 0:
            m = np.asarray(w.obs_mask)
            assert np.all(np.asarray(w.obs)[m == 0] == 0.0)
    T = w.total_ledger
    assert T.actions > 0 and T.given_energy > 0 and T.maintain_energy > 0


def test_full_loop_is_deterministic():
    hashes = []
    for _ in range(2):
        env = make_env(seed=5)
        policy = RandomPolicy(seed=9)
        for _ in range(400):
            env.step(policy)
        hashes.append(env.world.state_hash())
    assert hashes[0] == hashes[1]


def test_views_stay_valid_across_ticks():
    env = make_env(seed=2)
    v = env.verb
    for _ in range(5):
        env.step(RandomPolicy(seed=0))
    assert np.shares_memory(np.asarray(v), np.asarray(env.world.act_verb))


def test_scripted_forager_outlives_random():
    # Plumbing check, not an intelligence claim: if actions do what they say, a
    # three-line "go to power and harvest" rule must beat random behaviour.
    alive = {}
    for name, policy in (("random", RandomPolicy(seed=3)), ("forager", ForagerPolicy(seed=3))):
        env = make_env(seed=17, birth_cost=1e9)   # survival only: nobody can afford a birth
        for _ in range(2000):
            env.step(policy)
        alive[name] = env.world.n_alive
    assert alive["forager"] > alive["random"] + 10, alive
