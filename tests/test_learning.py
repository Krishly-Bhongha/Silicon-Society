"""Step 9: recurrent PPO paid from compute shares."""

import numpy as np
import pytest
import torch
from torch.utils.flop_counter import FlopCounterMode

from silsoc import _core
from silsoc.brains import BrainPool, BrainSpec, decision_flops
from silsoc.brains.batched import (BrainBucket, forward, forward_sequence, init_params,
                                   conflict_of, pack_outputs, pair_mode_of, sample_actions_np)
from silsoc.brains.flops import train_matmul_flops, update_flops
from silsoc.env import SiliconEnv
from silsoc.genome import GEN0_REWARD, Genome, REWARD_SIGNALS
from silsoc.learning import Learner, LearningBudget, PPOConfig, RolloutBuffer, gae, ppo_update
from silsoc.sensors import EnvironmentFeed, InflowMapping, SensorReading

L = _core.obs_layout
V = L.Verb
E, F = L.kEntities, L.kFeatures
PLUGGED = SensorReading(ac_online=1, battery_pct=100.0, battery_saver=0, power_mode=4, gpu_temp_c=45.0)


def stacked(spec, seeds):
    ps = [init_params(spec, s) for s in seeds]
    return {k: torch.stack([p[k] for p in ps]) for k in ps[0]}


def rand_seq(n, T, spec, seed=0):
    g = torch.Generator().manual_seed(seed)
    obs = torch.rand((n, T, E, F), generator=g)
    mask = torch.rand((n, T, E), generator=g) > 0.3
    mask[:, :, L.kSelf] = True
    obs[~mask] = 0
    h0 = torch.rand((n, spec.hidden), generator=g) - 0.5
    return obs, mask, h0


# ---- genome and calibration ----------------------------------------------------------

def test_generation0_reward_genome():
    assert REWARD_SIGNALS == ("alive", "child", "energy", "wear", "heat", "damage")
    np.testing.assert_allclose(GEN0_REWARD, [1, 1000, 0, 0, 0, 0])
    with pytest.raises(ValueError):
        Genome(reward_w=np.zeros(3))


def test_default_budget_lets_the_average_default_brain_learn_every_chunk():
    p = _core.WorldParams()
    w = _core.World(p)
    a = w.spawn_agent(0, 500.0, 1 / 50)
    assert w.e_full(a) == pytest.approx(2.8)              # step-4 energy calibration kept
    s = BrainSpec(128, 0)
    need = decision_flops(s) + update_flops(s, 128, 4, 16) / 128
    assert need <= w.allocation_flops(a) < 1.05 * need     # "just affords"
    big = BrainSpec(512, 0)
    assert decision_flops(big) + update_flops(big, 128, 4, 16) / 128 > 5 * w.allocation_flops(a)


# ---- training FLOPs and the sequence forward -----------------------------------------

@pytest.mark.parametrize("spec", [BrainSpec(64, 0), BrainSpec(128, 2), BrainSpec(256, 1)],
                         ids=lambda s: f"H{s.hidden}d{s.depth}")
def test_training_matmul_flops_match_pytorch_counter(spec):
    T = 5
    P = {k: v.requires_grad_(True) for k, v in stacked(spec, [1]).items()}
    obs, mask, h0 = rand_seq(1, T, spec)
    with FlopCounterMode(display=False) as fc:
        o, _ = forward_sequence(spec, P, obs, mask, h0)
        loss = o["value"].sum() + o["verb"].sum() + o["target"][mask].sum()
        torch.autograd.grad(loss, list(P.values()))
    assert fc.get_total_flops() == train_matmul_flops(spec, T)


def test_sequence_forward_equals_step_by_step_forward_with_resets():
    spec = BrainSpec(128, 1)
    n, T = 3, 6
    P = stacked(spec, [7, 8, 9])
    obs, mask, h0 = rand_seq(n, T, spec, seed=2)
    done = torch.zeros((n, T))
    done[1, 2] = 1.0                    # agent 1's state resets after step 2
    o_seq, h_seq = forward_sequence(spec, P, obs, mask, h0, done)
    h = h0
    for t in range(T):
        if t > 0:
            h = h * (1 - done[:, t - 1, None])
        o, h = forward(spec, P, obs[:, t], mask[:, t], h)
        for k in ("verb", "value", "target"):
            torch.testing.assert_close(o_seq[k][:, t], o[k], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(h_seq, h, rtol=1e-5, atol=1e-5)


def test_update_cost_grows_with_brain_and_is_mostly_matmuls():
    costs = [update_flops(BrainSpec(h, 0), 128, 4) for h in (64, 128, 256, 512)]
    assert costs == sorted(costs)
    s = BrainSpec(128, 0)
    assert 4 * train_matmul_flops(s, 128) / update_flops(s, 128, 4) > 0.97


# ---- GAE -----------------------------------------------------------------------------------

def test_gae_semi_mdp_matches_naive_loop():
    rng = np.random.default_rng(0)
    n, T, lam = 2, 7, 0.9
    rew, val = rng.random((n, T)), rng.random((n, T))
    disc = 0.99 ** rng.integers(1, 4, size=(n, T))       # steps spanning 1-3 ticks
    boot = rng.random(n)
    adv, ret = gae(*(torch.tensor(x) for x in (rew, disc, val, boot)), lam)
    for i in range(n):
        A, nxt = 0.0, boot[i]
        for t in reversed(range(T)):
            delta = rew[i, t] + disc[i, t] * nxt - val[i, t]
            A = delta + disc[i, t] * lam * A
            assert adv[i, t].item() == pytest.approx(A)
            nxt = val[i, t]
    torch.testing.assert_close(ret, adv + torch.tensor(val))


# ---- the PPO update --------------------------------------------------------------------------

def synthetic_batch(spec, P, n, T, seed, reward_fn):
    """Roll the brains over random observations, sample actions like the pool does,
    and reward them with reward_fn(actions) (a bandit, test only)."""
    obs, mask, h0 = rand_seq(n, T, spec, seed)
    with torch.no_grad():
        o, _ = forward_sequence(spec, P, obs, mask, h0)
    flat = {k: v.reshape(n * T, *v.shape[2:]) for k, v in o.items()}
    acts, logp, _, value = sample_actions_np(pack_outputs(flat).numpy(), mask.reshape(n * T, E).numpy(),
                                             np.random.default_rng(seed),
                                             pair_mode_of(obs).reshape(n * T).numpy(), conflict_of(obs).reshape(n * T).numpy())
    b = {k: torch.from_numpy(v.reshape(n, T)) for k, v in acts.items()}
    b.update(obs=obs, mask=mask.to(torch.uint8),
             logp=torch.from_numpy(logp.reshape(n, T)), value=torch.from_numpy(value.reshape(n, T)),
             rew=torch.from_numpy(reward_fn(acts).reshape(n, T).astype(np.float32)),
             disc=torch.full((n, T), 0.99), boot=torch.zeros(n), hs=h0[:, None, :])
    return b


def adam_zeros(P, n, lr):
    z = {k: torch.zeros_like(v) for k, v in P.items()}
    return z, {k: torch.zeros_like(v) for k, v in P.items()}, torch.zeros(n), torch.full((n,), lr)


def test_each_agents_update_is_independent_of_the_batch():
    spec, n, T = BrainSpec(64, 0), 3, 8
    cfg = PPOConfig(steps=T, epochs=2, piece=T)
    P = stacked(spec, [1, 2, 3])
    batch = synthetic_batch(spec, P, n, T, 0, lambda a: (a["verb"] == 1).astype(float))
    together = ppo_update(spec, P, *adam_zeros(P, n, 1e-3), batch, cfg)
    for i in range(n):
        Pi = {k: v[i:i + 1] for k, v in P.items()}
        bi = {k: v[i:i + 1] for k, v in batch.items()}
        alone = ppo_update(spec, Pi, *adam_zeros(Pi, 1, 1e-3), bi, cfg)
        for k in P:
            torch.testing.assert_close(together["P"][k][i:i + 1], alone["P"][k], rtol=1e-5, atol=1e-6)


def test_ppo_learns_a_bandit():
    # Reward 1 for choosing Harvest, else 0. A working PPO must make Harvest likely.
    spec, n, T = BrainSpec(64, 0), 8, 32
    cfg = PPOConfig(steps=T, epochs=4, ent_coef=0.0, piece=T)
    P = stacked(spec, list(range(11, 11 + n)))
    m, v, t, lr = adam_zeros(P, n, 1e-3)   # 3e-3 learns faster but single agents collapse
    reward = lambda a: (a["verb"] == int(V.Harvest.value)).astype(float)  # noqa: E731
    fracs = []
    for it in range(50):
        batch = synthetic_batch(spec, P, n, T, it, reward)
        fracs.append(batch["rew"].reshape(n, T).mean(1).numpy())
        out = ppo_update(spec, P, m, v, t, lr, batch, cfg)
        P, m, v, t = out["P"], out["adam_m"], out["adam_v"], out["adam_t"]
        if it == 0:   # epoch-0 ratios start at 1: stored log-probs agree with re-evaluation
            assert out["approx_kl"].abs().max().item() < 0.05
    # The median brain, averaged over the last 10 iterations: with all rewards ~1, per-agent
    # advantage normalisation lets single brains collapse and recover (measured).
    assert np.mean(fracs[0]) < 0.3 and np.median(np.mean(fracs[-10:], axis=0)) > 0.8


# ---- rollouts ------------------------------------------------------------------------------

def test_rollout_chunks_bootstrap_stored_states_and_double_buffer():
    T, piece, gamma = 4, 2, 0.5
    ro = RolloutBuffer(4, T, gamma, piece)
    a = np.array([2])
    zeros = lambda: (np.zeros((1, E, F), np.float32), np.ones((1, E), np.uint8))  # noqa: E731
    acts = {k: np.array([1]) for k in ("verb", "target", "item", "qty")}
    h = np.full((1, 512), 7.0, np.float32)
    completed = []
    for step in range(2 * T + 1):
        o, mk = zeros()
        done = ro.record(a, o, mk, acts, np.array([-1.0]), np.array([float(step)]), h + step)
        completed.append(len(done))
        for _ in range(2):            # two ticks between decisions, reward 1 each
            ro.accrue(a, np.array([1.0]))
    assert completed == [0, 0, 0, 0, 1, 0, 0, 0, 1]
    # second completed chunk (steps 4..7) sits in buffer 1, bootstrap = value at step 8
    j = ro.job[2]
    assert j == 1 and ro.boot[2, j] == 8.0
    np.testing.assert_allclose(ro.rew[2, j], 1 + gamma)          # 1 + 0.5 per step
    np.testing.assert_allclose(ro.disc[2, j], gamma ** 2)
    np.testing.assert_allclose(ro.hs[2, j, :, 0], [7 + 4, 7 + 6])  # states before steps 4, 6
    np.testing.assert_allclose(ro.value[2, j], [4, 5, 6, 7])
    b = ro.batch([2], hidden=64)
    assert b["obs"].shape == (1, T, E, F) and b["hs"].shape == (1, T // piece, 64)
    ro.reset(a)
    assert ro.job[2] == -1 and ro.ptr[2] == 0


def test_pieces_from_true_stored_states_equal_the_whole_sequence():
    # Stored-state training is exact when the stored states are current (first epoch).
    spec, n, T, pc = BrainSpec(128, 1), 2, 8, 2
    P = stacked(spec, [3, 4])
    obs, mask, h0 = rand_seq(n, T, spec, seed=5)
    o_all, _ = forward_sequence(spec, P, obs, mask, h0)
    hs, h = [], h0
    for t in range(T):
        if t % pc == 0:
            hs.append(h)
        _, h = forward(spec, P, obs[:, t], mask[:, t], h)
    hs = torch.stack(hs, 1)                                     # [n, T/pc, H]
    o_p, _ = forward_sequence(spec, P, obs, mask, hs)            # pieces as rows, shared weights
    for k in ("verb", "value", "target"):
        torch.testing.assert_close(o_p[k], o_all[k], rtol=1e-5, atol=1e-5)


def test_training_flops_with_pieces_match_pytorch_counter():
    spec, T, pc = BrainSpec(128, 0), 8, 2
    P = {k: v.requires_grad_(True) for k, v in stacked(spec, [1]).items()}
    obs, mask, _ = rand_seq(1, T, spec)
    hs = torch.rand((1, T // pc, spec.hidden))
    with FlopCounterMode(display=False) as fc:
        o, _ = forward_sequence(spec, P, obs, mask, hs)
        loss = o["value"].sum() + o["verb"].sum() + o["target"][mask].sum()
        torch.autograd.grad(loss, list(P.values()))
    assert fc.get_total_flops() == train_matmul_flops(spec, T, pc)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_update_graph_matches_eager_update_with_padding():
    from silsoc.brains.batched import _param_shapes
    from silsoc.learning.ppo import UpdateGraph, dummy_batch
    spec, n, T = BrainSpec(64, 0), 3, 16
    cfg = PPOConfig(steps=T, epochs=2, piece=4)
    dev = torch.device("cuda")
    torch.manual_seed(0)
    P = stacked(spec, [21, 22, 23])
    batch = synthetic_batch(spec, P, n, T, 9, lambda a: (a["verb"] == 1).astype(float))
    batch["hs"] = torch.rand((n, T // 4, spec.hidden)) - 0.5
    m, v, t, lr = adam_zeros(P, n, 1e-3)
    eager = ppo_update(spec, P, m, v, t, lr, batch, cfg)
    g = UpdateGraph(spec, 4, cfg, _param_shapes(spec), dev)      # padded to 4 rows
    pad = lambda x: torch.cat([x, x.new_zeros((1, *x.shape[1:]))]).to(dev)  # noqa: E731
    dummy = dummy_batch(spec, 1, cfg, dev)
    gb = {k: torch.cat([x.to(dev), dummy[k]]) for k, x in batch.items()}
    out = g.run({k: pad(x) for k, x in P.items()}, {k: pad(x) for k, x in m.items()},
                {k: pad(x) for k, x in v.items()}, pad(t), pad(lr), gb)
    # Same device, same padding: the recording must be bit-identical to the plain update.
    # Against the CPU only close: Adam divides by the gradient's size, which magnifies
    # rounding differences between devices where a gradient is nearly zero.
    plain = ppo_update(spec, {k: pad(x) for k, x in P.items()}, {k: pad(x) for k, x in m.items()},
                       {k: pad(x) for k, x in v.items()}, pad(t), pad(lr), gb, cfg)
    for k in P:
        assert torch.equal(out["P"][k][:n], plain["P"][k][:n]), k
        torch.testing.assert_close(out["P"][k][:n].cpu(), eager["P"][k], rtol=1e-4, atol=1e-5)
    g.run({k: pad(x) for k, x in P.items()}, {k: pad(x) for k, x in m.items()},  # replays repeat
          {k: pad(x) for k, x in v.items()}, pad(t), pad(lr), gb)
    torch.testing.assert_close(out["P"]["head_w"][:n].cpu(), eager["P"]["head_w"], rtol=1e-4, atol=1e-5)


# ---- the budget gate -------------------------------------------------------------------------

def gate_world():
    p = _core.WorldParams()
    w = _core.World(p)
    a = w.spawn_agent(int(np.flatnonzero(np.asarray(w.is_power))[0]), 1000.0, 1 / 50)
    w.set_decision_cost(a, 1e6)
    return w, a


def test_updates_are_paid_only_from_leftover_allocation():
    w, a = gate_world()
    bud = LearningBudget(w.params.max_agents)
    alloc = w.allocation_flops(a)
    cost = 3.5 * alloc
    bud.start(np.array([a]), np.array([cost]))
    ready_at = None
    for t in range(10):
        w.think()
        owed = bud.cost[a] - bud.paid[a] if bud.pending[a] else 0.0
        ready = bud.pay(w)
        used = float(w.agent_flops_used[a])
        now = w.allocation_flops(a)       # shrinks a little each tick: wear -> salvage
        assert used <= now * (1 + 1e-12)                            # never above allocation
        # decision first, then every spare FLOP goes to the pending update, no more
        assert used == pytest.approx(1e6 + min(now - 1e6, owed), rel=1e-12)
        if len(ready) and ready_at is None:
            ready_at = t
            bud.reset(ready)
        w.tick()
    spare = alloc - 1e6
    assert ready_at == int(np.ceil(cost / spare)) - 1
    assert w.total_ledger.flops == pytest.approx(10 * 1e6 + cost, rel=1e-9)


def test_replacing_an_unpaid_job_keeps_its_progress_and_a_paid_one_stays_paid():
    bud = LearningBudget(4)
    bud.start(np.array([1]), np.array([100.0]))
    bud.paid[1] = 40.0
    bud.start(np.array([1]), np.array([100.0]))
    assert bud.paid[1] == 40.0 and bud.pending[1]
    bud.pending[1], bud.waiting[1], bud.paid[1] = False, True, 100.0   # paid, waiting for round
    bud.start(np.array([1]), np.array([100.0]))                       # newer chunk arrives
    assert bud.waiting[1] and not bud.pending[1] and bud.paid[1] == 100.0


def test_payment_pauses_while_migrating():
    w, a = gate_world()
    bud = LearningBudget(w.params.max_agents)
    bud.start(np.array([a]), np.array([1e12]))
    s = int(w.agent_site[a])
    nb = w.graph.nbr[w.graph.offsets[s]]
    w.think()
    w.start_move(a, int(nb))
    bud.pay(w)
    assert bud.paid[a] == 0.0


# ---- the learner in the world -----------------------------------------------------------------

def make_learner(seed=0, n=12, steps=8, epochs=1, genome_w=None, device="cpu"):
    p = _core.WorldParams()
    p.graph.seed = seed
    env = SiliconEnv(p, EnvironmentFeed.scripted(lambda t: PLUGGED, InflowMapping()))
    pool = BrainPool(env.world, device=device, seed=seed)
    power = np.flatnonzero(np.asarray(env.world.is_power))
    for i in range(n):
        a = env.world.spawn_agent(int(power[i % len(power)]), 600.0, 1 / 50)
        g = Genome(spec=BrainSpec(64, 0)) if genome_w is None else Genome(spec=BrainSpec(64, 0), reward_w=genome_w)
        pool.add_agent(a, g)
    cfg = PPOConfig(steps=steps, epochs=epochs, piece=4, round_ticks=4)
    return Learner(env, pool, cfg), env, pool


def test_learner_pays_updates_and_changes_only_updated_brains():
    lrn, env, pool = make_learner()
    b = pool.buckets[BrainSpec(64, 0)]
    w = env.world
    # Track the founders by world id (the population changes: random policies reproduce).
    before = {int(w.agent_id[a]): (a, b.P["head_w"][b.agents.index(a)].clone()) for a in b.agents}
    for _ in range(40):
        lrn.step()
    assert lrn.budget.updates > 0
    assert lrn.budget.total_paid > 0
    ledger = w.total_ledger
    assert ledger.flops >= lrn.budget.total_paid             # learning FLOPs went through the world
    changed, updated = [], []
    for wid, (a, h0) in before.items():
        if not w.agent_alive[a] or int(w.agent_id[a]) != wid:
            continue
        r = b.agents.index(a)
        changed.append(bool((b.P["head_w"][r] != h0).any()))
        updated.append(bool(b.adam_t[r] > 0))
    assert any(changed)
    assert changed == updated                                # only agents that updated moved
    assert env.world.total_shares() == pytest.approx(1.0, rel=1e-12)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_update_graphs_stay_within_their_memory_allowance():
    lrn, env, pool = make_learner(device="cuda")
    dev = torch.device("cuda")
    g1 = lrn._graph(BrainSpec(64, 0), 1, dev)
    one = lrn.graph_memory
    assert one > 0                                     # footprint is measured
    lrn.graph_memory_budget = int(1.5 * one)           # room for ~1 graph
    lrn._rounds += 1
    lrn._graph(BrainSpec(64, 0), 4, dev)               # needs more: the older graph goes
    assert lrn.graph_evictions >= 1
    assert (BrainSpec(64, 0), 1) not in lrn._graphs and len(lrn._graphs) == 1
    del g1


def test_updates_run_only_in_rounds():
    lrn, env, pool = make_learner()
    applied_at = []
    for _ in range(40):
        t = env.world.tick_count
        n0 = lrn.budget.updates
        lrn.step()
        if lrn.budget.updates > n0:
            applied_at.append(t)
    assert applied_at and all(t % lrn.cfg.round_ticks == 0 for t in applied_at)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs CUDA"))])
def test_learning_run_is_deterministic(device):
    results = []
    for _ in range(2):
        lrn, env, pool = make_learner(seed=3, device=device)
        for _ in range(40):
            lrn.step()
        b = pool.buckets[BrainSpec(64, 0)]
        results.append((env.world.state_hash(), b.P["gru_wh"][: b.n].clone()))
    assert results[0][0] == results[1][0]
    assert torch.equal(results[0][1], results[1][1])
