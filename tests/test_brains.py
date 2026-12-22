"""Step 8: batched per-agent brains, analytic FLOPs, masking, sampling, integration."""

import numpy as np
import pytest
import torch
from torch.utils.flop_counter import FlopCounterMode

from silsoc import _core
from silsoc.brains import BrainPool, BrainSpec, configure_torch, decision_flops, param_count
from silsoc.brains.batched import (PACKED, BrainBucket, _param_shapes, action_logp, forward,
                                   init_params, pack_outputs, sample_actions_np, target_rows_for)
from silsoc.brains.flops import HIDDEN_SIZES, matmul_flops
from silsoc.env import SiliconEnv
from silsoc.sensors import EnvironmentFeed, InflowMapping, SensorReading

L = _core.obs_layout
V = L.Verb
configure_torch(threads=2, deterministic=True)
SPECS = [BrainSpec(h, d) for h in HIDDEN_SIZES for d in (0, 2)]


def rand_inputs(n, spec, seed=0):
    g = torch.Generator().manual_seed(seed)
    obs = torch.rand((n, L.kEntities, L.kFeatures), generator=g)
    mask = torch.rand((n, L.kEntities), generator=g) > 0.4
    mask[:, L.kSelf] = True
    obs[~mask] = 0.0
    h = torch.rand((n, spec.hidden), generator=g) - 0.5
    return obs, mask, h


def stacked(spec, seeds):
    ps = [init_params(spec, s) for s in seeds]
    return {k: torch.stack([p[k] for p in ps]) for k in ps[0]}


# ---- FLOPs and parameters ----------------------------------------------------------

@pytest.mark.parametrize("spec", SPECS, ids=lambda s: f"H{s.hidden}d{s.depth}")
def test_analytic_matmul_flops_match_pytorch_counter(spec):
    P = stacked(spec, [1])
    obs, mask, h = rand_inputs(1, spec)
    with FlopCounterMode(display=False) as fc:
        forward(spec, P, obs, mask, h)
    assert fc.get_total_flops() == sum(matmul_flops(spec).values())


@pytest.mark.parametrize("spec", SPECS, ids=lambda s: f"H{s.hidden}d{s.depth}")
def test_param_count_matches_tensors(spec):
    n = sum(int(np.prod(s)) for s in _param_shapes(spec).values())
    assert param_count(spec) == n


def test_bigger_and_deeper_brains_cost_more():
    costs = [decision_flops(BrainSpec(h, 0)) for h in HIDDEN_SIZES]
    assert costs == sorted(costs) and len(set(costs)) == 4
    assert decision_flops(BrainSpec(128, 3)) > decision_flops(BrainSpec(128, 0))


# ---- per-agent independence and masking ------------------------------------------

def test_batched_forward_equals_each_agent_alone():
    spec = BrainSpec(128, 1)
    P = stacked(spec, [10, 11, 12])
    obs, mask, h = rand_inputs(3, spec)
    o_all, h_all = forward(spec, P, obs, mask, h)
    for i in range(3):
        Pi = {k: v[i:i + 1] for k, v in P.items()}
        oi, hi = forward(spec, Pi, obs[i:i + 1], mask[i:i + 1], h[i:i + 1])
        torch.testing.assert_close(h_all[i:i + 1], hi)
        torch.testing.assert_close(o_all["verb"][i:i + 1], oi["verb"])


def test_agents_have_their_own_weights():
    spec = BrainSpec(64, 0)
    P = stacked(spec, [1, 2])
    obs, mask, h = rand_inputs(1, spec)
    obs, mask, h = obs.repeat(2, 1, 1), mask.repeat(2, 1), h.repeat(2, 1)
    o, _ = forward(spec, P, obs, mask, h)
    assert not torch.allclose(o["verb"][0], o["verb"][1])


def test_masked_rows_cannot_influence_outputs():
    spec = BrainSpec(128, 2)
    P = stacked(spec, [5, 6])
    obs, mask, h = rand_inputs(2, spec)
    o1, h1 = forward(spec, P, obs, mask, h)
    garbage = obs.clone()
    garbage[~mask] = 1e6  # if masked rows leaked, outputs would explode
    o2, h2 = forward(spec, P, garbage, mask, h)
    torch.testing.assert_close(h1, h2)
    torch.testing.assert_close(o1["verb"], o2["verb"])
    torch.testing.assert_close(o1["target"][mask], o2["target"][mask])
    assert torch.all(o2["target"][~mask] == float("-inf"))


# ---- sampling --------------------------------------------------------------------------

def sampled(n, spec, seed):
    P = stacked(spec, range(n))
    obs, mask, h = rand_inputs(n, spec, seed=seed)
    o, _ = forward(spec, P, obs, mask, h)
    packed = pack_outputs(o).numpy()
    acts, logp, ent, value = sample_actions_np(packed, mask.numpy(), np.random.default_rng(seed))
    return o, mask, acts, logp, value


def test_sampled_targets_respect_verb_and_mask():
    n = 4000
    o, mask, acts, logp, _ = sampled(n, BrainSpec(64, 0), seed=3)
    verb = torch.from_numpy(acts["verb"])
    allowed = target_rows_for(verb, mask)
    has = allowed.any(1)
    ok = allowed[torch.arange(n), torch.from_numpy(acts["target"])]
    assert torch.all(ok[has])
    assert np.all(logp <= 0) and np.all(np.isfinite(logp))
    assert set(acts["verb"].tolist()) == set(range(int(V.Count.value)))  # all verbs explored


def test_numpy_sampler_logp_matches_torch_evaluation():
    # PPO (step 9) re-evaluates stored actions with action_logp on the GPU; the log-prob
    # recorded at sampling time (NumPy, CPU) must agree with it.
    o, mask, acts, logp, value = sampled(500, BrainSpec(64, 0), seed=4)
    t_acts = {k: torch.from_numpy(v) for k, v in acts.items()}
    lp, _ = action_logp(o, mask, t_acts)
    np.testing.assert_allclose(lp.numpy(), logp, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(o["value"].numpy(), value, rtol=1e-6)


def test_gumbel_sampling_matches_softmax_frequencies():
    logits = np.log(np.array([[0.1, 0.2, 0.3, 0.4]]))
    from silsoc.brains.batched import _gumbel_argmax
    rng = np.random.default_rng(0)
    draws = np.concatenate([_gumbel_argmax(np.repeat(logits, 50_000, 0), rng)])
    freq = np.bincount(draws, minlength=4) / len(draws)
    np.testing.assert_allclose(freq, [0.1, 0.2, 0.3, 0.4], atol=0.01)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_graph_replay_matches_eager():
    spec = BrainSpec(128, 1)
    gpu = BrainBucket(spec, torch.device("cuda"), capacity=4)
    cpu = BrainBucket(spec, torch.device("cpu"), capacity=4)
    for a in range(3):
        p = init_params(spec, 50 + a)
        gpu.add(a, p)
        cpu.add(a, p)
    rng = np.random.default_rng(0)
    for step in range(4):  # several replays: hidden state must evolve identically
        obs = rng.random((3, L.kEntities, L.kFeatures)).astype(np.float32)
        mask = (rng.random((3, L.kEntities)) > 0.3).astype(np.uint8)
        mask[:, L.kSelf] = 1
        obs[mask == 0] = 0
        dec = np.array([1, step % 2, 1], np.uint8)
        g = gpu.launch(obs, mask, dec)
        torch.cuda.synchronize()
        c = cpu.launch(obs, mask, dec)
        np.testing.assert_allclose(g.numpy(), c.numpy(), rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(gpu.h[:3].cpu().numpy(), cpu.h[:3].numpy(), rtol=1e-4, atol=1e-4)
    assert gpu._graph is not None  # really replayed a graph


# ---- bucket bookkeeping ------------------------------------------------------------------

def test_bucket_swap_remove_keeps_other_agents_intact():
    spec = BrainSpec(64, 0)
    b = BrainBucket(spec, torch.device("cpu"), capacity=2)  # forces growth
    params = {a: init_params(spec, 100 + a) for a in range(5)}
    for a in range(5):
        b.add(a, params[a])
    b.remove(1)  # agent 4 moves into row 1
    assert b.agents == [0, 4, 2, 3] and b.n == 4
    for row, a in enumerate(b.agents):
        for k in params[a]:
            torch.testing.assert_close(b.P[k][row], params[a][k])


# ---- integration with the world ----------------------------------------------------------

PLUGGED = SensorReading(ac_online=1, battery_pct=100.0, battery_saver=0, power_mode=4, gpu_temp_c=45.0)


def make_env(seed=0, device="cpu", specs=(BrainSpec(64, 0), BrainSpec(128, 1), BrainSpec(512, 0))):
    p = _core.WorldParams()
    p.graph.seed = seed
    p.compute.budget_flops = 5e7   # pinned (see test_compute.make_world): GRU-512 thinks slowly
    p.compute.energy_per_flop = 2.8e-6
    env = SiliconEnv(p, EnvironmentFeed.scripted(lambda t: PLUGGED, InflowMapping()))
    pool = BrainPool(env.world, device=device, seed=seed)
    rng = np.random.default_rng(seed)
    for i, s in enumerate(rng.integers(0, env.world.graph.n_sites, size=30)):
        a = env.world.spawn_agent(int(s), 600.0, 1 / 30)
        pool.add_agent(a, specs[i % len(specs)])
    return env, pool


def test_population_cap_is_500_and_full_world_refuses_births():
    p = _core.WorldParams()
    assert p.max_agents == 500
    p.max_agents = 3
    w = _core.World(p)
    assert [w.spawn_agent(0, 100.0, 0.1) for _ in range(4)] == [0, 1, 2, -1]  # 4th fails


def test_memory_budget_counts_brains_and_refuses_overflow():
    from silsoc.brains.flops import MEMORY_BUDGET_BYTES, memory_bytes
    from silsoc.brains.pool import MemoryBudgetExceeded
    assert MEMORY_BUDGET_BYTES == 5_000_000_000
    assert memory_bytes(BrainSpec(512, 0)) == 16 * param_count(BrainSpec(512, 0))
    # 500 agents of every size up to H256 fit; an all-H512 world fits ~323
    assert 500 * memory_bytes(BrainSpec(256, 3)) < MEMORY_BUDGET_BYTES
    assert MEMORY_BUDGET_BYTES // memory_bytes(BrainSpec(512, 0)) == 323

    p = _core.WorldParams()
    w = _core.World(p)
    big = BrainSpec(512, 0)
    pool = BrainPool(w, seed=0, memory_budget=2 * memory_bytes(big))
    a, b, c = (w.spawn_agent(0, 100.0, 0.01) for _ in range(3))
    pool.add_agent(a, big)
    pool.add_agent(b, big)
    assert not pool.fits(big) and not pool.fits(BrainSpec(64, 0))  # budget exactly full
    with pytest.raises(MemoryBudgetExceeded):
        pool.add_agent(c, big)
    assert c not in pool.spec_of
    pool.remove_agent(a)  # memory is freed when a brain goes
    assert pool.memory_used == memory_bytes(big) and pool.fits(big)


def test_decision_cost_comes_from_the_brain():
    env, pool = make_env()
    w = env.world
    for a, spec in pool.spec_of.items():
        assert w.agent_decision_cost[a] == decision_flops(spec)


def test_brains_drive_the_world_and_only_deciders_update():
    env, pool = make_env()
    w = env.world
    big = [a for a, s in pool.spec_of.items() if s.hidden == 512]
    h_before = {a: pool.hidden(a).clone() for a in big}
    idx = env.step(pool)
    for a in big:  # GRU-512 at share 1/30 (1.67M FLOPs) needs 2 ticks: not decided on tick 0
        assert a not in idx
        torch.testing.assert_close(pool.hidden(a), h_before[a])
    for _ in range(200):
        env.step(pool)
    T = w.total_ledger
    assert T.decisions > 0 and T.actions > 0
    assert w.total_shares() == pytest.approx(1.0, rel=1e-12)


def test_dead_agents_lose_their_brains():
    env, pool = make_env()
    for _ in range(1500):
        env.step(pool)
    alive = set(np.flatnonzero(np.asarray(env.world.agent_alive)).tolist())
    pool.sync()
    assert set(pool.spec_of) == alive
    assert sum(b.n for b in pool.buckets.values()) == len(alive)


def test_brain_run_is_deterministic_on_cpu():
    hashes = []
    for _ in range(2):
        env, pool = make_env(seed=4)
        for _ in range(150):
            env.step(pool)
        hashes.append(env.world.state_hash())
    assert hashes[0] == hashes[1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_brain_run_is_deterministic_on_gpu():
    hashes = []
    for _ in range(2):
        env, pool = make_env(seed=4, device="cuda")
        for _ in range(150):
            env.step(pool)
        hashes.append(env.world.state_hash())
    assert hashes[0] == hashes[1]
