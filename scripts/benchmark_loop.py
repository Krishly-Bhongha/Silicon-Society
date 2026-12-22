"""Benchmark the full tick loop with brains, optionally with learning (--learn).

Run: python scripts/benchmark_loop.py [--device cuda|cpu] [--agents 50 200 500] [--ticks 1000] [--learn]

Reports ticks/s, agent-steps/s (alive agents x ticks / s; the handoff's 50k target
counts every living agent each tick) and the time split between phases.
"""

import argparse
import time

import numpy as np
import torch

from silsoc import _core
from silsoc.brains import BrainPool, BrainSpec, configure_torch
from silsoc.env import SiliconEnv
from silsoc.learning import Learner
from silsoc.sensors import EnvironmentFeed, InflowMapping, SensorReading

PLUGGED = SensorReading(ac_online=1, battery_pct=100.0, battery_saver=0, power_mode=4, gpu_temp_c=45.0)
SPECS = [BrainSpec(64, 0), BrainSpec(128, 0), BrainSpec(128, 1), BrainSpec(256, 0), BrainSpec(512, 0)]


def build(n_agents, device, seed=0, constant_population=False):
    p = _core.WorldParams()
    p.graph.seed = seed
    if constant_population:
        # Throughput measurement only: no drain, no wear, compute costs no energy, so
        # nobody starves and every tick processes the full population (a shrinking
        # population would make the loop look faster than it is).
        b = p.body
        b.body_drain = b.rho_cool = b.rho_hot = b.self_discharge = 0.0
        b.irr_wear_rate = b.rev_wear_rate = b.heat_wear_coef = 0.0
        p.compute.energy_per_flop = 0.0
    # default max_agents = 500 = the population cap
    # scale the world with the population so the run stays alive and comparable
    p.inflow_total *= n_agents / 50
    p.compute.budget_flops *= n_agents / 50
    env = SiliconEnv(p, EnvironmentFeed.scripted(lambda t: PLUGGED, InflowMapping()))
    pool = BrainPool(env.world, device=device, seed=seed)
    rng = np.random.default_rng(seed)
    for i, s in enumerate(rng.integers(0, env.world.graph.n_sites, size=n_agents)):
        a = env.world.spawn_agent(int(s), 900.0, 1 / n_agents)
        pool.add_agent(a, SPECS[i % len(SPECS)])
    return env, pool


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def bench_learning(n_agents, device, ticks, warmup, round_ticks=16):
    from silsoc.learning import PPOConfig
    env, pool = build(n_agents, device, constant_population=True)
    w = env.world
    lrn = Learner(env, pool, PPOConfig(round_ticks=round_ticks))
    if device == "cuda":
        lrn.warm_graphs()   # record all update graphs before timing
    for _ in range(warmup):  # past the first update rounds (CUDA graphs get recorded)
        lrn.step()
    alive_ticks, round_time, u0, g0 = 0, 0.0, lrn.budget.updates, len(lrn._graphs)
    min_free = float("inf")
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(ticks):
        a = time.perf_counter()
        is_round = w.tick_count % lrn.cfg.round_ticks == 0
        lrn.step()
        if is_round:
            sync(device)
            round_time += time.perf_counter() - a
        alive_ticks += w.n_alive
        if device == "cuda" and is_round:
            min_free = min(min_free, torch.cuda.mem_get_info()[0])
    sync(device)
    total = time.perf_counter() - t0
    print(f"{device:4s} {n_agents:5d} agents + learning (rounds every {round_ticks:2d}): {ticks / total:6.0f} ticks/s  "
          f"{alive_ticks / total:8.0f} agent-steps/s  ({1e3 * total / ticks:.2f} ms/tick)  "
          f"round ticks {100 * round_time / total:4.1f}% of time, {lrn.budget.updates - u0} updates, "
          f"{len(lrn._graphs) - g0} graphs recorded during timing")
    if device == "cuda":
        tot = torch.cuda.mem_get_info()[1]
        print(f"      GPU memory: peak reserved {torch.cuda.max_memory_reserved() / 1e9:.2f} GB of "
              f"{tot / 1e9:.2f} GB, lowest free {min_free / 1e9:.2f} GB, update graphs "
              f"{lrn.graph_memory / 1e9:.2f} GB ({len(lrn._graphs)} kept, {lrn.graph_evictions} evicted)")


def bench(n_agents, device, ticks):
    env, pool = build(n_agents, device)
    w = env.world
    for _ in range(20):  # warm-up (CUDA init, allocator)
        env.step(pool)
    t = {"think": 0.0, "brains": 0.0, "apply": 0.0, "physics": 0.0}
    alive_ticks = 0
    t0 = time.perf_counter()
    for _ in range(ticks):
        a = time.perf_counter(); idx = env.think(); b = time.perf_counter()
        if len(idx):
            pool(env, idx)
        sync(device); c = time.perf_counter()
        env.act(); d = time.perf_counter()
        env.tick(); e = time.perf_counter()
        t["think"] += b - a; t["brains"] += c - b; t["apply"] += d - c; t["physics"] += e - d
        alive_ticks += w.n_alive
    total = time.perf_counter() - t0
    split = "  ".join(f"{k} {100 * v / total:4.1f}%" for k, v in t.items())
    print(f"{device:4s} {n_agents:5d} agents: {ticks / total:7.0f} ticks/s  "
          f"{alive_ticks / total:9.0f} agent-steps/s  ({1e3 * total / ticks:.2f} ms/tick)  {split}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--agents", type=int, nargs="+", default=[50, 200, 500])
    ap.add_argument("--ticks", type=int, default=500)
    ap.add_argument("--learn", action="store_true", help="include PPO learning")
    ap.add_argument("--warmup", type=int, default=600)
    ap.add_argument("--round", type=int, nargs="+", default=[16], help="update round interval(s)")
    args = ap.parse_args()
    configure_torch(threads=2, deterministic=True)
    for n in args.agents:
        if args.learn:
            for r in args.round:
                bench_learning(n, args.device, args.ticks, args.warmup, r)
        else:
            bench(n, args.device, args.ticks)


if __name__ == "__main__":
    main()
