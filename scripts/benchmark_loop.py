"""Benchmark the full tick loop with brains (no learning yet).

Run: python scripts/benchmark_loop.py [--device cuda|cpu] [--agents 50 200 500] [--ticks 1000]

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
from silsoc.sensors import EnvironmentFeed, InflowMapping, SensorReading

PLUGGED = SensorReading(ac_online=1, battery_pct=100.0, battery_saver=0, power_mode=4, gpu_temp_c=45.0)
SPECS = [BrainSpec(64, 0), BrainSpec(128, 0), BrainSpec(128, 1), BrainSpec(256, 0), BrainSpec(512, 0)]


def build(n_agents, device, seed=0):
    p = _core.WorldParams()
    p.graph.seed = seed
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
    args = ap.parse_args()
    configure_torch(threads=2, deterministic=True)
    for n in args.agents:
        bench(n, args.device, args.ticks)


if __name__ == "__main__":
    main()
