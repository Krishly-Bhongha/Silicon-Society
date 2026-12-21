"""Step 6: sensor mapping, safeguards, trace record + exact replay."""

import math
import sys
import types
from dataclasses import replace

import numpy as np
import pytest

from silsoc import _core
from silsoc.sensors import (INPUT_FIELDS, EnvironmentFeed, InflowMapping, SensorReading,
                            TraceRecorder, TraceReplayer, scales)

M = InflowMapping()
PLUGGED = SensorReading(ac_online=1, battery_pct=100.0, battery_saver=0, power_mode=4,
                        gpu_temp_c=45.0, gpu_power_w=20.0, gpu_power_limit_w=60.0)


# ---- mapping -----------------------------------------------------------------------

def test_charger_and_max_performance_give_full_inflow():
    assert scales(PLUGGED, M) == (1.0, 1.0)


def test_battery_scales_with_level():
    r = replace(PLUGGED, ac_online=0, battery_pct=50.0)
    assert scales(r, M)[0] == pytest.approx(0.6 * 0.5)
    flat = replace(M, use_battery_level=False)
    assert scales(r, flat)[0] == pytest.approx(0.6)


def test_power_mode_and_battery_saver_reduce_inflow():
    assert scales(replace(PLUGGED, power_mode=2), M)[0] == pytest.approx(0.9)
    assert scales(replace(PLUGGED, power_mode=0), M)[0] == pytest.approx(0.5)
    assert scales(replace(PLUGGED, battery_saver=1), M)[0] == pytest.approx(0.5)
    assert scales(replace(PLUGGED, power_mode=-1), M)[0] == pytest.approx(0.9)


def test_hot_gpu_slows_heat_shedding_only_when_enabled():
    hot = replace(PLUGGED, gpu_temp_c=87.0)
    assert scales(hot, M)[1] == pytest.approx(0.5)
    assert scales(replace(PLUGGED, gpu_temp_c=68.5), M)[1] == pytest.approx(0.75)
    assert scales(hot, replace(M, use_gpu_temperature=False))[1] == 1.0
    assert scales(replace(PLUGGED, gpu_temp_c=math.nan), M)[1] == 1.0


# ---- safeguard 2: inflow never depends on the simulation's own power draw ---------

def test_power_draw_is_not_an_input_field():
    assert "gpu_power_w" not in INPUT_FIELDS
    assert "gpu_power_limit_w" not in INPUT_FIELDS


def test_mapping_never_reads_power_draw():
    # Structural proof: an object that lacks the power fields entirely still maps.
    # If scales() ever touched gpu_power_w, this would raise AttributeError.
    r = types.SimpleNamespace(**{k: getattr(PLUGGED, k) for k in INPUT_FIELDS})
    assert scales(r, M) == scales(PLUGGED, M)


def test_mapping_is_invariant_to_power_draw():
    rng = np.random.default_rng(0)
    for _ in range(200):
        base = SensorReading(ac_online=int(rng.integers(0, 2)), battery_pct=float(rng.uniform(0, 100)),
                             battery_saver=int(rng.integers(0, 2)), power_mode=int(rng.integers(-1, 7)),
                             gpu_temp_c=float(rng.uniform(30, 95)))
        a = scales(replace(base, gpu_power_w=1.0, gpu_power_limit_w=30.0), M)
        b = scales(replace(base, gpu_power_w=115.0, gpu_power_limit_w=115.0), M)
        assert a == b


# ---- trace record + exact replay (safeguard 1) ------------------------------------------

def laptop_history(tick):
    """A scripted laptop: unplugged at tick 100, battery falling, mode changes, GPU warming."""
    on_battery = 100 <= tick < 400
    return SensorReading(
        ac_online=0 if on_battery else 1,
        battery_pct=max(5.0, 100.0 - 0.25 * max(0, tick - 100)) if on_battery else 100.0,
        battery_saver=1 if 300 <= tick < 400 else 0,
        power_mode=[4, 2, 1, 0][(tick // 130) % 4],
        gpu_temp_c=45.0 + 40.0 * math.sin(tick / 60.0) ** 2,
        gpu_power_w=10.0 + (tick % 7),  # noise that must not matter
        gpu_power_limit_w=60.0,
        wall_time=1.7e9 + tick,
    )


def run(feed, n_ticks=500, seed=4):
    """Fixed world + seeded random (test-only) agents driven by `feed`."""
    p = _core.WorldParams()
    p.graph.seed = seed
    w = _core.World(p)
    rng = np.random.default_rng(seed)
    for s in rng.integers(0, w.graph.n_sites, size=30):
        w.spawn_agent(int(s), 600.0, 1 / 30)
    inflows = []
    for t in range(n_ticks):
        w.think()
        for a in np.flatnonzero(np.asarray(w.agent_alive)):
            w.agent_harvest(int(a), float(rng.uniform(0, 40)))
            w.use_compute(int(a), float(rng.uniform(0, 1)) * w.allocation_flops(int(a)))
        w.tick(feed.environment(t))
        inflows.append(w.last_ledger.inflow)
    return w, inflows


def test_replay_reproduces_run_exactly(tmp_path):
    rec = TraceRecorder(M, meta={"seed": 4})
    live_world, live_inflow = run(EnvironmentFeed.scripted(laptop_history, M, recorder=rec))
    path = tmp_path / "trace.parquet"
    rec.save(path)

    trace = TraceReplayer(path)
    assert len(trace) == 500 and trace.mapping == M and trace.meta["seed"] == "4"
    replay_world, replay_inflow = run(EnvironmentFeed.replay(trace))

    assert replay_inflow == live_inflow                     # exact, tick by tick
    assert replay_world.state_hash() == live_world.state_hash()
    assert min(live_inflow) < max(live_inflow)              # the history really varied


def test_one_trace_drives_replays_with_other_seeds(tmp_path):
    # One live run records a trace; the same laptop history can then be replayed
    # into worlds with other seeds (replication) or null-model baselines.
    rec = TraceRecorder(M)
    run(EnvironmentFeed.scripted(laptop_history, M, recorder=rec), n_ticks=200)
    rec.save(tmp_path / "t.parquet")
    trace = TraceReplayer(tmp_path / "t.parquet")
    hashes = {seed: run(EnvironmentFeed.replay(trace), n_ticks=200, seed=seed)[0].state_hash()
              for seed in (1, 2, 3)}
    again = run(EnvironmentFeed.replay(trace), n_ticks=200, seed=2)[0].state_hash()
    assert len(set(hashes.values())) == 3   # different worlds...
    assert again == hashes[2]               # ...each exactly reproducible


def test_replay_detects_changed_mapping(tmp_path):
    rec = TraceRecorder(M)
    feed = EnvironmentFeed.scripted(laptop_history, M, recorder=rec)
    for t in range(150):  # must include on-battery ticks (>= 100) for battery_max to matter
        feed.environment(t)
    rec.save(tmp_path / "t.parquet")
    trace = TraceReplayer(tmp_path / "t.parquet")
    trace.mapping = replace(M, battery_max=0.1)  # as if the code's mapping changed
    with pytest.raises(RuntimeError):
        trace.verify_mapping()


def test_trace_rejects_gaps():
    rec = TraceRecorder(M)
    rec.record(0, PLUGGED, 1.0, 1.0)
    with pytest.raises(ValueError):
        rec.record(2, PLUGGED, 1.0, 1.0)


# ---- live sensors (this laptop) -------------------------------------------------------

@pytest.mark.skipif(sys.platform != "win32", reason="Windows sensors")
def test_live_sensors_return_plausible_values():
    from silsoc.sensors.live import LiveSensors

    with LiveSensors(period_s=0.05) as s:
        r = s.latest()
    assert r.ac_online in (0, 1)
    assert math.isnan(r.battery_pct) or 0 <= r.battery_pct <= 100
    assert r.power_mode in range(-1, 7)
    if not math.isnan(r.gpu_temp_c):
        assert 10 < r.gpu_temp_c < 110
    inflow, shed = scales(r, M)
    assert 0 <= inflow <= 1 and 0.5 <= shed <= 1
