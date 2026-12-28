"""Run settings: defaults, overridden by a YAML file (step 11). Unknown names are errors, so
a typo cannot silently run the wrong experiment."""

from __future__ import annotations

import copy
import dataclasses
from pathlib import Path

import yaml

from silsoc import _core
from silsoc.evolution.inherit import P_MODE
from silsoc.genome import GEN0_LEARNING_RATE, GEN0_MUTATION_SCALE
from silsoc.learning import PPOConfig

DEFAULTS = {
    "seed": 0,
    "ticks": 100_000,
    "device": "auto",                    # auto | cpu | cuda
    # GPU memory for recorded learning graphs. Affects speed only, never results. Worlds sharing
    # one card must share it: past 8 GB in total Windows spills into system RAM (~15x slower).
    "graph_memory_gb": 2.0,
    "world": {},                         # any WorldParams field, nested (compute: {budget_flops: ...})
    "founders": {
        "count": 50, "energy": 600.0,
        "share": 1 / 60,                 # each; the rest of the supply starts as salvage
        "brains": [[64, 0]],             # [hidden, depth]: equal numbers of each, shuffled
        "pairing_fraction": 0.5,
        "learning_rate": GEN0_LEARNING_RATE, "mutation_scale": GEN0_MUTATION_SCALE,
    },
    "evolution": {"mode_mutation": P_MODE},   # chance per birth to flip budding/pairing
    "learning": {"enabled": True, **dataclasses.asdict(PPOConfig())},
    "sensors": {
        "source": "live",                # live | fixed | replay
        "trace": None,                   # replay: path of a trace.parquet
        # fixed: this reading every tick
        "reading": {"ac_online": 1, "battery_pct": 100.0, "battery_saver": 0, "power_mode": 4,
                    "gpu_temp_c": 45.0},
    },
    "logging": {
        "metrics_every": 10, "agents_every": 500, "decisions_every": 50, "weights_every": 5_000, "weights_sample": 16,
        "checkpoint_every": 10_000, "keep_checkpoints": 2,
        "keep_finished": False,          # True: a finished run keeps its checkpoints, to be extended later
    },
}


def _cast(old, new, where: str):
    """A YAML value as the type of the setting it replaces (YAML reads 1e-3 as text)."""
    if old is None:
        return new
    if isinstance(old, (bool, list)):
        if type(new) is not type(old):
            raise ValueError(f"{where}: expected {type(old).__name__}, got {new!r}")
        return new
    if isinstance(new, (bool, list, dict)) or new is None:
        raise ValueError(f"{where}: expected {type(old).__name__}, got {new!r}")
    try:
        if isinstance(old, int):
            if float(new) != int(float(new)):
                raise ValueError
            return int(float(new))
        return type(old)(new)
    except ValueError:
        raise ValueError(f"{where}: expected {type(old).__name__}, got {new!r}") from None


def _section(v, where: str) -> dict:
    if v is None:                        # a heading with nothing under it
        return {}
    if not isinstance(v, dict):
        raise ValueError(f"{where}: expected a section, got {v!r}")
    return v


def _merge(base: dict, over: dict, where: str = "") -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if k not in base:
            raise ValueError(f"unknown setting '{where}{k}' (known: {', '.join(base)})")
        if where + k == "world":         # checked against WorldParams, by world_params()
            out[k] = copy.deepcopy(_section(v, k))
        elif isinstance(base[k], dict):
            out[k] = _merge(base[k], _section(v, where + k), f"{where}{k}.")
        else:
            out[k] = _cast(base[k], v, where + k)
    return out


def load_config(source: str | Path | dict) -> dict:
    """A complete config: DEFAULTS overridden by a YAML file or a dict."""
    d = source if isinstance(source, dict) else yaml.safe_load(Path(source).read_text("utf-8"))
    cfg = _merge(DEFAULTS, _section(d, "config"))
    world_params(cfg)                    # validates the world section
    return cfg


def _apply(obj, d: dict, where: str) -> None:
    for k, v in d.items():
        if k.startswith("_") or not hasattr(obj, k):
            raise ValueError(f"unknown setting '{where}{k}'")
        old = getattr(obj, k)
        if isinstance(old, (bool, int, float)):
            setattr(obj, k, _cast(old, v, where + k))
        else:
            _apply(old, _section(v, where + k), f"{where}{k}.")


def world_params(cfg: dict) -> "_core.WorldParams":
    if "seed" in _section(cfg["world"].get("graph"), "world.graph"):
        raise ValueError("set the top-level 'seed', not world.graph.seed")
    p = _core.WorldParams()
    _apply(p, cfg["world"], "world.")
    p.graph.seed = cfg["seed"]
    return p
