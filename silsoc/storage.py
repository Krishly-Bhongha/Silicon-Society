"""The project's disk limits (configs/storage.yaml), before and during runs.

Before: new worlds start only if all of them fit, each running one counted at max_world_gb.
During: only checkpoints are large, so StorageGuard asks at each one whether the next still
fits. If not, it drops the older checkpoints; if that is not enough, the run stops at the
checkpoint it has just written, so nothing is lost and it can be resumed. The limits decide
only when a run stops, never what happens in its world.
"""

from __future__ import annotations

import os
from pathlib import Path

import yaml

# Studies run a frozen copy of the code: SILSOC_STORAGE points it to the repository's settings.
SETTINGS = Path(os.environ.get("SILSOC_STORAGE") or Path(__file__).resolve().parents[1] / "configs" / "storage.yaml")
GROWTH = 1.5      # the next checkpoint may be this much larger than the last


def folder_bytes(path: Path) -> int:
    total = 0
    for d, _, files in os.walk(path):        # does not follow links
        for f in files:
            try:
                total += os.lstat(os.path.join(d, f)).st_size
            except OSError:                  # deleted meanwhile
                pass
    return total


def _read(settings: Path) -> dict:
    return yaml.safe_load(settings.read_text("utf-8"))


def project_gb(out: Path, s: dict, settings: Path) -> float:
    root = settings.resolve().parents[1]
    folders = {(root / f).resolve() for f in s["folders"]} | {Path(out).resolve()}
    return sum(folder_bytes(f) for f in folders if not any(p in folders for p in f.parents)) / 1e9


def check_start(out: Path, worlds: int, at_once: int, keep_finished: bool = False,
                settings: Path = SETTINGS) -> None:
    """Raise if `worlds` new worlds, `at_once` at a time, could pass the limit."""
    cloud = os.environ.get("OneDrive")
    if cloud and Path(cloud).resolve() in Path(out).resolve().parents:
        raise SystemExit(f"{out} is inside OneDrive, which would upload the run data: use C:/silsoc-runs")
    if worlds == 0 or not settings.exists():
        return
    s = _read(settings)
    used = project_gb(out, s, settings)
    big = worlds if keep_finished else min(worlds, at_once)
    need = big * s["max_world_gb"] + (worlds - big) * s["finished_world_gb"]
    if used + need > s["limit_gb"]:
        raise SystemExit(f"storage limit: {used:.1f} GB used + up to {need:.1f} GB needed > {s['limit_gb']} GB. "
                         "Remove old data, run fewer worlds at once, or change configs/storage.yaml")


class StorageGuard:
    """Call after a checkpoint: "" while the next one fits, otherwise why the run must stop."""

    def __init__(self, run_dir: Path, settings: Path = SETTINGS) -> None:
        self.dir, self.settings = Path(run_dir), settings

    def __call__(self) -> str:
        found = sorted((self.dir / "checkpoints").glob("tick-*.pt"))
        if not found or not self.settings.exists():
            return ""
        why = self._full(found[-1])
        if why and len(found) > 1:
            for old in found[:-1]:
                old.unlink()
            why = self._full(found[-1])
        return why

    def _full(self, newest: Path) -> str:
        s, room = _read(self.settings), GROWTH * newest.stat().st_size / 1e9
        world = folder_bytes(self.dir) / 1e9
        if world + room > s["max_world_gb"]:
            return f"this world has {world:.2f} GB and its next checkpoint would pass max_world_gb = {s['max_world_gb']}"
        total = project_gb(self.dir, s, self.settings)
        if total + room > s["limit_gb"]:
            return f"the project has {total:.1f} GB and the next checkpoint would pass limit_gb = {s['limit_gb']}"
        return ""
