"""Plots of a finished (or still growing) run, made from its logs only (step 11).

One measure per panel, never two scales on one axis. Panels with a single series use one
colour; only the lineage plot tells series apart by colour.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from silsoc.logging.parquet_logger import VERBS, read_table

BLUE, OTHER = "#257de0", "#c9c9c9"
LINES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac")
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
HOSTILE = ("Take", "Attack", "Guard")


def _figure(n: int, cols: int, title: str, size: tuple[float, float]):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = -(-n // cols)
    fig, ax = plt.subplots(rows, cols, figsize=size, sharex=True, squeeze=False, layout="constrained")
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK)
    ax = ax.ravel()
    for a in ax:
        a.spines[["top", "right", "left"]].set_visible(False)
        a.spines["bottom"].set_color(GRID)
        a.tick_params(colors=MUTED, labelsize=8, length=0)
        a.grid(axis="y", color=GRID, linewidth=0.8)
        a.set_axisbelow(True)
    for a in ax[n:]:
        a.set_visible(False)
    for a in ax[max(0, n - cols):n]:       # the lowest visible panel of each column
        a.set_xlabel("tick", fontsize=8, color=MUTED)
        a.tick_params(labelbottom=True)
    return fig, ax


def _save(fig, path: Path) -> Path:
    import matplotlib.pyplot as plt
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    return path


def plot_overview(run_dir: str | Path) -> Path:
    run_dir = Path(run_dir)
    m = {k: np.asarray(v, dtype=float) for k, v in read_table(run_dir, "metrics").to_pydict().items()}
    dt = np.diff(m["tick"], prepend=0.0)
    panels = [
        ("Agents alive", m["alive"]), ("Compute share owned by agents", m["owned_share"]),
        ("Founder lines left", m["founder_lines"]), ("Generation (mean)", m["generation_mean"]),
        ("Age (median, ticks)", m["age_median"]), ("Energy (median)", m["energy_median"]),
        ("Births per tick", m["births"] / dt), ("Deaths per tick", m["deaths"] / dt),
        ("Hidden size (mean)", m["hidden_mean"]), ("Thinking depth (mean)", m["depth_mean"]),
        ("Mutation scale (median)", m["mutation_scale_median"]),
        ("Learning rate (median, 1e-4)", m["learning_rate_median"] * 1e4),
        ("Power inflow scale", m["inflow_scale"]), ("Hottest host (°C)", m["temp_max"]),
        ("Energy given per tick", m["given_energy"] / dt),
    ]
    fig, ax = _figure(len(panels), 3, f"{run_dir.name}: overview", (11, 10.5))
    for a, (name, y) in zip(ax, panels):
        a.plot(m["tick"], y, color=BLUE, linewidth=1.6)
        a.set_title(name, loc="left", fontsize=9, color=INK)
        a.set_ylim(0, max(float(np.nanmax(y)) * 1.08, 1e-9))
    return _save(fig, run_dir / "plots" / "overview.png")


def plot_actions(run_dir: str | Path) -> Path:
    """Share of decisions per verb; the dotted line is an even split."""
    run_dir = Path(run_dir)
    m = read_table(run_dir, "metrics").to_pydict()
    n = np.array([m[f"verb_{v}"] for v in VERBS], dtype=float)
    hostile = any(sum(m[f"verb_{v}"]) for v in HOSTILE)        # chosen only where they exist
    shown = [i for i, v in enumerate(VERBS) if hostile or v not in HOSTILE]
    k = max(1, n.shape[1] // 100)       # ~100 windows: single rows are noisy when few decide
    cut = n.shape[1] // k * k
    n = n[:, :cut].reshape(len(VERBS), -1, k).sum(2)
    tick = np.array(m["tick"][:cut]).reshape(-1, k)[:, -1]
    frac = n / np.maximum(n.sum(0), 1)
    rows = -(-len(shown) // 4)
    fig, ax = _figure(len(shown), 4, f"{run_dir.name}: what agents choose (share of decisions; "
                                     "dotted: even split)", (11, 2.1 * rows + 0.5))
    for a, i in zip(ax, shown):
        a.plot(tick, frac[i], color=BLUE, linewidth=1.6)
        a.axhline(1 / len(shown), color=MUTED, linewidth=1, linestyle=":")
        a.set_title(VERBS[i], loc="left", fontsize=9, color=INK)
        a.set_ylim(0, max(0.05, float(frac[shown].max()) * 1.05))
    return _save(fig, run_dir / "plots" / "actions.png")


def line_sizes(run_dir: str | Path, points: int = 300) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """Living members of every founder line over time, from the birth and death tables."""
    b = read_table(run_dir, "births").to_pydict()
    try:
        d = read_table(run_dir, "deaths").to_pydict()
    except FileNotFoundError:           # nobody died
        d = {"tick": [], "founder": []}
    last = read_table(run_dir, "perf")["tick"].to_pylist()[-1]
    grid = np.unique(np.linspace(0, last, points).astype(int))
    bt, bf = np.array(b["tick"]), np.array(b["founder"])
    dt, df = np.array(d["tick"]), np.array(d["founder"])       # both tables are in tick order
    return grid, {int(f): np.searchsorted(bt[bf == f], grid, "right") - np.searchsorted(dt[df == f], grid, "right")
                  for f in np.unique(bf)}


def plot_lineages(run_dir: str | Path, top: int = len(LINES)) -> Path:
    """Who inherits the world: living agents by founder line (the largest ever, the rest
    together in grey)."""
    run_dir = Path(run_dir)
    grid, sizes = line_sizes(run_dir)
    order = sorted(sizes, key=lambda f: (-int(sizes[f].max()), f))
    big, rest = order[:top], order[top:]
    layers = [(f"line {f}", sizes[f], c) for f, c in zip(big, LINES)]
    if rest:
        layers.append((f"other {len(rest)} lines", np.sum([sizes[f] for f in rest], axis=0), OTHER))
    fig, ax = _figure(1, 1, f"{run_dir.name}: living agents by founder line", (9, 4.6))
    ax[0].stackplot(grid, *[y for _, y, _ in layers], colors=[c for *_, c in layers],
                    labels=[name for name, *_ in layers], edgecolor="white", linewidth=0.6)
    handles, labels = ax[0].get_legend_handles_labels()
    ax[0].legend(handles[::-1], labels[::-1], loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False,
                 fontsize=8, labelcolor=INK)
    ax[0].set_xlim(grid[0], max(grid[-1], 1))
    return _save(fig, run_dir / "plots" / "lineages.png")


def plot_study(out: str | Path) -> list[Path]:
    """A finished study: skill of evolved brains against every comparison (one dot per run,
    bar: mean), and brain size and depth over time (thin: runs, thick: mean)."""
    import json
    out = Path(out)
    r = json.loads((out / "report.json").read_text("utf-8"))
    conds, kinds = list(r["runs"]), ("founders", "drift", "random", "evolved", "forager")
    fig, ax = _figure(len(conds), len(conds), "Skill: mean lifetime in fresh worlds (one dot per run)", (10, 3.8))
    for a, c in zip(ax, conds):
        for i, k in enumerate(kinds):
            y = np.array([x["lifetimes"][k] for x in r["runs"][c]])
            color = BLUE if k == "evolved" else MUTED
            a.plot(i + np.linspace(-0.18, 0.18, len(y)), y, "o", color=color, markersize=5, alpha=0.7, markeredgewidth=0)
            a.hlines(y.mean(), i - 0.3, i + 0.3, color=color, linewidth=2)
        a.set_title(c, loc="left", fontsize=9, color=INK)
        a.set_xticks(range(len(kinds)), kinds)
        a.set_xlabel("")
        a.set_ylim(0, r["plan"]["assay"]["ticks"] * 1.05)
    ax[0].set_ylabel("ticks", fontsize=8, color=MUTED)
    paths = [_save(fig, out / "plots" / "skill.png")]

    fig, ax = _figure(2, 2, "Brains over time (thin: runs, thick: mean of living runs)", (10, 3.8))
    for a, (col, title) in zip(ax, (("hidden_mean", "Hidden size (mean)"), ("depth_mean", "Thinking depth (mean)"))):
        for c, color in zip(conds, LINES):
            series = []
            for seed in r["plan"]["seeds"]:
                m = read_table(out / "runs" / f"{c}-s{seed}", "metrics").to_pydict()
                tick, y = np.array(m["tick"]), np.where(np.array(m["alive"]) > 0, m[col], np.nan)
                a.plot(tick, y, color=color, linewidth=0.6, alpha=0.35)
                series.append(dict(zip(m["tick"], y)))
            ticks = sorted(set().union(*series))
            y = np.array([[s.get(t, np.nan) for t in ticks] for s in series])
            alive = np.isfinite(y).any(0)
            a.plot(np.array(ticks)[alive], np.nanmean(y[:, alive], axis=0), color=color, linewidth=2.2, label=c)
        a.set_title(title, loc="left", fontsize=9, color=INK)
        a.set_ylim(bottom=0)
    ax[1].legend(frameon=False, fontsize=8, labelcolor=INK)
    return [*paths, _save(fig, out / "plots" / "brains.png")]


def plot_run(run_dir: str | Path) -> list[Path]:
    return [plot_overview(run_dir), plot_actions(run_dir), plot_lineages(run_dir)]
