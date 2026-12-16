"""
seeds.py
========

Seed-aggregated training histories for ``python -m visualize plot_seeds``.

Each optimizer is given as a group of run directories, one per training seed
(for example ``./logs/muon_new_main_seed*/version_0``).  For every group this
module plots the mean across seeds with a shaded spread band, and writes a
summary table of final/best validation error and wall-clock time.

The existing single-run plots (``plot_history``) are not touched: this module
only adds new figures with new file names.

Outputs (in ``--outdir``)
-------------------------
* ``seeds_learning_curve_<stage>_<resource>_<metric>.png``
* ``seeds_summary_<metric>.csv`` - per-seed values and mean/std per optimizer
* ``seeds_summary_<metric>.png`` - bar chart of final validation error, mean +- std
"""

from __future__ import annotations

import glob
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
from visualize import mpl_style  # noqa: F401  # apply M2PI report typography
import matplotlib.pyplot as plt

from visualize import history as hist
from visualize.plots import (
    apply_log_axis_style,
    axis_label_text,
    optimizer_line_style,
    resource_axis_name,
    save_figure,
    style_plot_legend,
)


SPREAD_CHOICES = ("std", "minmax")


@dataclass
class SeedGroup:
    """All seed runs belonging to one optimizer label."""

    label: str
    runs: List[hist.RunScalars]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def resolve_group_dirs(pattern: str) -> List[Path]:
    """Expand a comma-separated list of directories and/or glob patterns."""
    dirs: List[Path] = []
    for part in pattern.split(","):
        part = part.strip()
        if not part:
            continue
        matches = sorted(glob.glob(part))
        if not matches:
            raise FileNotFoundError(f"No run directories match {part!r}")
        dirs.extend(Path(m) for m in matches)
    # Keep order, drop duplicates.
    seen = set()
    unique = []
    for d in dirs:
        if d.resolve() not in seen:
            seen.add(d.resolve())
            unique.append(d)
    return unique


def load_seed_groups(groups: Sequence[Tuple[str, str]]) -> List[SeedGroup]:
    """Load ``(label, pattern)`` pairs into seed groups."""
    loaded: List[SeedGroup] = []
    for label, pattern in groups:
        run_dirs = resolve_group_dirs(pattern)
        runs = [hist.read_run_scalars(d, f"{label} ({d})") for d in run_dirs]
        print(f"{label}: {len(runs)} seed run(s)")
        for d in run_dirs:
            print(f"    {d}")
        loaded.append(SeedGroup(label=label, runs=runs))
    return loaded


def _series(run: hist.RunScalars, stage: str, metric: str) -> hist.ScalarSeries:
    """Selected, cleaned, time-rebased series for one run."""
    series = hist.clean_and_sort_series(hist.select_series(run, stage, metric))
    return hist.rebase_relative_time(series)


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def aggregate_group(
    group: SeedGroup,
    stage: str,
    metric: str,
    resource: str,
    spread: str = "std",
    num_time_points: int = 200,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(x, mean, lower, upper)`` across the seeds of one group.

    For ``resource="step"`` all seeds share the same logging steps (same epoch
    count and batch size); values are interpolated onto the first seed's steps
    restricted to the range every seed covers.  For ``resource="time"`` each
    seed's wall-clock axis differs, so values are interpolated onto a common
    time grid from 0 to the shortest seed's final time.
    """
    series_list = [_series(run, stage, metric) for run in group.runs]
    series_list = [s for s in series_list if s.value.size]
    if not series_list:
        raise ValueError(f"No {stage} {metric} values for {group.label!r}.")

    xs = [s.step if resource == "step" else s.relative_time_sec for s in series_list]
    x_max = min(float(np.max(x)) for x in xs)
    x_min = max(float(np.min(x)) for x in xs)
    if resource == "step":
        grid = xs[0][(xs[0] >= x_min) & (xs[0] <= x_max)].astype(float)
    else:
        grid = np.linspace(x_min, x_max, num_time_points)

    values = np.vstack([np.interp(grid, x, s.value) for x, s in zip(xs, series_list)])
    mean = values.mean(axis=0)
    if spread == "minmax":
        lower, upper = values.min(axis=0), values.max(axis=0)
    else:
        std = values.std(axis=0, ddof=1) if values.shape[0] > 1 else np.zeros_like(mean)
        lower, upper = mean - std, mean + std
    return grid, mean, lower, upper


def summarize_groups(groups: Sequence[SeedGroup], metric: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Per-seed final/best validation error and wall-clock time, plus mean/std rows."""
    rows = []
    for group in groups:
        for run in group.runs:
            series = _series(run, "validation", metric)
            train = _series(run, "training", "loss")
            rows.append({
                "optimizer": group.label,
                "run_dir": str(run.run_dir),
                f"final_val_{metric}": float(series.value[-1]),
                f"best_val_{metric}": float(np.min(series.value)),
                "final_train_loss": float(train.value[-1]),
                "wallclock_min": float(max(series.relative_time_sec[-1], train.relative_time_sec[-1])) / 60.0,
            })
    per_seed = pd.DataFrame(rows)

    value_cols = [c for c in per_seed.columns if c not in ("optimizer", "run_dir")]
    stats = per_seed.groupby("optimizer", sort=False)[value_cols].agg(["mean", "std", "count"])
    stats.columns = [f"{col}_{agg}" for col, agg in stats.columns]
    return per_seed, stats.reset_index()


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_seed_learning_curve(
    groups: Sequence[SeedGroup],
    stage: str,
    metric: str,
    resource: str,
    outdir: Path,
    yscale: str = "linear",
    spread: str = "std",
) -> None:
    """Mean learning curve across seeds with a shaded spread band per optimizer."""
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for i, group in enumerate(groups):
        x, mean, lower, upper = aggregate_group(group, stage, metric, resource, spread)
        style = optimizer_line_style(group.label, index=i, include_marker=False)
        n = len(group.runs)
        ax.plot(x, mean, label=f"{group.label} (n={n})", **style)
        ax.fill_between(x, lower, upper, color=style["color"], alpha=0.18, linewidth=0)

    ax.set_xlabel(axis_label_text(resource_axis_name(resource)))
    if stage == "validation" and metric == "l2":
        ax.set_ylabel(r"Validation $\ell_2$-error")
    else:
        ax.set_ylabel(axis_label_text(hist.display_metric_name(stage, metric)))
    ax.set_yscale(yscale)
    if yscale == "log":
        apply_log_axis_style(ax, "y")
    ax.grid(True, axis="y", which="major", alpha=0.3)
    style_plot_legend(ax)
    band = "mean ± 1 std" if spread == "std" else "mean, min–max band"
    ax.text(0.99, 0.01, f"Across seeds: {band}", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=9, color="0.35")
    fig.tight_layout()

    metric_name = hist.filename_metric_name(stage, metric)
    save_figure(fig, outdir / f"seeds_learning_curve_{stage}_{resource}_{metric_name}.png")


def plot_seed_summary_bar(stats: pd.DataFrame, metric: str, outdir: Path) -> None:
    """Bar chart of final validation error, mean ± std across seeds."""
    col = f"final_val_{metric}"
    labels = stats["optimizer"].tolist()
    means = stats[f"{col}_mean"].to_numpy(dtype=float)
    stds = np.nan_to_num(stats[f"{col}_std"].to_numpy(dtype=float))
    colors = [optimizer_line_style(label, index=i, include_marker=False)["color"] for i, label in enumerate(labels)]

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.bar(labels, means, yerr=stds, color=colors, capsize=5, alpha=0.9)
    ax.set_ylabel(r"Final validation $\ell_2$-error" if metric == "l2" else f"Final validation {metric}")
    ax.set_yscale("log")
    ax.grid(True, axis="y", which="major", alpha=0.3)
    ax.text(0.99, 0.98, "Mean ± 1 std across seeds", transform=ax.transAxes,
            ha="right", va="top", fontsize=9, color="0.35")
    fig.tight_layout()
    save_figure(fig, outdir / f"seeds_summary_{metric}.png")


def run_seed_plots(
    groups: Sequence[Tuple[str, str]],
    outdir: Path,
    error_metric: str = "l2",
    yscale: str = "log",
    spread: str = "std",
) -> None:
    """Make every seed-aggregated figure and the summary table."""
    outdir.mkdir(parents=True, exist_ok=True)
    seed_groups = load_seed_groups(groups)

    for resource in ("step", "time"):
        plot_seed_learning_curve(seed_groups, "validation", error_metric, resource, outdir, yscale, spread)
        plot_seed_learning_curve(seed_groups, "training", "loss", resource, outdir, "linear", spread)

    per_seed, stats = summarize_groups(seed_groups, error_metric)
    csv_path = outdir / f"seeds_summary_{error_metric}.csv"
    with open(csv_path, "w") as f:
        f.write("# Per-seed values\n")
        per_seed.to_csv(f, index=False)
        f.write("\n# Mean / std / count across seeds\n")
        stats.to_csv(f, index=False)
    print(f"Saved: {csv_path}")
    plot_seed_summary_bar(stats, error_metric, outdir)
