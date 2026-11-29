"""Comparison figures for curricula.

Twelve curricula exceed what categorical color can separate (8 hues at most, fewer for colorblind readers), so
figures never color-code curricula against each other. Instead:
- small multiples: one panel per curriculum, the curriculum in the accent hue and the baseline in gray in every panel;
- ranking: one hue, sorted, with the baseline as a reference line;
- heatmap: difference to baseline on a diverging blue (better) / red (worse) scale with a gray midpoint.
"""
import pathlib

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from analysis.data import CURRICULUM_ORDER

ACCENT = "#257de0"
BASELINE = "#8c8c8c"
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
DIVERGING = LinearSegmentedColormap.from_list("better_worse", ["#c62d2e", "#ec4647", "#efefef", "#257de0", "#0f4a96"])

METRIC_LABELS = {
    "final_return": "Final return (mean of last 20% evaluations)",
    "auc": "Mean return over training (AUC)",
}


def use_style():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "font.family": "sans-serif", "font.size": 10, "text.color": TEXT,
        "axes.edgecolor": AXIS, "axes.labelcolor": TEXT_SECONDARY, "axes.titlesize": 10, "axes.titlecolor": TEXT,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
        "xtick.color": TEXT_SECONDARY, "ytick.color": TEXT_SECONDARY, "xtick.major.size": 0, "ytick.major.size": 0,
        "lines.linewidth": 2, "legend.frameon": False,
    })


def _ordered(names):
    known = [name for name in CURRICULUM_ORDER if name in set(names)]
    return known + sorted(set(names) - set(known))


def _grid(n_panels, ncols=4, panel_size=(3.2, 2.4)):
    nrows = int(np.ceil(n_panels / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(panel_size[0] * ncols, panel_size[1] * nrows), sharex=True, sharey=True,
                             squeeze=False, constrained_layout=True)
    for ax in axes.flat[n_panels:]:
        ax.set_visible(False)
    return fig, axes.flat


def _band(ax, x, mean, ci, color, label, alpha, reward_range=None):
    low, high = mean - np.nan_to_num(ci), mean + np.nan_to_num(ci)
    if reward_range is not None:
        # With 2-3 seeds a t-interval can extend past what the env allows; the true mean cannot, so clip to the range.
        low, high = np.clip(low, *reward_range), np.clip(high, *reward_range)
    ax.plot(x, mean, color=color, label=label, solid_capstyle="round")
    ax.fill_between(x, low, high, color=color, alpha=alpha, linewidth=0)


def plot_learning_curves(curves, agent_name, interval, title, threshold=None, reward_range=None, baseline="baseline"):
    """Small multiples: each curriculum vs the baseline (mean evaluation return, shaded 95% CI over seeds)."""
    data = curves[curves["agent_name"] == agent_name]
    base = data[data["curriculum_name"] == baseline].sort_values("evaluation")
    curricula = [c for c in _ordered(data["curriculum_name"].unique()) if c != baseline]
    fig, axes = _grid(len(curricula))
    for ax, curriculum in zip(axes, curricula):
        run = data[data["curriculum_name"] == curriculum].sort_values("evaluation")
        if threshold is not None:
            ax.axhline(threshold, color=AXIS, linewidth=1)
            ax.annotate(f"threshold {threshold:g}", (0, threshold), xycoords=("axes fraction", "data"), xytext=(2, 2),
                        textcoords="offset points", fontsize=7, color=TEXT_SECONDARY)
        _band(ax, (base["evaluation"] + 1) * interval, base["mean"], base["ci"], BASELINE, "baseline", 0.18, reward_range)
        _band(ax, (run["evaluation"] + 1) * interval, run["mean"], run["ci"], ACCENT, curriculum, 0.22, reward_range)
        ax.set_title(curriculum, loc="left")
    # Outside the panels, so it never covers data or the threshold label.
    fig.legend(handles=[plt.Line2D([], [], color=ACCENT, label="curriculum (panel title)"),
                        plt.Line2D([], [], color=BASELINE, label="baseline")], loc="upper right", ncols=2, fontsize=9)
    fig.supxlabel("Training episodes", color=TEXT_SECONDARY)
    fig.supylabel("Evaluation return (target task)", color=TEXT_SECONDARY)
    fig.suptitle(f"{title}: learning curves, each curriculum vs baseline (shaded: 95% CI over seeds)", x=0.01, ha="left")
    return fig


def plot_schedules(curves, agent_name, interval, title, parameter_name, target):
    """Small multiples of the realised curriculum: the difficulty parameter during training."""
    data = curves[curves["agent_name"] == agent_name]
    curricula = _ordered(data["curriculum_name"].unique())
    fig, axes = _grid(len(curricula), panel_size=(3.2, 1.9))
    for ax, curriculum in zip(axes, curricula):
        run = data[data["curriculum_name"] == curriculum].sort_values("evaluation")
        ax.axhline(target, color=AXIS, linewidth=1)
        ax.plot((run["evaluation"] + 1) * interval, run["difficulty"], color=ACCENT, drawstyle="steps-post")
        ax.set_title(curriculum, loc="left")
    fig.supxlabel("Training episodes", color=TEXT_SECONDARY)
    fig.supylabel(parameter_name, color=TEXT_SECONDARY)
    fig.suptitle(f"{title}: curriculum schedules (gray line: target task used for evaluation)", x=0.01, ha="left")
    return fig


def plot_ranking(summary, agent_name, title, baseline="baseline"):
    """Curricula ranked by final return and by AUC: mean and 95% CI over seeds, baseline as reference line."""
    data = summary[summary["agent_name"] == agent_name]
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.38 * len(data) + 1.4), constrained_layout=True)
    for ax, metric in zip(axes, ("final_return", "auc")):
        ranked = data.sort_values(metric)
        y = np.arange(len(ranked))
        colors = [BASELINE if c == baseline else ACCENT for c in ranked["curriculum_name"]]
        base_value = data.loc[data["curriculum_name"] == baseline, metric]
        if len(base_value):
            ax.axvline(base_value.iloc[0], color=BASELINE, linewidth=1)
        ax.errorbar(ranked[metric], y, xerr=np.nan_to_num(ranked[f"{metric}_ci"]), fmt="none", ecolor=colors, elinewidth=2, capsize=0)
        ax.scatter(ranked[metric], y, color=colors, s=48, zorder=3, edgecolor="white", linewidth=2)
        labels = [f"{c}  ({v})" if v not in ("baseline", "no clear difference") else c
                  for c, v in zip(ranked["curriculum_name"], ranked[f"{metric}_verdict"])]
        ax.set_yticks(y, labels)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel(METRIC_LABELS[metric])
    fig.suptitle(f"{title}: curricula ranked (dot: mean over seeds, bar: 95% CI; gray: baseline)", x=0.01, ha="left")
    return fig


def plot_delta_heatmap(summary, metric, title, baseline="baseline"):
    """Difference to the baseline for every agent x curriculum. '*' marks a 95% CI that excludes zero."""
    data = summary[summary["curriculum_name"] != baseline]
    agents = sorted(data["agent_name"].unique())
    curricula = [c for c in _ordered(data["curriculum_name"].unique())]
    grid = data.pivot(index="curriculum_name", columns="agent_name", values=f"{metric}_vs_baseline").reindex(index=curricula, columns=agents)
    verdict = data.pivot(index="curriculum_name", columns="agent_name", values=f"{metric}_verdict").reindex(index=curricula, columns=agents)
    limit = np.nanmax(np.abs(grid.values)) or 1.0
    fig, ax = plt.subplots(figsize=(1.6 * len(agents) + 2.6, 0.42 * len(curricula) + 1.4), constrained_layout=True)
    image = ax.imshow(grid.values, cmap=DIVERGING, norm=TwoSlopeNorm(0, -limit, limit), aspect="auto")
    for i, curriculum in enumerate(curricula):
        for j, agent in enumerate(agents):
            value = grid.loc[curriculum, agent]
            if np.isnan(value):
                continue
            marker = "*" if verdict.loc[curriculum, agent] in ("better", "worse") else ""
            ink = "white" if abs(value) > 0.6 * limit else TEXT
            ax.text(j, i, f"{value:+.1f}{marker}", ha="center", va="center", color=ink, fontsize=9)
    ax.set_xticks(range(len(agents)), agents)
    ax.set_yticks(range(len(curricula)), curricula)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    bar = fig.colorbar(image, ax=ax, shrink=0.8)
    bar.set_label("curriculum - baseline", color=TEXT_SECONDARY)
    bar.outline.set_visible(False)
    ax.set_title(f"{title}: {METRIC_LABELS[metric].split(' (')[0].lower()} vs baseline\nblue better, red worse; * = 95% CI excludes 0",
                 loc="left", fontsize=10)
    return fig


def save(fig, env_name, name):
    out = pathlib.Path(__file__).resolve().parent.parent / "figures" / env_name / "comparison" / f"{name}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    return out
