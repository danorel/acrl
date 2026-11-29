"""Result tables for the notebooks and the README.

    python -m analysis.report            # markdown results for every environment with datasets
    python -m analysis.report cart_pole  # one environment
"""
import sys

import numpy as np
import pandas as pd

from analysis import data, stats

ENVIRONMENTS = {
    # threshold: the env's "solved" level (gym spec) or, for Boxing, beating the opponent on average.
    "cart_pole": dict(title="CartPole", threshold=475, reward_range=(0, 500), parameter="Pole half-length", target=0.5),
    "mountain_car": dict(title="MountainCar", threshold=-110, reward_range=(-1000, 0), parameter="Gravity", target=0.0025),
    "boxing": dict(title="Boxing", threshold=0, reward_range=(-100, 100), parameter="Frameskip", target=4),
}


def _pm(mean, ci, digits=1):
    if np.isnan(mean):
        return "–"
    return f"{mean:.{digits}f}" if np.isnan(ci) else f"{mean:.{digits}f} ± {ci:.{digits}f}"


def _signed(mean, ci, digits=1):
    if np.isnan(mean):
        return "–"
    return f"{mean:+.{digits}f}" if np.isnan(ci) else f"{mean:+.{digits}f} ± {ci:.{digits}f}"


def markdown_table(frame):
    header = "| " + " | ".join(map(str, frame.columns)) + " |"
    divider = "|" + "|".join("---" for _ in frame.columns) + "|"
    body = ["| " + " | ".join(map(str, row)) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([header, divider, *body])


def format_summary(summary, agent_name):
    """Human-readable comparison table for one agent: mean ± 95% CI over seeds, difference to baseline, verdict."""
    rows = summary[summary["agent_name"] == agent_name]
    is_baseline = rows["curriculum_name"] == "baseline"
    table = pd.DataFrame({
        "curriculum": rows["curriculum_name"],
        "seeds": rows["seeds"],
        "final return": [_pm(m, c) for m, c in zip(rows["final_return"], rows["final_return_ci"])],
        "Δ final vs baseline": [_signed(m, c) for m, c in zip(rows["final_return_vs_baseline"], rows["final_return_vs_baseline_ci"])],
        "final verdict": rows["final_return_verdict"],
        "AUC": [_pm(m, c) for m, c in zip(rows["auc"], rows["auc_ci"])],
        "Δ AUC vs baseline": [_signed(m, c) for m, c in zip(rows["auc_vs_baseline"], rows["auc_vs_baseline_ci"])],
        "AUC verdict": rows["auc_verdict"],
        "seeds reaching threshold": rows["reached_threshold"],
    })
    # The baseline's difference to itself carries no information.
    table.loc[is_baseline.values, ["Δ final vs baseline", "Δ AUC vs baseline", "final verdict", "AUC verdict"]] = "–"
    table.loc[is_baseline.values, "curriculum"] = "**baseline**"
    return table.reset_index(drop=True)


def summarize(env_name, root=data.ROOT_DIR):
    df, config = data.load_datasets(env_name, root=root)
    settings = ENVIRONMENTS[env_name]
    metrics = stats.per_run_metrics(df, threshold=settings["threshold"])
    return df, config, stats.compare_to_baseline(metrics)


def markdown(env_name, root=data.ROOT_DIR):
    settings = ENVIRONMENTS[env_name]
    df, config, summary = summarize(env_name, root)
    lines = [f"### {settings['title']}", ""]
    for agent in sorted(summary["agent_name"].unique()):
        agent_config = (config.get("agents") or {}).get(agent.replace("_", "-")) or (config.get("agents") or {}).get(agent) or {}
        seeds = summary.loc[summary["agent_name"] == agent, "seeds"].max()
        budget = agent_config.get("total_episodes", "default")
        lines += [f"**{agent}** ({budget} training episodes, {seeds} seeds, threshold {settings['threshold']})", ""]
        table = format_summary(summary, agent)[["curriculum", "final return", "Δ final vs baseline", "final verdict", "AUC", "Δ AUC vs baseline", "seeds reaching threshold"]]
        lines += [markdown_table(table), ""]
        better = summary[(summary["agent_name"] == agent) & (summary["final_return_verdict"] == "better")]["curriculum_name"].tolist()
        worse = summary[(summary["agent_name"] == agent) & (summary["final_return_verdict"] == "worse")]["curriculum_name"].tolist()
        lines += [f"Final return clearly better than baseline: {', '.join(better) or 'none'}; clearly worse: {', '.join(worse) or 'none'}.", ""]
    return "\n".join(lines)


def main():
    envs = sys.argv[1:] or list(ENVIRONMENTS)
    for env_name in envs:
        try:
            print(markdown(env_name))
        except (FileNotFoundError, ValueError) as error:
            print(f"### {ENVIRONMENTS[env_name]['title']}\n\nNo results: {error}\n")


if __name__ == "__main__":
    main()
