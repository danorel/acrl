"""Result tables for the notebooks and the README.

    python -m analysis.report            # print markdown results for every environment with datasets
    python -m analysis.report cart_pole  # one environment
    python -m analysis.report --readme   # write them into the README results block
"""
import sys

import numpy as np
import pandas as pd

from analysis import data, stats

ENVIRONMENTS = {
    # threshold: the env's "solved" level (gym spec) or, for Boxing, beating the opponent on average.
    # early_threshold: a "decent policy" level, used to measure how fast a usable policy appears.
    "cart_pole": dict(title="CartPole", threshold=475, early_threshold=200, reward_range=(0, 500), parameter="Pole half-length", target=0.5),
    "mountain_car": dict(title="MountainCar", threshold=-110, early_threshold=-200, reward_range=(-1000, 0), parameter="Gravity", target=0.0025),
    "boxing": dict(title="Boxing", threshold=0, early_threshold=-10, reward_range=(-100, 100), parameter="Frameskip", target=4),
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


def format_speed(env_name, df, config, agent_name):
    """Speed and stability table for one agent: mean over seeds, '*' = 95% Welch interval vs baseline excludes zero."""
    settings = ENVIRONMENTS[env_name]
    metrics = stats.speed_and_stability(df, lambda agent: data.evaluation_interval(config, agent),
                                        settings["early_threshold"], settings["threshold"])
    table = stats.compare_speed_to_baseline(metrics)
    table = table[table["agent_name"] == agent_name].set_index("curriculum_name").reindex(
        [c for c in data.CURRICULUM_ORDER if c in set(table["curriculum_name"])])

    def cell(row, metric, digits=0):
        if row[f"{metric}_reached"] == 0:
            return "never"
        text = f"{row[metric]:.{digits}f}" + ("*" if row[f"{metric}_significant"] else "")
        return text if row[f"{metric}_reached"] == row["seeds"] else f"{text} ({row[f'{metric}_reached']}/{row['seeds']} seeds)"

    return pd.DataFrame({
        f"episodes to {settings['early_threshold']:g}": [cell(r, "episodes_to_early") for _, r in table.iterrows()],
        f"episodes to {settings['threshold']:g}": [cell(r, "episodes_to_threshold") for _, r in table.iterrows()],
        "peak return": [cell(r, "peak") for _, r in table.iterrows()],
        "eval jumps (lower = smoother)": [cell(r, "volatility") for _, r in table.iterrows()],
        "train std (lower = smoother)": [cell(r, "train_stability") for _, r in table.iterrows()],
    }, index=table.index).rename_axis("curriculum")


def summarize(env_name, root=data.ROOT_DIR):
    df, config = data.load_datasets(env_name, root=root)
    settings = ENVIRONMENTS[env_name]
    metrics = stats.per_run_metrics(df, threshold=settings["threshold"])
    return df, config, stats.compare_to_baseline(metrics)


def markdown(env_name, root=data.ROOT_DIR):
    settings = ENVIRONMENTS[env_name]
    df, config, summary = summarize(env_name, root)
    lines = [f"<details><summary><b>{settings['title']}</b>: per-curriculum tables</summary>", ""]
    for agent in sorted(summary["agent_name"].unique()):
        agent_config = (config.get("agents") or {}).get(agent.replace("_", "-")) or (config.get("agents") or {}).get(agent) or {}
        seeds = summary.loc[summary["agent_name"] == agent, "seeds"].max()
        budget = agent_config.get("total_episodes", "default")
        lines += [f"**{agent}** ({budget} training episodes, {seeds} seeds, threshold {settings['threshold']})", ""]
        table = format_summary(summary, agent)[["curriculum", "final return", "Δ final vs baseline",
                                                "final verdict", "AUC", "Δ AUC vs baseline", "seeds reaching threshold"]]
        lines += [markdown_table(table), ""]
        better = summary[(summary["agent_name"] == agent) & (summary["final_return_verdict"] == "better")]["curriculum_name"].tolist()
        worse = summary[(summary["agent_name"] == agent) & (summary["final_return_verdict"] == "worse")]["curriculum_name"].tolist()
        lines += [f"Final return clearly better than baseline: {', '.join(better) or 'none'}; clearly worse: {', '.join(worse) or 'none'}.", ""]
    lines += ["</details>", ""]
    return "\n".join(lines)


README_MARKERS = ("<!-- results:start -->", "<!-- results:end -->")


def results_markdown(envs):
    sections = []
    for env_name in envs:
        try:
            sections.append(markdown(env_name))
        except (FileNotFoundError, ValueError):
            title = ENVIRONMENTS[env_name]["title"]
            sections.append(f"**{title}**: no results yet. Run `python -m scripts.run_experiments config/{env_name}.yaml`, "
                            f"then `python -m analysis.report --readme`.\n")
    return "\n".join(sections)


def write_readme(text, path=data.ROOT_DIR / "README.md"):
    """Replace the generated block between the results markers in the README."""
    readme = path.read_text()
    start, end = README_MARKERS
    if start not in readme or end not in readme:
        raise SystemExit(f"{path} has no {start} ... {end} block")
    head, rest = readme.split(start, 1)
    _, tail = rest.split(end, 1)
    path.write_text(f"{head}{start}\n{text}\n{end}{tail}")


def main():
    args = sys.argv[1:]
    to_readme = "--readme" in args
    envs = [a for a in args if a != "--readme"] or list(ENVIRONMENTS)
    text = results_markdown(envs)
    if to_readme:
        write_readme(text)
        print(f"README results updated for: {', '.join(envs)}")
    else:
        print(text)


if __name__ == "__main__":
    main()
