"""Per-run metrics and seed-level statistics for comparing curricula.

Seeds are the unit of replication: every statistic is computed per run (agent x curriculum x seed) first and only
then aggregated over seeds. With few seeds, confidence intervals use the t distribution (a bootstrap over 2-5 values
understates uncertainty).
"""
import numpy as np
import pandas as pd

# Two-sided 95% Student-t critical values; intermediate df are interpolated linearly in 1/df.
_T_975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
          12: 2.179, 15: 2.131, 20: 2.086, 30: 2.042, 60: 2.000, 120: 1.980}


def t_critical(df):
    """95% two-sided t critical value for (possibly fractional, Welch) degrees of freedom."""
    if not np.isfinite(df) or df > 120:
        return 1.96
    df = max(df, 1.0)
    keys = sorted(_T_975)
    if df in _T_975:
        return _T_975[df]
    upper = next(k for k in keys if k > df)
    lower = max(k for k in keys if k < df)
    weight = (1 / lower - 1 / df) / (1 / lower - 1 / upper)
    return _T_975[lower] + weight * (_T_975[upper] - _T_975[lower])


def mean_ci(values):
    """Mean and 95% CI half-width over seeds. Half-width is NaN for a single seed (no spread to estimate)."""
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    n = len(values)
    if n == 0:
        return np.nan, np.nan
    if n == 1:
        return values[0], np.nan
    return values.mean(), t_critical(n - 1) * values.std(ddof=1) / np.sqrt(n)


def welch_diff_ci(a, b):
    """Mean difference a - b with a 95% Welch t interval half-width (unequal variances)."""
    a, b = (np.asarray(x, dtype=float) for x in (a, b))
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    diff = a.mean() - b.mean() if len(a) and len(b) else np.nan
    if len(a) < 2 or len(b) < 2:
        return diff, np.nan
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    if se == 0:
        return diff, 0.0
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    return diff, t_critical(df) * se


def per_run_metrics(df, threshold, final_fraction=0.2):
    """One row per (agent, curriculum, seed) with the metrics used for comparison.

    final_return  mean evaluation reward over the last `final_fraction` of evaluations (final performance)
    auc           mean evaluation reward over all evaluations (area under the learning curve per evaluation;
                  every curriculum gets the same episode budget, so this measures learning speed + final level)
    first_hit     first evaluation whose mean reward reaches `threshold` (NaN if never reached)
    success_rate  mean success rate over the final evaluations
    """
    rows = []
    for (agent, curriculum, seed), run in df.groupby(["agent_name", "curriculum_name", "seed"]):
        run = run.sort_values("evaluation")
        tail = run.tail(max(1, int(np.ceil(len(run) * final_fraction))))
        hits = run.loc[run["mean_reward"] >= threshold, "evaluation"]
        rows.append({
            "agent_name": agent,
            "curriculum_name": curriculum,
            "seed": seed,
            "final_return": tail["mean_reward"].mean(),
            "auc": run["mean_reward"].mean(),
            "first_hit": hits.iloc[0] if len(hits) else np.nan,
            "success_rate": tail["success_rate"].mean(),
            "total_steps": run["steps"].iloc[-1],
        })
    return pd.DataFrame(rows)


def compare_to_baseline(metrics, baseline="baseline"):
    """Per agent x curriculum: mean +/- 95% CI of each metric over seeds and the difference to the baseline."""
    rows = []
    for agent, agent_metrics in metrics.groupby("agent_name"):
        base = agent_metrics[agent_metrics["curriculum_name"] == baseline]
        for curriculum, group in agent_metrics.groupby("curriculum_name"):
            row = {"agent_name": agent, "curriculum_name": curriculum, "seeds": group["seed"].nunique()}
            for metric in ("final_return", "auc", "success_rate"):
                row[metric], row[f"{metric}_ci"] = mean_ci(group[metric])
            for metric in ("final_return", "auc"):
                row[f"{metric}_vs_baseline"], row[f"{metric}_vs_baseline_ci"] = welch_diff_ci(group[metric], base[metric])
            row["reached_threshold"] = f"{group['first_hit'].notna().sum()}/{len(group)}"
            row["first_hit"] = group["first_hit"].mean()
            row["total_steps"] = group["total_steps"].mean()
            rows.append(row)
    summary = pd.DataFrame(rows)
    # A difference is called out only when its 95% CI excludes zero.
    for metric in ("final_return", "auc"):
        diff, ci = summary[f"{metric}_vs_baseline"], summary[f"{metric}_vs_baseline_ci"]
        summary[f"{metric}_verdict"] = np.select([ci.isna(), diff - ci > 0, diff + ci < 0],
                                                 ["n/a (1 seed)", "better", "worse"], default="no clear difference")
        summary.loc[summary["curriculum_name"] == baseline, f"{metric}_verdict"] = "baseline"
    return summary.sort_values(["agent_name", "final_return"], ascending=[True, False]).reset_index(drop=True)


def speed_and_stability(df, config_intervals, early_threshold, threshold):
    """Per run: how fast a good policy appears and how noisy training is.

    episodes_to_early / episodes_to_threshold  training episodes until the first evaluation reaching the level (NaN if never)
    peak            best evaluation return of the run
    volatility      mean absolute change of evaluation return between consecutive evaluations (lower = smoother)
    train_stability mean std of training returns within an evaluation block (lower = smoother)
    """
    rows = []
    for (agent, curriculum, seed), run in df.groupby(["agent_name", "curriculum_name", "seed"]):
        run = run.sort_values("evaluation")
        returns = run["mean_reward"].to_numpy()
        episodes = (run["evaluation"].to_numpy() + 1) * config_intervals(agent)

        def first(level):
            hit = returns >= level
            return episodes[np.argmax(hit)] if hit.any() else np.nan

        rows.append({"agent_name": agent, "curriculum_name": curriculum, "seed": seed,
                     "episodes_to_early": first(early_threshold), "episodes_to_threshold": first(threshold),
                     "peak": returns.max(), "volatility": np.abs(np.diff(returns)).mean() if len(returns) > 1 else np.nan,
                     "train_stability": run["learning_stability"].mean()})
    return pd.DataFrame(rows)


SPEED_METRICS = ("episodes_to_early", "episodes_to_threshold", "peak", "volatility", "train_stability")


def compare_speed_to_baseline(metrics, baseline="baseline"):
    """Mean over seeds (seeds that never reach a level are excluded from its mean and counted separately)."""
    rows = []
    for agent, agent_metrics in metrics.groupby("agent_name"):
        base = agent_metrics[agent_metrics["curriculum_name"] == baseline]
        for curriculum, group in agent_metrics.groupby("curriculum_name"):
            row = {"agent_name": agent, "curriculum_name": curriculum, "seeds": group["seed"].nunique()}
            for metric in SPEED_METRICS:
                row[metric], row[f"{metric}_ci"] = mean_ci(group[metric])
                row[f"{metric}_reached"] = int(group[metric].notna().sum())
                diff, ci = welch_diff_ci(group[metric], base[metric])
                row[f"{metric}_significant"] = curriculum != baseline and not np.isnan(ci) and abs(diff) > ci
            rows.append(row)
    return pd.DataFrame(rows)


def learning_curves(df):
    """Mean +/- 95% CI of evaluation reward over seeds at every evaluation, per agent x curriculum."""
    rows = []
    for (agent, curriculum, evaluation), group in df.groupby(["agent_name", "curriculum_name", "evaluation"]):
        mean, ci = mean_ci(group["mean_reward"])
        rows.append({"agent_name": agent, "curriculum_name": curriculum, "evaluation": evaluation,
                     "mean": mean, "ci": ci, "difficulty": group["difficulty"].mean(), "steps": group["steps"].mean()})
    return pd.DataFrame(rows)
