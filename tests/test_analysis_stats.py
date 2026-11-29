import numpy as np
import pandas as pd
import pytest

from analysis import stats


def test_t_critical_matches_table_and_interpolates_monotonically():
    assert stats.t_critical(2) == pytest.approx(4.303)
    assert stats.t_critical(1000) == pytest.approx(1.96)
    assert stats.t_critical(2) > stats.t_critical(2.5) > stats.t_critical(3)
    assert stats.t_critical(11) == pytest.approx(2.2, abs=0.01)  # true value 2.201


def test_mean_ci_uses_t_distribution():
    mean, half_width = stats.mean_ci([1.0, 2.0, 3.0])
    assert mean == pytest.approx(2.0)
    assert half_width == pytest.approx(4.303 * 1.0 / np.sqrt(3))


def test_mean_ci_single_seed_has_no_interval():
    mean, half_width = stats.mean_ci([5.0])
    assert mean == 5.0 and np.isnan(half_width)


def test_welch_difference_and_degenerate_zero_variance():
    diff, half_width = stats.welch_diff_ci([3.0, 3.0], [1.0, 1.0])
    assert diff == pytest.approx(2.0) and half_width == 0.0
    diff, half_width = stats.welch_diff_ci([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert diff == pytest.approx(0.0) and half_width > 0


def _runs(curriculum, rewards_per_seed):
    rows = []
    for seed, rewards in enumerate(rewards_per_seed):
        for evaluation, reward in enumerate(rewards):
            rows.append(dict(agent_name="dqn", curriculum_name=curriculum, seed=seed, evaluation=evaluation,
                             mean_reward=reward, success_rate=float(reward >= 10), steps=100 * (evaluation + 1), difficulty=0.5))
    return rows


def test_per_run_metrics_and_baseline_verdicts():
    df = pd.DataFrame(
        _runs("baseline", [[0, 0, 0, 0, 1], [0, 0, 0, 0, 2], [0, 0, 0, 0, 3]])
        + _runs("linear", [[0, 5, 10, 10, 11], [0, 6, 10, 10, 12], [0, 4, 10, 10, 13]])
        + _runs("polynomial", [[0, 0, 0, 0, 1], [0, 0, 0, 0, 2], [0, 0, 0, 0, 3]])
    )
    metrics = stats.per_run_metrics(df, threshold=10, final_fraction=0.2)

    linear_seed0 = metrics.query("curriculum_name == 'linear' and seed == 0").iloc[0]
    assert linear_seed0.final_return == 11  # last 20% of 5 evaluations = the last one
    assert linear_seed0.auc == pytest.approx(np.mean([0, 5, 10, 10, 11]))
    assert linear_seed0.first_hit == 2
    assert metrics.query("curriculum_name == 'baseline'").first_hit.isna().all()

    summary = stats.compare_to_baseline(metrics).set_index("curriculum_name")
    assert summary.loc["linear", "final_return_verdict"] == "better"
    assert summary.loc["polynomial", "final_return_verdict"] == "no clear difference"
    assert summary.loc["baseline", "final_return_verdict"] == "baseline"
    assert summary.loc["linear", "reached_threshold"] == "3/3"


def test_learning_curves_aggregate_over_seeds():
    df = pd.DataFrame(_runs("linear", [[0, 2], [0, 4]]))
    curves = stats.learning_curves(df)
    assert curves.query("evaluation == 1").iloc[0]["mean"] == pytest.approx(3.0)


def test_write_readme_replaces_only_the_generated_block(tmp_path):
    from analysis import report

    readme = tmp_path / "README.md"
    readme.write_text("intro\n<!-- results:start -->\nold\n<!-- results:end -->\noutro\n")
    report.write_readme("new tables", readme)
    assert readme.read_text() == "intro\n<!-- results:start -->\nnew tables\n<!-- results:end -->\noutro\n"


def test_single_seed_has_no_verdict():
    df = pd.DataFrame(_runs("baseline", [[0, 1]]) + _runs("linear", [[0, 9]]))
    summary = stats.compare_to_baseline(stats.per_run_metrics(df, threshold=10)).set_index("curriculum_name")
    assert summary.loc["linear", "final_return_verdict"] == "n/a (1 seed)"


def test_speed_and_stability_metrics():
    df = pd.DataFrame(_runs("baseline", [[0, 4, 8], [0, 2, 12]]) + _runs("linear", [[5, 10, 10], [6, 11, 11]]))
    df["learning_stability"] = 1.0
    metrics = stats.speed_and_stability(df, lambda agent: 10, early_threshold=5, threshold=10).set_index(["curriculum_name", "seed"])
    assert metrics.loc[("linear", 0), "episodes_to_early"] == 10      # reached at evaluation 0 -> 10 episodes
    assert metrics.loc[("baseline", 0), "episodes_to_threshold"] != metrics.loc[("baseline", 0), "episodes_to_threshold"]  # never: NaN
    assert metrics.loc[("baseline", 1), "episodes_to_threshold"] == 30
    assert metrics.loc[("linear", 0), "volatility"] == pytest.approx(2.5)  # |10-5| and |10-10|
    table = stats.compare_speed_to_baseline(metrics.reset_index()).set_index("curriculum_name")
    assert table.loc["baseline", "episodes_to_threshold_reached"] == 1
