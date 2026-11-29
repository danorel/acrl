import pandas as pd
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

import environments.cart_pole.environment as cart_pole
import environments.cart_pole.experiments as cart_pole_experiments
from environments.cart_pole import rl_methods
from scripts import rebuild_tensorboard


def _tags(run_dir):
    accumulator = EventAccumulator(str(run_dir))
    accumulator.Reload()
    return set(accumulator.Tags()["scalars"])


def test_live_run_uses_standard_name_and_sections():
    cart_pole.seed_everything(0)
    agent = cart_pole_experiments.get_agent("q-learning", "linear", hyperparameters={"total_episodes": 4, "evaluation_interval": 2})
    cart_pole.train_evaluate(agent=agent, curriculum=cart_pole_experiments.get_curriculum(agent), seed=7)

    run_dir = rl_methods.RUNS_DIR / "q-learning" / "linear" / "seed7"
    tags = _tags(run_dir)
    assert {"1_eval/return", "1_eval/success_rate", "2_curriculum/difficulty", "3_train/return", "3_train/epsilon"} <= tags
    assert not any(tag.startswith(("Performance/", "Loss/")) for tag in tags)
    assert set(agent.measurements["agent_name"]) == {"q-learning"}


def test_rerun_of_same_seed_replaces_the_run(tmp_path):
    from environments import tensorboard_logging
    first = tensorboard_logging.open_writer(tmp_path, "dqn", "baseline", 0)
    first.add_scalar("1_eval/return", 1.0, 0)
    first.close()
    second = tensorboard_logging.open_writer(tmp_path, "dqn", "baseline", 0)
    second.close()
    assert "1_eval/return" not in _tags(tmp_path / "dqn" / "baseline" / "seed0")


def test_rebuild_from_datasets(tmp_path):
    runs = tmp_path / "datasets" / "cart_pole" / "runs" / "dqn"
    runs.mkdir(parents=True)
    pd.DataFrame({"agent_name": "dqn", "curriculum_name": "linear", "seed": 1, "evaluation": [0, 1], "steps": [10, 20],
                  "difficulty": [1.0, 0.5], "aar": 0.5, "ses": 0.9, "learning_stability": 3.0, "mean_reward": [10.0, 30.0],
                  "std_reward": 1.0, "total_reward": 20.0, "success_rate": 0.0}).to_csv(runs / "linear__seed1.csv", index=False)

    assert rebuild_tensorboard.rebuild("cart_pole", root=tmp_path) == 1
    tags = _tags(tmp_path / "runs" / "cart_pole" / "dqn" / "linear" / "seed1")
    assert {"1_eval/return", "2_curriculum/difficulty", "3_train/stability"} <= tags
