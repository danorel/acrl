"""Rebuild TensorBoard logs from datasets/ in the standard layout (see environments/tensorboard_logging.py).

Every evaluation of every run is in datasets/<env>/runs/, so the evaluation, curriculum and training sections can be
recreated without retraining. Loss curves are not stored in datasets, so rebuilt runs have no 4_loss section.

    python -m scripts.rebuild_tensorboard            # all environments with datasets
    python -m scripts.rebuild_tensorboard cart_pole  # one environment
"""
import pathlib
import shutil
import sys

import pandas as pd

from environments import tensorboard_logging

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
ENV_PATHS = {"cart_pole": "cart_pole", "mountain_car": "mountain_car", "boxing": "atari_games/boxing"}


def rebuild(env_name, root=ROOT_DIR):
    runs_root = root / "runs" / ENV_PATHS[env_name]
    run_csvs = sorted((root / "datasets" / ENV_PATHS[env_name] / "runs").glob("*/*.csv"))
    if not run_csvs:
        return 0
    shutil.rmtree(runs_root, ignore_errors=True)  # replace everything, including logs in older layouts
    for path in run_csvs:
        run = pd.read_csv(path).sort_values("evaluation")
        agent, curriculum, seed = run["agent_name"].iloc[0], run["curriculum_name"].iloc[0], int(run["seed"].iloc[0])
        writer = tensorboard_logging.open_writer(runs_root, agent, curriculum, seed)
        for row in run.itertuples():
            tensorboard_logging.log_evaluation(
                writer, int(row.steps), mean_reward=row.mean_reward, std_reward=row.std_reward, success_rate=row.success_rate,
                difficulty=row.difficulty, learning_stability=row.learning_stability, aar=row.aar, ses=row.ses)
        tensorboard_logging.log_summary(writer, env_name, agent, curriculum, seed, run["mean_reward"])
        writer.close()
    return len(run_csvs)


def main():
    for env_name in sys.argv[1:] or list(ENV_PATHS):
        count = rebuild(env_name)
        print(f"{env_name}: {'rebuilt %d runs in runs/%s' % (count, ENV_PATHS[env_name]) if count else 'no datasets, skipped'}")


if __name__ == "__main__":
    main()
