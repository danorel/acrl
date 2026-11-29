"""One TensorBoard layout for every run, whether logged live or rebuilt from datasets.

Runs:      runs/<env>/<agent>/<curriculum>/seed<k>   (agent names as on the CLI: dqn, ppo, q-learning)
Sections:  numbered so TensorBoard lists them in reading order; the x-axis is cumulative environment steps.
  1_eval        return, return std and success rate on the target task: what to watch
  2_curriculum  the curriculum parameter the agent is currently training on
  3_train       training-side metrics: return, stability, AAR, SES, epsilon
  4_loss        optimisation losses, logged every `log_interval` updates
HPARAMS tab: one row per run (env, agent, curriculum, seed) with its final return and AUC.
"""
import shutil

import numpy as np
from torch.utils.tensorboard import SummaryWriter

# Same definition as analysis.stats.per_run_metrics, so TensorBoard and the README tables agree.
FINAL_FRACTION = 0.2


class NullWriter:
    """Stands in until a run starts logging (e.g. an agent used directly in a test), so agents can always log."""

    def add_scalar(self, *args, **kwargs):
        pass

    def add_hparams(self, *args, **kwargs):
        pass

    def close(self):
        pass


def run_dir(runs_root, agent_name, curriculum_name, seed):
    return runs_root / agent_name / curriculum_name / f"seed{seed}"


def open_writer(runs_root, agent_name, curriculum_name, seed):
    path = run_dir(runs_root, agent_name, curriculum_name, seed)
    # A rerun of the same configuration replaces its curves instead of drawing on top of the old ones.
    shutil.rmtree(path, ignore_errors=True)
    return SummaryWriter(log_dir=str(path))


def log_evaluation(writer, step, *, mean_reward, std_reward, success_rate, difficulty,
                   train_return=None, learning_stability=None, aar=None, ses=None, epsilon=None):
    writer.add_scalar("1_eval/return", mean_reward, step)
    writer.add_scalar("1_eval/return_std", std_reward, step)
    writer.add_scalar("1_eval/success_rate", success_rate, step)
    writer.add_scalar("2_curriculum/difficulty", difficulty, step)
    for tag, value in (("3_train/return", train_return), ("3_train/stability", learning_stability),
                       ("3_train/aar", aar), ("3_train/ses", ses), ("3_train/epsilon", epsilon)):
        if value is not None and not np.isnan(value):
            writer.add_scalar(tag, value, step)


def log_summary(writer, env_name, agent_name, curriculum_name, seed, evaluation_returns):
    returns = np.asarray(evaluation_returns, dtype=float)
    if len(returns) == 0:
        return
    tail = returns[-max(1, int(np.ceil(len(returns) * FINAL_FRACTION))):]
    writer.add_hparams(
        {"env": env_name, "agent": agent_name, "curriculum": curriculum_name, "seed": int(seed)},
        {"summary/final_return": float(tail.mean()), "summary/auc": float(returns.mean())},
        run_name=".",  # keep the summary inside the run's own directory instead of a timestamped sub-run
    )
