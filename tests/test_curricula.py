from types import SimpleNamespace

import gym
import numpy as np
import pytest

import environments.atari_games.boxing.experiments as boxing_experiments
import environments.cart_pole.experiments as cart_pole_experiments
import environments.mountain_car.experiments as mountain_car_experiments

ENVS = {
    "cart_pole": (cart_pole_experiments, lambda: gym.make("CartPole-v1"), lambda env: env.unwrapped.length, (0.5, 1.0)),
    "mountain_car": (mountain_car_experiments, lambda: gym.make("MountainCar-v0"), lambda env: env.unwrapped.gravity, (0.00025, 0.0025)),
    "boxing": (boxing_experiments, lambda: gym.make("ALE/Boxing-v5", frameskip=4), lambda env: env.unwrapped._frameskip, (1, 10)),
}

INCREASING = ["one-pass", "root-p", "hard", "linear", "logarithmic", "logistic", "mixture", "polynomial", "transfer-learning"]
TOTAL_EVALUATIONS = 20


def _stub_agent(curriculum_name):
    return SimpleNamespace(
        hyperparameters={"total_episodes": TOTAL_EVALUATIONS * 10, "evaluation_interval": 10},
        metadata={"curriculum_name": curriculum_name},
    )


def _schedule(env_name, curriculum_name):
    experiments, make_env, read_param, _ = ENVS[env_name]
    curriculum = experiments.get_curriculum(_stub_agent(curriculum_name))
    env = make_env()
    values = []
    for evaluation in range(TOTAL_EVALUATIONS + 1):
        curriculum(env, evaluation, TOTAL_EVALUATIONS, aar=0.0, mean_reward=0.0)
        values.append(read_param(env))
    return np.array(values, dtype=float)


@pytest.mark.parametrize("env_name", ENVS)
@pytest.mark.parametrize("curriculum_name", INCREASING)
def test_increasing_curricula_span_range_monotonically(env_name, curriculum_name):
    low, high = ENVS[env_name][3]
    values = _schedule(env_name, curriculum_name)

    assert np.all(values >= low - 1e-12) and np.all(values <= high + 1e-12)
    assert np.all(np.diff(values) >= -1e-12), f"not monotonic: {values}"
    assert values[0] < values[-1], f"curriculum never progresses: {values}"
    if curriculum_name != "transfer-learning":  # transfer ends at its own target, not at the range max
        assert values[-1] == pytest.approx(high), f"does not reach the end of the range: {values}"


@pytest.mark.parametrize("env_name", ENVS)
def test_anti_curriculum_goes_from_high_to_low(env_name):
    low, high = ENVS[env_name][3]
    values = _schedule(env_name, "anti-curriculum")

    assert values[0] == pytest.approx(high)
    assert values[-1] == pytest.approx(low)
    assert np.all(np.diff(values) <= 1e-12)


TEACHER_REWARDS = {"cart_pole": (0.0, 500.0), "mountain_car": (-1000.0, -110.0), "boxing": (-100.0, 100.0)}


@pytest.mark.parametrize("env_name", ENVS)
@pytest.mark.parametrize("direction", ["up", "down"])
def test_teacher_moves_difficulty_towards_reward_target(env_name, direction):
    experiments, make_env, read_param, (low, high) = ENVS[env_name]
    min_reward, max_reward = TEACHER_REWARDS[env_name]
    curriculum = experiments.get_curriculum(_stub_agent("teacher-learning"))
    env = make_env()
    mean_reward = max_reward if direction == "up" else min_reward

    values = [read_param(env)]
    for evaluation in range(TOTAL_EVALUATIONS * 2):
        curriculum(env, evaluation, TOTAL_EVALUATIONS, aar=0.0, mean_reward=mean_reward)
        values.append(read_param(env))

    expected_end = high if direction == "up" else low
    assert values[-1] == pytest.approx(expected_end), values
