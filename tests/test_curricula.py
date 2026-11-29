from types import SimpleNamespace

import gym
import numpy as np
import pytest

import environments.atari_games.boxing.experiments as boxing_experiments
import environments.cart_pole.experiments as cart_pole_experiments
import environments.mountain_car.experiments as mountain_car_experiments

# (experiments module, env factory, curriculum parameter reader, (easy start, target task)).
ENVS = {
    "cart_pole": (cart_pole_experiments, lambda: gym.make("CartPole-v1"), lambda env: env.unwrapped.length, (1.0, 0.5)),
    "mountain_car": (mountain_car_experiments, lambda: gym.make("MountainCar-v0"), lambda env: env.unwrapped.gravity, (0.00025, 0.0025)),
    "boxing": (boxing_experiments, lambda: gym.make("ALE/Boxing-v5", frameskip=4), lambda env: env.unwrapped._frameskip, (1, 4)),
}

SCHEDULED = ["one-pass", "root-p", "hard", "linear", "logarithmic", "logistic", "mixture", "polynomial", "transfer-learning"]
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
def test_target_is_the_evaluation_task(env_name):
    _, make_env, read_param, (_, target) = ENVS[env_name]
    assert read_param(make_env()) == pytest.approx(target)


@pytest.mark.parametrize("env_name", ENVS)
@pytest.mark.parametrize("curriculum_name", SCHEDULED)
def test_scheduled_curricula_move_monotonically_from_easy_to_target(env_name, curriculum_name):
    start, target = ENVS[env_name][3]
    direction = np.sign(target - start)
    values = _schedule(env_name, curriculum_name)

    assert np.all(values >= min(start, target) - 1e-12) and np.all(values <= max(start, target) + 1e-12), values
    assert np.all(direction * np.diff(values) >= -1e-12), f"not monotonic towards target: {values}"
    assert values[0] != pytest.approx(values[-1]), f"curriculum never progresses: {values}"
    assert values[-1] == pytest.approx(target), f"does not end on the target task: {values}"


@pytest.mark.parametrize("env_name", ENVS)
def test_anti_curriculum_goes_from_target_to_easy(env_name):
    start, target = ENVS[env_name][3]
    values = _schedule(env_name, "anti-curriculum")

    assert values[0] == pytest.approx(target)
    assert values[-1] == pytest.approx(start)


TEACHER_REWARDS = {"cart_pole": (0.0, 500.0), "mountain_car": (-1000.0, -110.0), "boxing": (-100.0, 100.0)}


@pytest.mark.parametrize("env_name", ENVS)
@pytest.mark.parametrize("performance", ["good", "bad"])
def test_teacher_moves_to_target_when_agent_does_well_and_back_when_it_struggles(env_name, performance):
    experiments, make_env, read_param, (start, target) = ENVS[env_name]
    min_reward, max_reward = TEACHER_REWARDS[env_name]
    curriculum = experiments.get_curriculum(_stub_agent("teacher-learning"))
    env = make_env()
    mean_reward = max_reward if performance == "good" else min_reward

    values = []
    for evaluation in range(TOTAL_EVALUATIONS * 2):
        curriculum(env, evaluation, TOTAL_EVALUATIONS, aar=0.0, mean_reward=mean_reward)
        values.append(read_param(env))

    assert values[-1] == pytest.approx(target if performance == "good" else start), values


@pytest.mark.parametrize("env_name", ENVS)
@pytest.mark.parametrize("curriculum_name", SCHEDULED + ["anti-curriculum", "teacher-learning", "baseline"])
def test_curricula_work_with_a_single_evaluation(env_name, curriculum_name):
    experiments, make_env, _, _ = ENVS[env_name]
    agent = SimpleNamespace(hyperparameters={"total_episodes": 1, "evaluation_interval": 1}, metadata={"curriculum_name": curriculum_name})
    curriculum = experiments.get_curriculum(agent)
    if curriculum is not None:
        env = make_env()
        for evaluation in range(2):
            curriculum(env, evaluation, 1, aar=0.0, mean_reward=0.0)


def test_unknown_curriculum_is_rejected():
    with pytest.raises(KeyError):
        cart_pole_experiments.get_curriculum(_stub_agent("linaer"))
