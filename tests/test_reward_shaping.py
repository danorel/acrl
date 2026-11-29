from collections import deque

import numpy as np
import pytest

import environments.mountain_car.environment as mountain_car


def test_shaping_is_potential_based_so_discounted_bonus_telescopes():
    """For potential-based shaping, sum_t gamma^t F_t = gamma^T phi(s_T) - phi(s_0) (= -phi(s_0) if terminal)."""
    rng = np.random.default_rng(0)
    gamma = 0.99
    states = [np.array([rng.uniform(-1.2, 0.5), rng.uniform(-0.07, 0.07)]) for _ in range(50)]

    discounted_bonus = 0.0
    for t, (state, next_state) in enumerate(zip(states[:-1], states[1:])):
        done = t == len(states) - 2
        bonus = mountain_car.safe_reward_shaping(0.0, state, next_state, done, gamma)
        discounted_bonus += gamma ** t * bonus

    assert discounted_bonus == pytest.approx(-mountain_car.velocity_potential(states[0]))


class _RecordingAgent:
    hyperparameters = {"total_episodes": 2, "evaluation_interval": 2, "gamma": 0.99}

    def __init__(self):
        self.train_rewards = []

    def act(self, state, greedily=False):
        return 2, {"log_prob": None, "is_exploratory": False}

    def train(self, state, action, reward, next_state, done, log_prob, truncated=False):
        self.train_rewards.append(reward)


def test_agent_trains_on_shaped_reward_while_curriculum_sees_raw_reward():
    env = mountain_car.CustomizedMountainCarEnv(mountain_car.gym.make("MountainCar-v0"))
    agent = _RecordingAgent()
    seen_mean_rewards = []

    def curriculum(env, evaluation, total_evaluations, **metrics):
        seen_mean_rewards.append(metrics["mean_reward"])

    mountain_car.train_agent(env, agent, curriculum, evaluation=0, total_evaluations=1, recent_rewards=deque(maxlen=2))

    first_episode_length = 1000  # always pushing right never reaches the goal, so the wrapper truncates at 1000
    assert seen_mean_rewards[1] == pytest.approx(-first_episode_length)
    assert not np.allclose(agent.train_rewards, -1.0)
