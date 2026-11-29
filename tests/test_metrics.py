from collections import deque

import gym
import numpy as np
import pytest

import environments.cart_pole.environment as cart_pole
import environments.cart_pole.metrics as cart_pole_metrics


class _EpisodeRecordingAgent:
    """Always pushes left; records per-episode lengths so expected metrics can be recomputed."""

    hyperparameters = {"total_episodes": 30, "evaluation_interval": 3}

    def __init__(self):
        self.lengths, self._length = [], 0

    def act(self, state, greedily=False):
        return 0, False

    def train(self, state, action, reward, next_state, done):
        self._length += 1
        if done:
            self.lengths.append(self._length)
            self._length = 0


def test_aar_pairs_each_episode_with_its_own_adjustment_factor():
    env = gym.make("CartPole-v1")
    cart_pole.update_env_parameters(env, length=0.7)
    agent = _EpisodeRecordingAgent()
    evaluation, interval, total = 4, agent.hyperparameters["evaluation_interval"], agent.hyperparameters["total_episodes"]

    _, aar, _, _ = cart_pole.train_agent(env, agent, None, evaluation, total // interval, deque(maxlen=interval))

    # Reward is +1 per step, so reward / length == 1 and AAR is the mean per-episode factor at the *global* episode index.
    factors = [cart_pole_metrics.adjustment_factor(env, evaluation * interval + i, total) for i in range(interval)]
    assert len(agent.lengths) == interval
    assert aar == pytest.approx(np.mean(factors))


def test_teacher_sees_rewards_from_previous_evaluation_blocks():
    env = gym.make("CartPole-v1")
    agent = _EpisodeRecordingAgent()
    recent_rewards = deque(maxlen=agent.hyperparameters["evaluation_interval"])
    seen = []

    def curriculum(env, evaluation, total_evaluations, **metrics):
        seen.append(metrics["mean_reward"])

    cart_pole.train_agent(env, agent, curriculum, 0, 10, recent_rewards)
    cart_pole.train_agent(env, agent, curriculum, 1, 10, recent_rewards)

    first_call_of_second_block = seen[agent.hyperparameters["evaluation_interval"]]
    assert first_call_of_second_block == pytest.approx(np.mean(agent.lengths[:3]))
