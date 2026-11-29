import logging
import random

import gym
import numpy as np
import torch

from collections import deque

from tqdm import tqdm

from environments.rendering import Showcase, render_milestones
import environments.mountain_car.metrics as metrics
import environments.mountain_car.rl_methods as rl_methods

from env_variables import *

logger = logging.getLogger(__name__)


class CustomizedMountainCarEnv(gym.Wrapper):
    def __init__(self, env, max_steps=1000):
        super().__init__(env)
        self._max_episode_steps = max_steps
        self._elapsed_steps = 0

    def step(self, action):
        next_state, reward, done, _, info = self.env.step(action)
        self._elapsed_steps += 1
        if self._elapsed_steps >= self._max_episode_steps:
            truncated = True
        else:
            truncated = False
        return next_state, reward, done, truncated, info

    def reset(self, **kwargs):
        self._elapsed_steps = 0
        return self.env.reset(**kwargs)


env = CustomizedMountainCarEnv(gym.make('MountainCar-v0', render_mode='rgb_array'))
optimal_mean_reward = -110


def update_env_parameters(env, gravity=None, min_position=None, max_position=None, max_speed=None):
    if gravity is not None:
        env.unwrapped.gravity = gravity
    if min_position is not None:
        env.unwrapped.min_position = min_position
    if max_position is not None:
        env.unwrapped.max_position = max_position
    if max_speed is not None:
        env.unwrapped.max_speed = max_speed


def evaluate_agent(env, agent: rl_methods.Agent):
    rewards_per_episode = np.array([])
    successful_episodes = 0

    evaluation_interval = agent.hyperparameters['evaluation_interval']

    for _ in range(evaluation_interval):
        reward_per_episode = 0
        step_count = 0
        state, _ = env.reset()
        done, truncated = False, False
        while not done and not truncated:
            action, _ = agent.act(state, greedily=True)
            state, reward, done, truncated, _ = env.step(action)
            reward_per_episode += reward
            step_count += 1
        rewards_per_episode = np.append(rewards_per_episode, reward_per_episode)
        if reward_per_episode >= optimal_mean_reward:
            successful_episodes += 1

    mean_reward = rewards_per_episode.mean()
    std_reward = rewards_per_episode.std()
    total_reward = rewards_per_episode.sum()
    success_rate = successful_episodes / evaluation_interval

    return mean_reward, std_reward, total_reward, success_rate


SHAPING_SCALE = 1000


def velocity_potential(state):
    return SHAPING_SCALE * abs(state[1])


def safe_reward_shaping(time_reward, state, next_state, done, gamma):
    # Potential-based shaping F = gamma * phi(s') - phi(s) (Ng et al., 1999) preserves the optimal policy
    # only if gamma matches the agent's discount and the potential of a terminal state is zero.
    next_potential = 0.0 if done else velocity_potential(next_state)
    return time_reward + gamma * next_potential - velocity_potential(state)


def goal_oriented_reward_shaping():
    goal_position = 0.5
    mid_position = env.observation_space.low[0] + (env.observation_space.high[0] - env.observation_space.low[0]) / 2

    def reward_shaping(state):
        current_position = state[0]
        if current_position >= goal_position:
            return 0
        if current_position > mid_position:
            return (-1 / (mid_position - goal_position)) * (current_position - goal_position)
        return -1

    return reward_shaping


def train_agent(env, agent: rl_methods.Agent, curriculum, evaluation, total_evaluations, recent_rewards, progress=None):
    actions_taken = []
    adjustment_factors = []
    terminal_states = []
    episode_rewards = []
    episode_lengths = []

    total_episodes = agent.hyperparameters['total_episodes']
    evaluation_interval = agent.hyperparameters['evaluation_interval']

    for episode in range(evaluation_interval):
        if curriculum is not None:
            curriculum(
                env,
                evaluation,
                total_evaluations,
                **{
                    'aar': metrics.aar(episode_rewards, episode_lengths, adjustment_factors),
                    # Rolling window across evaluation blocks: a per-block list restarts empty (-> 0.0) every block.
                    'mean_reward': np.mean(recent_rewards) if len(recent_rewards) else 0.0
                }
            )

        state, _ = env.reset()
        done, truncated = False, False
        total_reward = 0
        length = 0

        # Difficulty is fixed within an episode: one adjustment factor per episode keeps it aligned with episode_rewards.
        global_episode = evaluation * evaluation_interval + episode
        adjustment_factors.append(metrics.adjustment_factor(env, global_episode, total_episodes))

        while not done and not truncated:
            action, props = agent.act(state, greedily=False)
            next_state, reward, done, truncated, _ = env.step(action)
            shaped_reward = safe_reward_shaping(reward, state, next_state, done, agent.hyperparameters['gamma'])
            agent.train(state, action, shaped_reward, next_state, done, props['log_prob'], truncated=truncated)
            state = next_state

            # Metrics and the teacher curriculum use the raw environment reward (their thresholds are on that scale).
            total_reward += reward
            length += 1

            actions_taken.append((action, props['is_exploratory']))
            terminal_states.append(done)

        episode_rewards.append(total_reward)
        episode_lengths.append(length)
        recent_rewards.append(total_reward)
        if progress is not None:
            progress.update(1)

    stability = np.std(episode_rewards)
    aar = metrics.aar(episode_rewards, episode_lengths, adjustment_factors)
    ses = metrics.ses(actions_taken, terminal_states)

    return agent, aar, ses, stability


def seed_everything(seed):
    """Seed global RNGs. Call before creating the agent: network weights / Q-tables are initialized in its constructor."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # Agents sample exploratory actions from the module-level env's action space.
    env.action_space.seed(seed)


def seed_envs(seed, *envs):
    for offset, seeded_env in enumerate(envs):
        # Subsequent reset() calls without a seed continue from this seeded RNG.
        seeded_env.reset(seed=seed + offset * 10_000)
        seeded_env.action_space.seed(seed + offset * 10_000)


def train_evaluate(agent: rl_methods.Agent, curriculum, use_render: bool = False, seed: int = 0, render_every: float = 0.1, render_fps: int = 60):
    """Train with the curriculum and evaluate on the target task after every block of training episodes.

    use_render: show one greedy episode in a game window (with a progress overlay) at the start and after every
    `render_every` fraction of training, played at `render_fps`. It runs in a separate env, so metrics and training are
    identical with or without it.
    """
    training_env = CustomizedMountainCarEnv(gym.make('MountainCar-v0', render_mode='rgb_array'))
    evaluation_env = CustomizedMountainCarEnv(gym.make('MountainCar-v0', render_mode='rgb_array'))
    showcase_env = CustomizedMountainCarEnv(gym.make('MountainCar-v0', render_mode='rgb_array')) if use_render else None

    seed_envs(seed, training_env, evaluation_env, *([showcase_env] if showcase_env is not None else []))
    agent.metadata['seed'] = seed
    agent.start_logging(seed)

    total_episodes = agent.hyperparameters['total_episodes']
    evaluation_interval = agent.hyperparameters['evaluation_interval']
    # print_interval: evaluations between checkpoints (progress is shown live by the bar, details at DEBUG level).
    print_interval = agent.hyperparameters['print_interval']

    total_evaluations = total_episodes // evaluation_interval
    recent_rewards = deque(maxlen=evaluation_interval)
    milestones = render_milestones(total_evaluations, render_every) if use_render else set()
    run_label = f"{agent.metadata['agent_name']}/{agent.metadata['curriculum_name']}/seed{seed}"
    showcase = Showcase(f"mountain_car · {run_label}", fps=render_fps) if use_render else None
    # One bar over training episodes: an evaluation block can take minutes (Boxing), episodes keep it moving.
    # disable=None turns the bar off when output is not a terminal (worker log files, tests).
    progress = tqdm(total=(total_evaluations + 1) * evaluation_interval, unit="episode", disable=None,
                    desc=f"{agent.metadata['agent_name']}/{agent.metadata['curriculum_name']}/seed{seed}")
    for evaluation in range(total_evaluations + 1):
        agent, aar, ses, learning_stability = train_agent(
            training_env, agent, curriculum, evaluation, total_evaluations, recent_rewards, progress)
        mean_reward, std_reward, total_reward, success_rate = evaluate_agent(evaluation_env, agent)
        difficulty = training_env.unwrapped.gravity
        epsilon = getattr(agent, 'epsilon', None)
        progress.set_postfix(eval=f"{evaluation + 1}/{total_evaluations + 1}", reward=f"{mean_reward:.1f}", difficulty=f"{difficulty:.4g}",
                             **({'eps': f"{epsilon:.3f}"} if epsilon is not None else {}))
        logger.debug(
            "Evaluation %d/%d: gravity=%.4g stability=%.3f aar=%.3f ses=%.3f mean_reward=%.3f std_reward=%.3f success_rate=%.2f epsilon=%s",
            evaluation, total_evaluations, difficulty, learning_stability, aar, ses, mean_reward, std_reward, success_rate,
            None if epsilon is None else round(epsilon, 5),
        )
        if evaluation in milestones and not showcase.closed:
            caption = (f"{run_label}   {evaluation / max(total_evaluations, 1):.0%} of training   "
                       f"(evaluation {evaluation}/{total_evaluations}, episode {(evaluation + 1) * evaluation_interval}/{(total_evaluations + 1) * evaluation_interval})")
            shown = showcase.play(showcase_env, agent, caption)
            if shown is not None:
                logger.info("Showcase at %.0f%% of training: return %.1f", 100 * evaluation / max(total_evaluations, 1), shown)
        if evaluation % print_interval == 0:
            agent.serialize_agent()
        agent.track_measurements(evaluation, difficulty, aar, ses, learning_stability, mean_reward, std_reward, total_reward, success_rate,
                                 train_return=float(np.mean(recent_rewards)))
    progress.close()

    agent.plot_measurements()
    agent.serialize_agent()
    agent.close()
    training_env.close()
    evaluation_env.close()
    if showcase is not None:
        showcase.close()
        showcase_env.close()
