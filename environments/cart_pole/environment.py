import random

import gym
import numpy as np
import torch

from collections import deque

from tqdm import tqdm

import environments.cart_pole.metrics as metrics
import environments.cart_pole.rl_methods as rl_methods

from env_variables import *

env = gym.make('CartPole-v1', render_mode='rgb_array')
optimal_mean_reward = 500

def update_env_parameters(env, length=None, masscart=None, masspole=None, force_mag=None, gravity=None):
    unwrapped = env.unwrapped
    if length is not None:
        unwrapped.length = length
    if masscart is not None:
        unwrapped.masscart = masscart
    if masspole is not None:
        unwrapped.masspole = masspole
    if force_mag is not None:
        unwrapped.force_mag = force_mag
    if gravity is not None:
        unwrapped.gravity = gravity
    # CartPoleEnv caches these in __init__ and step() reads them, so they must follow the base parameters.
    unwrapped.total_mass = unwrapped.masspole + unwrapped.masscart
    unwrapped.polemass_length = unwrapped.masspole * unwrapped.length

def evaluate_agent(env, agent: rl_methods.Agent, use_render: bool = False):
    rewards_per_episode = np.array([])
    successful_episodes = 0

    evaluation_interval = agent.hyperparameters['evaluation_interval']

    for _ in range(evaluation_interval):
        reward_per_episode = 0
        step_count = 0
        state, _ = env.reset()
        done, truncated = False, False
        while not done and not truncated:
            if use_render:
                env.render()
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

def train_agent(env, agent: rl_methods.Agent, curriculum, evaluation, total_evaluations, recent_rewards):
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
            action, is_exploratory = agent.act(state, greedily=False)
            next_state, reward, done, truncated, _ = env.step(action)
            agent.train(state, action, reward, next_state, done)
            state = next_state

            total_reward += reward
            length += 1

            actions_taken.append((action, is_exploratory))
            terminal_states.append(done)

        episode_rewards.append(total_reward)
        episode_lengths.append(length)
        recent_rewards.append(total_reward)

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

def train_evaluate(agent: rl_methods.Agent, curriculum, use_render: bool = False, seed: int = 0):
    training_env = gym.make('CartPole-v1', render_mode='rgb_array')
    evaluation_env = gym.make('CartPole-v1', render_mode='human' if use_render else 'rgb_array')

    seed_envs(seed, training_env, evaluation_env)
    agent.metadata['seed'] = seed

    total_episodes = agent.hyperparameters['total_episodes']
    evaluation_interval = agent.hyperparameters['evaluation_interval']
    print_interval = agent.hyperparameters['print_interval']

    total_evaluations = total_episodes // evaluation_interval
    recent_rewards = deque(maxlen=evaluation_interval)
    for evaluation in tqdm(range(total_evaluations + 1)):
        agent, aar, ses, learning_stability = train_agent(training_env, agent, curriculum, evaluation, total_evaluations, recent_rewards)
        mean_reward, std_reward, total_reward, success_rate = evaluate_agent(evaluation_env, agent, use_render)
        if evaluation % print_interval == 0:
            print(f"Evaluation {evaluation} (Epsilon={round(agent.epsilon, 5)}):")
            print(f"\tTraining:\n \t\tPole Length: {round(training_env.unwrapped.length, 3)}\n \t\tStability: {round(learning_stability, 3)}")
            print(f"\tEvalution:\n \t\tAAR: {round(aar, 3)}\n \t\tSES: {round(ses, 3)}\n \t\tMean Reward: {round(mean_reward, 3)}\n \t\tStd Reward: {round(std_reward, 3)}")
            agent.serialize_agent()
        agent.track_measurements(evaluation, training_env.unwrapped.length, aar, ses, learning_stability, mean_reward, std_reward, total_reward, success_rate)

    agent.plot_measurements()
    agent.serialize_agent()
    agent.close()
    training_env.close()
    evaluation_env.close()