import random

import gym
import numpy as np
import torch

from collections import deque

from PIL import Image
from tqdm import tqdm

import environments.atari_games.boxing.metrics as metrics
import environments.atari_games.boxing.rl_methods as rl_methods

from env_variables import *

FRAME_SIZE = 42
FRAME_STACK = 4

class PreprocessFrame(gym.ObservationWrapper):
    """Grayscale + resize to FRAME_SIZE x FRAME_SIZE, kept as uint8 so replay memory stays small."""

    def __init__(self, env, size=FRAME_SIZE):
        super().__init__(env)
        self.size = size
        self.observation_space = gym.spaces.Box(low=0, high=255, shape=(size, size), dtype=np.uint8)

    def observation(self, observation):
        frame = Image.fromarray(observation).convert('L').resize((self.size, self.size), Image.BILINEAR)
        return np.asarray(frame, dtype=np.uint8)

def make_env(render_mode='rgb_array'):
    # A single frame hides motion (where the opponent is moving), so stack the last FRAME_STACK frames.
    env = gym.make('ALE/Boxing-v5', render_mode=render_mode, frameskip=4)
    return gym.wrappers.FrameStack(PreprocessFrame(env), FRAME_STACK)

env = make_env()
optimal_mean_reward = 100

def update_env_parameters(env, frame_skip=None):
    if frame_skip is not None:
        env.unwrapped._frameskip = int(frame_skip) 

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
            action, props = agent.act(state)
            next_state, reward, done, truncated, _ = env.step(action)
            agent.train(state, action, reward, next_state, done, props['log_prob'], truncated=truncated)
            state = next_state

            total_reward += reward
            length += 1

            actions_taken.append((action, props['is_exploratory']))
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
    training_env = make_env()
    evaluation_env = make_env(render_mode='human' if use_render else 'rgb_array')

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
            print(f"Evaluation {evaluation}:")
            print(f"\tTraining:\n \t\tFrameskip: {training_env.unwrapped._frameskip}\n \t\tStability: {round(learning_stability, 3)}")
            print(f"\tEvalution:\n \t\tAAR: {round(aar, 3)}\n \t\tSES: {round(ses, 3)}\n \t\tMean Reward: {round(mean_reward, 3)}\n \t\tStd Reward: {round(std_reward, 3)}")
            agent.serialize_agent()
        agent.track_measurements(evaluation, training_env.unwrapped._frameskip, aar, ses, learning_stability, mean_reward, std_reward, total_reward, success_rate)

    agent.plot_measurements()
    agent.serialize_agent()
    agent.close()
    training_env.close()
    evaluation_env.close()