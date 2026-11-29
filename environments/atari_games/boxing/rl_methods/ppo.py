import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import logging
import pathlib
import numpy as np
from collections import namedtuple
import environments.atari_games.boxing.environment as boxing_env
import environments.atari_games.boxing.rl_methods as boxing_rl

agent_name = pathlib.Path(__file__).resolve().stem

logger = logging.getLogger(__name__)

device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

Transition = namedtuple('Transition', ('state', 'action', 'reward', 'next_state', 'done', 'truncated', 'log_prob'))


def add_gradient_logging(model, threshold=1e-6):
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            def hook_function(grad, name=name):
                grad_norm = grad.norm().item()
                if grad_norm < threshold:
                    logger.debug("Vanishing grad detected for %s: %s", name, grad_norm)

            parameter.register_hook(hook_function)


def compute_gae(rewards, values, next_values, dones, episode_ends, gamma, gae_lambda):
    """Generalized Advantage Estimation over a rollout stored in collection order.

    dones: episode terminated -> no bootstrap from next_values.
    episode_ends: terminated or truncated -> the advantage recursion must not leak into the next episode.
    """
    advantages = torch.zeros_like(rewards)
    gae = 0.0
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * next_values[t] * (1 - dones[t]) - values[t]
        gae = delta + gamma * gae_lambda * (1 - episode_ends[t]) * gae
        advantages[t] = gae
    returns = advantages + values
    return advantages, returns


def layer_init(layer, std=np.sqrt(2), bias=0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias)
    return layer


class PPONetwork(nn.Module):
    def __init__(self, action_size):
        super(PPONetwork, self).__init__()

        # Orthogonal init with a small actor gain (as in CleanRL) starts from a near-uniform policy.
        self.conv1 = layer_init(nn.Conv2d(boxing_env.FRAME_STACK, 16, kernel_size=8, stride=4))
        self.conv2 = layer_init(nn.Conv2d(16, 32, kernel_size=4, stride=2))
        self.conv3 = layer_init(nn.Conv2d(32, 32, kernel_size=3, stride=1))

        def conv2d_output_size(input_size, kernel_size, stride, padding=0):
            output_size = (input_size - kernel_size + 2 * padding) // stride + 1
            return output_size

        h, w = boxing_env.FRAME_SIZE, boxing_env.FRAME_SIZE
        h = conv2d_output_size(h, kernel_size=8, stride=4)
        w = conv2d_output_size(w, kernel_size=8, stride=4)
        h = conv2d_output_size(h, kernel_size=4, stride=2)
        w = conv2d_output_size(w, kernel_size=4, stride=2)
        h = conv2d_output_size(h, kernel_size=3, stride=1)
        w = conv2d_output_size(w, kernel_size=3, stride=1)

        self.linear_input_size = h * w * 32
        self.actor_fc = layer_init(nn.Linear(self.linear_input_size, action_size), std=0.01)
        self.critic_fc = layer_init(nn.Linear(self.linear_input_size, 1), std=1.0)

    def forward(self, state):
        x = F.relu(self.conv1(state))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = x.view(x.size(0), -1)

        # Logits (not softmax probabilities) keep log-probabilities numerically stable.
        logits = self.actor_fc(x)
        values = self.critic_fc(x).squeeze(-1)

        return logits, values


class PPOAgent(boxing_rl.Agent):
    # Defaults follow CleanRL's PPO for Atari (Huang et al., 2022).
    DEFAULT_HYPERPARAMETERS = {
        "total_episodes": 50,
        "alpha": 0.00025,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_epsilon": 0.1,
        "rollout_length": 1024,
        "update_epochs": 4,
        "minibatch_size": 256,
        "entropy_coef": 0.01,
        "value_coef": 0.5,
        "max_grad_norm": 0.5,
        "print_interval": 1,
        "evaluation_interval": 5,
        'log_interval': 1,
    }

    def __init__(self, curriculum_name, use_pretrained: bool = False, hyperparameters: dict = None):
        super().__init__(agent_name, curriculum_name)
        self.device = device
        logger.debug("Device: %s", self.device)
        self.hyperparameters = dict(self.DEFAULT_HYPERPARAMETERS)
        self.apply_hyperparameter_overrides(hyperparameters)
        self.hyperparameter_path = f"alpha-{self.hyperparameters['alpha']}_gamma-{self.hyperparameters['gamma']}_episodes-{self.hyperparameters['total_episodes']}"
        self.model = PPONetwork(boxing_env.env.action_space.n).to(self.device)
        if use_pretrained:
            self.deserialize_agent()
        else:
            self.refresh_agent()
        # On-policy: holds only transitions collected by the current policy and is cleared after every update.
        self.rollout = []
        self.updates_count = 0
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.hyperparameters['alpha'], eps=1e-5)

    def preprocess_batch(self, states):
        # Frames are stored as uint8 (FRAME_STACK, FRAME_SIZE, FRAME_SIZE); scale to [0, 1] only for the network.
        return torch.as_tensor(np.stack([np.asarray(state) for state in states]), device=self.device).float() / 255.0

    def act(self, state, greedily: bool = False):
        with torch.no_grad():
            logits, _ = self.model(self.preprocess_batch([state]))
        dist = torch.distributions.Categorical(logits=logits)
        greedy_action = logits.argmax(dim=-1)
        action = greedy_action if greedily else dist.sample()
        log_prob = dist.log_prob(action)
        # For SES, a sampled action that deviates from the greedy one counts as exploratory.
        is_exploratory = bool(action.item() != greedy_action.item())
        return action.item(), dict(is_exploratory=is_exploratory, log_prob=log_prob.item())

    def train(self, prev_state, action, reward, next_state, done, log_prob, truncated=False):
        self.steps_count += 1
        # FrameStack returns LazyFrames; materialize to a compact uint8 array before storing.
        self.rollout.append(Transition(np.asarray(prev_state), action, reward, np.asarray(next_state), done, truncated, log_prob))
        if len(self.rollout) >= self.hyperparameters['rollout_length']:
            self.update()
            self.rollout = []

    def update(self):
        states, actions, rewards, next_states, dones, truncateds, log_probs = zip(*self.rollout)
        state_batch = self.preprocess_batch(states)
        next_state_batch = self.preprocess_batch(next_states)
        action_batch = torch.as_tensor(actions, dtype=torch.long, device=self.device)
        reward_batch = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
        done_batch = torch.as_tensor(dones, dtype=torch.float32, device=self.device)
        episode_end_batch = torch.as_tensor(np.logical_or(dones, truncateds), dtype=torch.float32, device=self.device)
        old_log_prob_batch = torch.as_tensor(log_probs, dtype=torch.float32, device=self.device)

        # Advantages and returns are fixed targets for this update: computed once, without gradients.
        with torch.no_grad():
            _, values = self.model(state_batch)
            _, next_values = self.model(next_state_batch)
            advantages, returns = compute_gae(reward_batch, values, next_values, done_batch, episode_end_batch,
                                              self.hyperparameters['gamma'], self.hyperparameters['gae_lambda'])

        rollout_size = len(self.rollout)
        minibatch_size = self.hyperparameters['minibatch_size']
        for _ in range(self.hyperparameters['update_epochs']):
            permutation = torch.randperm(rollout_size, device=self.device)
            for start in range(0, rollout_size, minibatch_size):
                index = permutation[start:start + minibatch_size]
                logits, new_values = self.model(state_batch[index])
                dist = torch.distributions.Categorical(logits=logits)
                new_log_probs = dist.log_prob(action_batch[index])

                minibatch_advantages = advantages[index]
                minibatch_advantages = (minibatch_advantages - minibatch_advantages.mean()) / (minibatch_advantages.std() + 1e-8)

                ratios = torch.exp(new_log_probs - old_log_prob_batch[index])
                surr1 = ratios * minibatch_advantages
                surr2 = torch.clamp(ratios, 1.0 - self.hyperparameters['clip_epsilon'],
                                    1.0 + self.hyperparameters['clip_epsilon']) * minibatch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = F.mse_loss(new_values, returns[index])
                entropy = dist.entropy().mean()

                total_loss = policy_loss + self.hyperparameters['value_coef'] * value_loss - self.hyperparameters['entropy_coef'] * entropy

                self.optimizer.zero_grad()
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.hyperparameters['max_grad_norm'])
                self.optimizer.step()

        self.updates_count += 1
        if self.updates_count % self.hyperparameters['log_interval'] == 0:
            self.writer.add_scalar('4_loss/total', total_loss.item(), self.steps_count)
            self.writer.add_scalar('4_loss/policy', policy_loss.item(), self.steps_count)
            self.writer.add_scalar('4_loss/value', value_loss.item(), self.steps_count)
            self.writer.add_scalar('4_loss/entropy', entropy.item(), self.steps_count)

    def refresh_agent(self):
        add_gradient_logging(self.model)

    def serialize_agent(self):
        model_path = self.model_dir / f'{self.hyperparameter_path}.pth'
        torch.save(self.model.state_dict(), model_path)

    def deserialize_agent(self):
        model_path = self.model_dir / f'{self.hyperparameter_path}.pth'
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
