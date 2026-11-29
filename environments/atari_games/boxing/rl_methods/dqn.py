import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import logging
import pathlib
import random
import numpy as np
from collections import deque, namedtuple
import environments.atari_games.boxing.environment as boxing_env
import environments.atari_games.boxing.rl_methods as boxing_rl

agent_name = pathlib.Path(__file__).resolve().stem

logger = logging.getLogger(__name__)

device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

Transition = namedtuple('Transition', ('state', 'action', 'reward', 'next_state', 'done'))

def add_gradient_logging(model, threshold=1e-6):
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            def hook_function(grad, name=name):
                grad_norm = grad.norm().item()
                if grad_norm < threshold:
                    logger.debug("Vanishing grad detected for %s: %s", name, grad_norm)

            parameter.register_hook(hook_function)

class DQNNetwork(nn.Module):
    def __init__(self, action_size, hidden_size = 64):
        super(DQNNetwork, self).__init__()
        self.conv1 = nn.Conv2d(boxing_env.FRAME_STACK, 24, kernel_size=5, stride=2)
        self.conv2 = nn.Conv2d(24, 32, kernel_size=3, stride=1)
        self.conv3 = nn.Conv2d(32, 32, kernel_size=2, stride=1)

        def conv2d_output_size(input_size, kernel_size, stride, padding=0):
            output_size = (input_size - kernel_size + 2 * padding) // stride + 1
            return output_size

        h, w = boxing_env.FRAME_SIZE, boxing_env.FRAME_SIZE
        h = conv2d_output_size(h, kernel_size=5, stride=2)
        w = conv2d_output_size(w, kernel_size=5, stride=2)
        h = conv2d_output_size(h, kernel_size=3, stride=1)
        w = conv2d_output_size(w, kernel_size=3, stride=1)
        h = conv2d_output_size(h, kernel_size=2, stride=1)
        w = conv2d_output_size(w, kernel_size=2, stride=1)
        
        linear_input_size = h * w * 32

        self.fc1 = nn.Linear(linear_input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, action_size)
    
    def forward(self, state):
        x = F.relu(self.conv1(state))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

class DQNAgent(boxing_rl.Agent):
    DEFAULT_HYPERPARAMETERS = {
        "total_episodes": 100,
        "alpha": 0.002,
        "gamma": 0.99,
        "replay_buffer_size": 100000,
        "batch_size": 256,
        "initial_epsilon": 1.0,
        "minimum_epsilon": 0.01,
        "epsilon_decay": 0.99992,
        "print_interval": 1,
        "evaluation_interval": 5,
        'train_interval': 4,
        "update_interval": 500,
        'log_interval': 1,
    }

    def __init__(self, curriculum_name, use_pretrained: bool = False, hyperparameters: dict = None):
        super().__init__(agent_name, curriculum_name)
        self.device = device
        logger.debug("Device: %s", self.device)
        self.hyperparameters = dict(self.DEFAULT_HYPERPARAMETERS)
        self.apply_hyperparameter_overrides(hyperparameters)
        self.hyperparameter_path = f"alpha-{self.hyperparameters['alpha']}_gamma-{self.hyperparameters['gamma']}_episodes-{self.hyperparameters['total_episodes']}"
        self.current_model = DQNNetwork(boxing_env.env.action_space.n).to(self.device)
        self.target_model = DQNNetwork(boxing_env.env.action_space.n).to(self.device)
        if use_pretrained:
            self.deserialize_agent()
        else:
            self.refresh_agent()
        self.replay_buffer = deque(maxlen=self.hyperparameters['replay_buffer_size'])
        self.optimizer = optim.Adam(self.current_model.parameters(), lr=self.hyperparameters['alpha'])
        self.epsilon = self.hyperparameters['initial_epsilon']

    def preprocess_single(self, state):
        return self.preprocess_batch([state])[0]

    def preprocess_batch(self, states):
        # Frames are stored as uint8 (FRAME_STACK, FRAME_SIZE, FRAME_SIZE); scale to [0, 1] only for the network.
        return torch.as_tensor(np.stack([np.asarray(state) for state in states]), device=self.device).float() / 255.0

    def act(self, state, greedily: bool = False):
        is_exploratory = False

        if greedily:
            with torch.no_grad():
                state_tensor = self.preprocess_single(state).unsqueeze(0)
                action_values = self.current_model(state_tensor)
                action = torch.argmax(action_values).item()
        else:
            if np.random.random() < self.epsilon:
                is_exploratory = True
                action = boxing_env.env.action_space.sample()
            else:
                with torch.no_grad():
                    state_tensor = self.preprocess_single(state).unsqueeze(0)
                    action_values = self.current_model(state_tensor)
                    action = torch.argmax(action_values).item()

        return action, dict(is_exploratory=is_exploratory, log_prob=None)

    def train(self, prev_state, action, reward, next_state, done, log_prob, truncated=False):
        self.steps_count += 1

        # FrameStack returns LazyFrames; materialize to a compact uint8 array before storing.
        self.replay_buffer.append(Transition(np.asarray(prev_state), action, reward, np.asarray(next_state), done))

        # Decay per environment step, so the exploration schedule does not depend on train_interval.
        self.epsilon = max(self.hyperparameters['minimum_epsilon'], self.epsilon * self.hyperparameters['epsilon_decay'])

        if len(self.replay_buffer) < self.hyperparameters['batch_size']:
            return

        if self.steps_count % self.hyperparameters['train_interval'] != 0:
            return

        transitions = random.sample(self.replay_buffer, self.hyperparameters['batch_size'])
        states, actions, rewards, next_states, dones = zip(*transitions)

        state_batch = self.preprocess_batch(states)
        next_state_batch = self.preprocess_batch([s for s, done in zip(next_states, dones) if not done])
        action_batch = torch.tensor(actions, dtype=torch.long, device=self.device)
        reward_batch = torch.tensor(rewards, dtype=torch.float32, device=self.device)
        non_final_mask = torch.tensor([not done for done in dones], dtype=torch.bool, device=self.device)
        state_action_values = self.current_model(state_batch).gather(1, action_batch.unsqueeze(1)).squeeze(-1)

        next_state_values = torch.zeros(self.hyperparameters['batch_size'], device=self.device)
        if non_final_mask.any():
            with torch.no_grad():
                next_state_values[non_final_mask] = self.target_model(next_state_batch).max(1)[0].detach()

        expected_state_action_values = (next_state_values * self.hyperparameters['gamma']) + reward_batch
        
        total_loss = F.smooth_l1_loss(state_action_values, expected_state_action_values)

        self.optimizer.zero_grad()
        total_loss.backward()
        self.optimizer.step()

        if self.steps_count % self.hyperparameters['update_interval'] == 0:
            self.target_model.load_state_dict(self.current_model.state_dict())

        if self.steps_count % self.hyperparameters['log_interval'] == 0:
            self.writer.add_scalar('Loss/loss', total_loss.item(), self.steps_count)

    def refresh_agent(self):
        self.target_model.load_state_dict(self.current_model.state_dict())
        add_gradient_logging(self.current_model)

    def serialize_agent(self):
        model_path = self.model_dir / f'{self.hyperparameter_path}.pth'
        torch.save(self.current_model.state_dict(), model_path)

    def deserialize_agent(self):
        model_path = self.model_dir / f'{self.hyperparameter_path}.pth'
        self.current_model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.target_model.load_state_dict(self.current_model.state_dict())