import abc
import pandas as pd
import pathlib
import matplotlib.pyplot as plt
from environments import tensorboard_logging

ROOT_DIR = pathlib.Path().cwd()
AGENT_DIR = ROOT_DIR / 'agents' / 'atari_games' / 'boxing'
FIGURES_DIR = ROOT_DIR / 'figures' / 'atari_games' / 'boxing'
ENV_NAME = 'boxing'
RUNS_DIR = ROOT_DIR / 'runs' / 'atari_games' / 'boxing'


class Agent(abc.ABC):
    def __init__(self, agent_name, curriculum_name) -> None:
        super().__init__()
        # One name per agent everywhere (CLI, configs, datasets, TensorBoard): q-learning, not the module name q_learning.
        agent_name = agent_name.replace('_', '-')
        # Replaced by a real writer in start_logging(seed), once the seed (part of the run name) is known.
        self.writer = tensorboard_logging.NullWriter()
        self.metadata = {
            "agent_name": agent_name,
            "curriculum_name": curriculum_name,
            "seed": None,
        }
        self.hyperparameters: dict = None
        self.hyperparameter_path: str = None
        self.measurements = pd.DataFrame(columns=['agent_name', 'seed', 'evaluation', 'steps', 'difficulty', 'curriculum_name',
                                                  'aar', 'ses', 'learning_stability', 'mean_reward', 'std_reward', 'total_reward', 'success_rate'])
        # Path which should serve for agents artifacts
        self.model_dir = AGENT_DIR / curriculum_name / agent_name
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.figures_dir = FIGURES_DIR / curriculum_name / agent_name
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        # Tracking steps over time
        self.steps_count = 0

    def apply_hyperparameter_overrides(self, overrides):
        """Apply overrides right after the defaults are defined, before anything is built from them."""
        unknown = set(overrides or {}) - set(self.hyperparameters)
        if unknown:
            raise ValueError(
                f"Unknown hyperparameters for {self.metadata['agent_name']}: {sorted(unknown)}. Known: {sorted(self.hyperparameters)}")
        self.hyperparameters.update(overrides or {})

    @abc.abstractmethod
    def act(self, state, greedily: bool = False):
        pass

    @abc.abstractmethod
    def train(self, prev_state, action, reward, next_state, done, log_prob, truncated=False):
        pass

    @abc.abstractmethod
    def refresh_agent(self):
        pass

    @abc.abstractmethod
    def deserialize_agent(self):
        pass

    @abc.abstractmethod
    def serialize_agent(self):
        pass

    def start_logging(self, seed):
        self.writer = tensorboard_logging.open_writer(RUNS_DIR, self.metadata['agent_name'], self.metadata['curriculum_name'], seed)

    def track_measurements(self, evaluation, difficulty, aar, ses, learning_stability, mean_reward, std_reward, total_reward, success_rate,
                           train_return=None):
        measurement = pd.DataFrame([{
            **self.metadata,
            'evaluation': evaluation,
            'steps': self.steps_count,
            'difficulty': difficulty,
            'aar': aar,
            'ses': ses,
            'learning_stability': learning_stability,
            'mean_reward': mean_reward,
            'std_reward': std_reward,
            'total_reward': total_reward,
            'success_rate': success_rate
        }])
        if not measurement.isna().any().any():
            # Concatenating onto the initial empty frame is deprecated in pandas (dtype inference), so start from the first row.
            self.measurements = measurement if self.measurements.empty else pd.concat([self.measurements, measurement], ignore_index=True)
            tensorboard_logging.log_evaluation(
                self.writer, self.steps_count, mean_reward=mean_reward, std_reward=std_reward, success_rate=success_rate,
                difficulty=difficulty, train_return=train_return, learning_stability=learning_stability, aar=aar, ses=ses,
                epsilon=getattr(self, 'epsilon', None))

    def plot_measurements(self):
        for metric in self.measurements.columns.difference([*self.metadata.keys(), 'evaluation']):
            figure_path = self.figures_dir / f'{metric}_{self.hyperparameter_path}.png'
            plt.figure()  # Create a new figure to prevent overlapping plots
            plt.plot(self.measurements.index, self.measurements[metric], label=metric)
            plt.title(f'{metric.capitalize()} over Time')
            plt.xlabel('Evaluation')
            plt.ylabel(metric.capitalize())
            plt.legend()
            plt.grid(True)
            plt.savefig(figure_path)
            plt.close()

    def close(self):
        if not self.measurements.empty:
            tensorboard_logging.log_summary(self.writer, ENV_NAME, self.metadata['agent_name'], self.metadata['curriculum_name'],
                                            self.metadata['seed'], self.measurements['mean_reward'])
        self.writer.close()
