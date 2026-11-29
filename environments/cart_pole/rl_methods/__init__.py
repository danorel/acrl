import abc
import time
import pandas as pd
import pathlib
import matplotlib.pyplot as plt
from torch.utils.tensorboard import SummaryWriter

ROOT_DIR = pathlib.Path().cwd()
AGENT_DIR = ROOT_DIR / 'agents' / 'cart_pole'
FIGURES_DIR = ROOT_DIR / 'figures' / 'cart_pole'
RUNS_DIR = ROOT_DIR / 'runs' / 'cart_pole'

class Agent(abc.ABC):
    def __init__(self, agent_name, curriculum_name) -> None:
        super().__init__()
        # Agent metadata and metric collection state
        # One TensorBoard run per experiment instead of mixing everything under ./runs.
        self.writer = SummaryWriter(log_dir=str(RUNS_DIR / curriculum_name / agent_name / time.strftime('%Y%m%d-%H%M%S')))
        self.metadata = {
            "agent_name": agent_name,
            "curriculum_name": curriculum_name,
            "seed": None,
        }
        self.hyperparameters: dict = None
        self.hyperparameter_path: str = None
        self.measurements = pd.DataFrame(columns=['agent_name', 'curriculum_name', 'seed', 'evaluation', 'steps', 'difficulty', 'aar', 'ses', 'learning_stability', 'mean_reward', 'std_reward', 'total_reward', 'success_rate'])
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
            raise ValueError(f"Unknown hyperparameters for {self.metadata['agent_name']}: {sorted(unknown)}. Known: {sorted(self.hyperparameters)}")
        self.hyperparameters.update(overrides or {})

    @abc.abstractmethod
    def act(self, state, greedily: bool = False):
        pass

    @abc.abstractmethod
    def train(self, prev_state, action, reward, next_state, done):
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

    def track_measurements(self, evaluation, difficulty, aar, ses, learning_stability, mean_reward, std_reward, total_reward, success_rate):
        if self.steps_count % self.hyperparameters["log_interval"] == 0:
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
                self.writer.add_scalar('Performance/Mean_Reward', mean_reward, self.steps_count)
                self.writer.add_scalar('Performance/Std_Reward', std_reward, self.steps_count)
                self.writer.add_scalar('Performance/Total_Reward', total_reward, self.steps_count)
                self.writer.add_scalar('Performance/Success_Rate', success_rate, self.steps_count)
                self.writer.add_scalar('Performance/AAR', aar, self.steps_count)
                self.writer.add_scalar('Performance/SES', ses, self.steps_count)

    def plot_measurements(self):
        for metric in self.measurements.columns.difference([*self.metadata.keys(), 'evaluation']):
            figure_path = self.figures_dir / f'{metric}_{self.hyperparameter_path}.png'
            plt.figure() # Create a new figure to prevent overlapping plots
            plt.plot(self.measurements.index, self.measurements[metric], label=metric)
            plt.title(f'{metric.capitalize()} over Time')
            plt.xlabel('Evaluation')
            plt.ylabel(metric.capitalize())
            plt.legend()
            plt.grid(True)
            plt.savefig(figure_path)
            plt.close()

    def close(self):
        self.writer.close()