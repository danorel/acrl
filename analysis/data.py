import pathlib

import pandas as pd
import yaml

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
ENV_PATHS = {"cart_pole": "cart_pole", "mountain_car": "mountain_car", "boxing": "atari_games/boxing"}
REQUIRED_COLUMNS = {"agent_name", "curriculum_name", "seed", "evaluation", "steps", "difficulty", "mean_reward", "success_rate"}

# Grouped by family so related schedules sit next to each other in every figure.
CURRICULUM_FAMILIES = {
    "baseline": ["baseline"],
    "pre-defined": ["one-pass", "root-p"],
    "self-paced": ["hard", "linear", "logarithmic", "logistic", "mixture", "polynomial"],
    "other": ["transfer-learning", "teacher-learning", "anti-curriculum"],
}
CURRICULUM_ORDER = [name for family in CURRICULUM_FAMILIES.values() for name in family]


def load_datasets(env_name, root=ROOT_DIR):
    """All merged agent datasets of an environment plus the sweep config that produced them."""
    directory = pathlib.Path(root) / "datasets" / ENV_PATHS[env_name]
    frames = [pd.read_csv(path) for path in sorted(directory.glob("*.csv"))]
    if not frames:
        raise FileNotFoundError(f"No datasets in {directory}. Run: python -m scripts.run_experiments config/{env_name}.yaml")
    df = pd.concat(frames, ignore_index=True)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"{directory} has datasets in the old format (missing {sorted(missing)}). "
                         f"Regenerate them: python -m scripts.run_experiments config/{env_name}.yaml")
    config_path = directory / "config.yaml"
    config = yaml.safe_load(config_path.read_text()) if config_path.exists() else {}
    return df, config


def evaluation_interval(config, agent_name, default=1):
    """Training episodes between evaluations for an agent, from the sweep config (falls back to agent defaults)."""
    agents = config.get("agents") or {}
    # Datasets store the module name (q_learning), configs the CLI name (q-learning).
    overrides = agents.get(agent_name) or agents.get(agent_name.replace("_", "-")) or {}
    return overrides.get("evaluation_interval", default)
