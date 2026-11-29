import pathlib

import pytest

from scripts.run_experiments import load_config

CONFIGS = sorted(pathlib.Path(__file__).resolve().parent.parent.glob("config/**/*.yaml"))


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: str(p.relative_to(p.parents[1])))
def test_shipped_configs_are_valid(path):
    config = load_config(path)
    assert config["agents"] and config["curricula"] and config["seeds"]


def test_typo_in_hyperparameter_fails_before_any_run(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("env: cart_pole\nagents:\n  dqn: {total_episods: 5}\n")
    with pytest.raises(SystemExit, match="unknown hyperparameters for dqn"):
        load_config(bad)
