import pytest

import environments.atari_games.boxing.experiments as boxing_experiments
import environments.cart_pole.experiments as cart_pole_experiments
import environments.mountain_car.experiments as mountain_car_experiments

AGENTS = [
    (cart_pole_experiments, "dqn"), (cart_pole_experiments, "q-learning"),
    (mountain_car_experiments, "dqn"), (mountain_car_experiments, "ppo"), (mountain_car_experiments, "q-learning"),
    (boxing_experiments, "dqn"), (boxing_experiments, "ppo"),
]


@pytest.mark.parametrize("experiments, agent_name", AGENTS)
def test_overrides_are_applied_before_anything_is_built_from_them(experiments, agent_name):
    agent = experiments.get_agent(agent_name, "baseline", hyperparameters={"alpha": 0.0123, "total_episodes": 7})

    assert agent.hyperparameters["alpha"] == 0.0123
    assert "alpha-0.0123" in agent.hyperparameter_path and "episodes-7" in agent.hyperparameter_path
    if hasattr(agent, "optimizer"):
        assert agent.optimizer.param_groups[0]["lr"] == 0.0123


@pytest.mark.parametrize("experiments, agent_name", AGENTS)
def test_unknown_hyperparameter_is_rejected(experiments, agent_name):
    with pytest.raises(ValueError, match="Unknown hyperparameters"):
        experiments.get_agent(agent_name, "baseline", hyperparameters={"alhpa": 0.1})


def test_unknown_agent_is_rejected():
    with pytest.raises(KeyError):
        cart_pole_experiments.get_agent("ppo", "baseline")
