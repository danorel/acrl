import pandas as pd
import pytest

import environments.cart_pole.environment as cart_pole
import environments.cart_pole.experiments as cart_pole_experiments
import environments.mountain_car.environment as mountain_car
import environments.mountain_car.experiments as mountain_car_experiments

CASES = [
    (cart_pole, cart_pole_experiments, "q-learning", "linear"),
    (cart_pole, cart_pole_experiments, "dqn", "baseline"),
    (mountain_car, mountain_car_experiments, "ppo", "teacher-learning"),
]


def _run(environment, experiments, agent_name, curriculum_name, seed):
    environment.seed_everything(seed)
    agent = experiments.get_agent(agent_name, curriculum_name)
    agent.hyperparameters.update(total_episodes=6, evaluation_interval=2, print_interval=10**9)
    environment.train_evaluate(agent=agent, curriculum=experiments.get_curriculum(agent), seed=seed)
    return agent.measurements.reset_index(drop=True)


@pytest.mark.parametrize("environment, experiments, agent_name, curriculum_name", CASES)
def test_same_seed_gives_identical_measurements(environment, experiments, agent_name, curriculum_name):
    first = _run(environment, experiments, agent_name, curriculum_name, seed=3)
    second = _run(environment, experiments, agent_name, curriculum_name, seed=3)

    pd.testing.assert_frame_equal(first, second)
    assert set(first["seed"]) == {3}
    assert first["difficulty"].notna().all()


def test_different_seeds_differ():
    first = _run(cart_pole, cart_pole_experiments, "q-learning", "baseline", seed=1)
    second = _run(cart_pole, cart_pole_experiments, "q-learning", "baseline", seed=2)
    assert not first["learning_stability"].equals(second["learning_stability"])


def test_watching_the_agent_does_not_change_training_or_metrics(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")  # headless pygame window

    def run(use_render):
        cart_pole.seed_everything(5)
        agent = cart_pole_experiments.get_agent("dqn", "linear")
        agent.hyperparameters.update(total_episodes=6, evaluation_interval=2)
        cart_pole.train_evaluate(agent=agent, curriculum=cart_pole_experiments.get_curriculum(agent), seed=5,
                                 use_render=use_render, render_every=0.5, render_fps=0)
        return agent.measurements.reset_index(drop=True)

    pd.testing.assert_frame_equal(run(use_render=False), run(use_render=True))
