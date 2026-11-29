import numpy as np
import pytest

from environments.cart_pole.rl_methods.q_learning import QLearningAgent as CartPoleQLearning
from environments.cart_pole.rl_methods import q_learning as cart_pole_q
from environments.mountain_car.rl_methods.q_learning import QLearningAgent as MountainCarQLearning
from environments.mountain_car.rl_methods import q_learning as mountain_car_q

CASES = [
    (CartPoleQLearning, cart_pole_q, np.array([0.0, 0.0, 0.0, 0.0]), np.array([0.1, 0.1, 0.1, 0.1]), lambda agent, *args: agent.train(*args)),
    (MountainCarQLearning, mountain_car_q, np.array([-0.5, 0.0]), np.array([-0.4, 0.01]), lambda agent, *args: agent.train(*args, None)),
]


@pytest.mark.parametrize("agent_cls, module, state, next_state, train", CASES)
@pytest.mark.parametrize("done", [False, True])
def test_td_target_bootstraps_only_on_non_terminal(agent_cls, module, state, next_state, train, done):
    agent = agent_cls("baseline")
    agent.q_table[:] = 0.0
    action, reward, alpha, gamma = 1, 1.0, agent.hyperparameters["alpha"], agent.hyperparameters["gamma"]
    next_idx = module.get_discrete_state(next_state)
    agent.q_table[next_idx] = 10.0

    train(agent, state, action, reward, next_state, done)

    expected_target = reward if done else reward + gamma * 10.0
    assert agent.q_table[module.get_discrete_state(state) + (action,)] == pytest.approx(alpha * expected_target)


@pytest.mark.parametrize("agent_cls", [CartPoleQLearning, MountainCarQLearning])
def test_pretrained_agent_loads_serialized_q_table(agent_cls):
    agent = agent_cls("baseline")
    agent.serialize_agent()

    restored = agent_cls("baseline", use_pretrained=True)

    np.testing.assert_array_equal(restored.q_table, agent.q_table)
