import gym
import numpy as np
import pytest

import environments.cart_pole.environment as cart_pole


def _rollout(env, actions, seed=0):
    env.reset(seed=seed)
    states = []
    for action in actions:
        state, *_ = env.step(action)
        states.append(state)
    return np.array(states)


@pytest.mark.parametrize("params", [dict(length=1.0), dict(masspole=0.3), dict(masscart=2.0), dict(length=0.75, masspole=0.2)])
def test_cart_pole_update_matches_freshly_constructed_env(params):
    """Changing parameters at runtime must give the same dynamics as an env built with them."""
    actions = [0, 1, 1, 0, 1, 0, 0, 1]

    updated = gym.make("CartPole-v1")
    cart_pole.update_env_parameters(updated, **params)

    reference = gym.make("CartPole-v1")
    for name, value in params.items():
        setattr(reference.unwrapped, name, value)
    reference.unwrapped.total_mass = reference.unwrapped.masspole + reference.unwrapped.masscart
    reference.unwrapped.polemass_length = reference.unwrapped.masspole * reference.unwrapped.length

    np.testing.assert_allclose(_rollout(updated, actions), _rollout(reference, actions))
    assert updated.unwrapped.polemass_length == pytest.approx(updated.unwrapped.masspole * updated.unwrapped.length)
