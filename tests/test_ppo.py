import numpy as np
import pytest
import torch

import environments.atari_games.boxing.environment as boxing
from environments.atari_games.boxing.rl_methods import ppo as boxing_ppo
from environments.mountain_car.rl_methods import ppo as mountain_car_ppo

GAMMA, LAMBDA = 0.9, 0.8


def _gae(rewards, values, next_values, dones, episode_ends):
    t = lambda xs: torch.tensor(xs, dtype=torch.float32)
    advantages, returns = mountain_car_ppo.compute_gae(t(rewards), t(values), t(next_values), t(dones), t(episode_ends), GAMMA, LAMBDA)
    return advantages.numpy(), returns.numpy()


def test_gae_matches_hand_computation_within_one_episode():
    rewards, values, next_values = [1.0, 2.0, 3.0], [0.5, 0.4, 0.3], [0.4, 0.3, 0.2]
    deltas = [r + GAMMA * nv - v for r, v, nv in zip(rewards, values, next_values)]
    expected = [
        deltas[0] + GAMMA * LAMBDA * deltas[1] + (GAMMA * LAMBDA) ** 2 * deltas[2],
        deltas[1] + GAMMA * LAMBDA * deltas[2],
        deltas[2],
    ]

    advantages, returns = _gae(rewards, values, next_values, [0, 0, 0], [0, 0, 0])

    np.testing.assert_allclose(advantages, expected, rtol=1e-6)
    np.testing.assert_allclose(returns, np.array(expected) + values, rtol=1e-6)


def test_gae_does_not_leak_across_episode_boundaries():
    rewards, values, next_values = [1.0, 5.0], [0.0, 0.0], [7.0, 0.0]

    terminated, _ = _gae(rewards, values, next_values, dones=[1, 0], episode_ends=[1, 0])
    truncated, _ = _gae(rewards, values, next_values, dones=[0, 0], episode_ends=[1, 0])

    # Terminated: no bootstrap, no leak from the next episode's reward.
    assert terminated[0] == pytest.approx(1.0)
    # Truncated: bootstraps from V(s') but still no leak from the next episode.
    assert truncated[0] == pytest.approx(1.0 + GAMMA * 7.0)


def _boxing_rollout(agent, steps):
    env = boxing.make_env()
    state, _ = env.reset(seed=0)
    for _ in range(steps):
        action, props = agent.act(state)
        next_state, reward, done, truncated, _ = env.step(action)
        agent.train(state, action, reward, next_state, done, props['log_prob'], truncated=truncated)
        state = next_state
        if done or truncated:
            state, _ = env.reset()
    return state


def test_stored_log_probs_match_current_policy_before_update():
    """On-policy invariant: at the start of an update the importance ratio must be exactly 1."""
    agent = boxing_ppo.PPOAgent("baseline")
    agent.hyperparameters["rollout_length"] = 10**9  # collect without updating
    _boxing_rollout(agent, 64)

    states, actions, *_, log_probs = zip(*agent.rollout)
    with torch.no_grad():
        logits, _ = agent.model(agent.preprocess_batch(states))
    current = torch.distributions.Categorical(logits=logits).log_prob(torch.as_tensor(actions, device=agent.device))

    np.testing.assert_allclose(current.cpu().numpy(), np.array(log_probs), atol=1e-4)


def test_rollout_is_consumed_by_update_and_changes_policy():
    agent = boxing_ppo.PPOAgent("baseline")
    agent.hyperparameters.update(rollout_length=64, minibatch_size=32, update_epochs=1)
    before = [p.detach().clone() for p in agent.model.parameters()]

    _boxing_rollout(agent, 64)

    assert agent.rollout == [] and agent.updates_count == 1
    assert any(not torch.equal(b, a) for b, a in zip(before, agent.model.parameters()))


def test_greedy_action_is_deterministic():
    agent = mountain_car_ppo.PPOAgent("baseline")
    state = np.array([-0.5, 0.0], dtype=np.float32)
    actions = {agent.act(state, greedily=True)[0] for _ in range(20)}
    assert len(actions) == 1
