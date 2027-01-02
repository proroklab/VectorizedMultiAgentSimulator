import pytest
import torch

from vmas import make_env


def _rewards_with_collision(scenario, kwargs):
    env = make_env(scenario=scenario, num_envs=2, device="cpu", seed=0, **kwargs)
    env.reset()
    # Force a collision between agents 0 and 1 in the first env
    env.agents[1].set_pos(env.agents[0].state.pos[0].clone(), batch_index=0)
    return torch.stack([env.scenario.reward(a).clone() for a in env.agents])


@pytest.mark.parametrize("scenario", ["navigation", "multi_give_way"])
def test_collision_rew_individual_by_default(scenario):
    # shared_rew defaults to True, but collisions stay individual
    rews = _rewards_with_collision(scenario, {})
    assert rews[0, 0] == rews[1, 0] < rews[2, 0] == rews[3, 0]


@pytest.mark.parametrize("scenario", ["navigation", "multi_give_way"])
def test_share_collision_rew(scenario):
    rews = _rewards_with_collision(scenario, {"share_collision_rew": True})
    # Exactly the same for every agent, collisions included
    torch.testing.assert_close(rews, rews[0].expand_as(rews))
    # The collision penalty is in there (env 0 differs from env 1)
    assert not torch.allclose(rews[0, 0], rews[0, 1])


def test_discovery_shared_reward_is_identical():
    rews = _rewards_with_collision(
        "discovery", {"shared_reward": True, "agent_collision_penalty": -1}
    )
    torch.testing.assert_close(rews, rews[0].expand_as(rews))
    assert not torch.allclose(rews[0, 0], rews[0, 1])


def test_discovery_non_shared_reward_unchanged():
    rews = _rewards_with_collision("discovery", {"agent_collision_penalty": -2})
    assert rews[0, 0] == rews[1, 0] < rews[2, 0]
