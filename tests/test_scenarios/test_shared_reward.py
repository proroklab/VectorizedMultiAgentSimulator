import pytest
import torch

from vmas import make_env

# Scenarios with a shared-reward flag, with the flags that turn sharing
# fully on (collisions included where that is a separate opt-in)
SHARED_REWARD_SCENARIOS = [
    ("navigation", {"shared_rew": True, "share_collision_rew": True}),
    ("multi_give_way", {"shared_rew": True, "share_collision_rew": True}),
    ("discovery", {"shared_reward": True}),
    ("passage", {"shared_reward": True}),
    ("sampling", {"shared_rew": True}),
]


@pytest.mark.parametrize("scenario,kwargs", SHARED_REWARD_SCENARIOS)
def test_shared_reward_is_identical_for_all_agents(scenario, kwargs):
    env = make_env(scenario=scenario, num_envs=2, device="cpu", seed=0, **kwargs)
    env.reset()
    # Overlap two agents so collision penalties are exercised
    env.agents[1].set_pos(env.agents[0].state.pos[0].clone(), batch_index=0)
    for _ in range(5):
        _, rews, _, _ = env.step(env.get_random_actions())
        rews = torch.stack(rews)
        torch.testing.assert_close(rews, rews[0].expand_as(rews))


def test_navigation_collisions_individual_by_default():
    # shared_rew defaults to True, but collisions stay individual
    env = make_env(scenario="navigation", num_envs=2, device="cpu", seed=0)
    env.reset()
    env.agents[1].set_pos(env.agents[0].state.pos[0].clone(), batch_index=0)
    _, rews, _, _ = env.step(env.get_random_actions())
    assert rews[0][0] == rews[1][0] < rews[2][0]
