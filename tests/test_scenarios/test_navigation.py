#  Copyright (c) ProrokLab.
#
#  This source code is licensed under the license found in the
#  LICENSE file in the root directory of this source tree.
import pytest
import torch

from vmas import make_env
from vmas.scenarios.navigation import HeuristicPolicy


class TestNavigation:
    def setUp(self, n_envs, n_agents) -> None:
        self.continuous_actions = True

        self.env = make_env(
            scenario="navigation",
            num_envs=n_envs,
            device="cpu",
            continuous_actions=self.continuous_actions,
            # Environment specific variables
            n_agents=n_agents,
        )
        self.env.seed(0)

    @pytest.mark.parametrize("n_agents", [1])
    def test_heuristic(
        self,
        n_agents,
        n_envs=5,
    ):
        self.setUp(n_envs=n_envs, n_agents=n_agents)

        policy = HeuristicPolicy(
            continuous_action=self.continuous_actions, clf_epsilon=0.4, clf_slack=100.0
        )

        obs = self.env.reset()
        all_done = torch.zeros(n_envs, dtype=torch.bool)

        while not all_done.all():
            actions = []
            for i in range(n_agents):
                obs_agent = obs[i]

                action_agent = policy.compute_action(
                    obs_agent, self.env.agents[i].action.u_range_tensor
                )

                actions.append(action_agent)

            obs, new_rews, dones, _ = self.env.step(actions)
            if dones.any():
                all_done += dones

                for env_index, done in enumerate(dones):
                    if done:
                        self.env.reset_at(env_index)


def test_heuristic_respects_per_axis_action_bounds():
    policy = HeuristicPolicy(continuous_action=True, clf_epsilon=0.4, clf_slack=100.0)
    # Start at rest with the goal on the opposite side of each axis.
    pos = torch.tensor([[1, 0], [-1, 0], [0, 1], [0, -1]], dtype=torch.float64)
    obs = torch.cat((pos, torch.zeros_like(pos), 2 * pos), dim=1)
    u_range = torch.tensor([1.0, 0.5], dtype=pos.dtype)

    action = policy.compute_action(obs, u_range)

    assert torch.all(action.abs() <= u_range)
    torch.testing.assert_close(action, -pos * u_range, atol=1e-3, rtol=0.0)
