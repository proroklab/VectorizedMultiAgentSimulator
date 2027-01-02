#  Copyright (c) ProrokLab.
#
#  This source code is licensed under the license found in the
#  LICENSE file in the root directory of this source tree.

import pytest
import torch

from vmas import make_env


class TestBallTrajectory:
    def setup_env(self, n_envs, **kwargs) -> None:
        self.env = make_env(
            scenario="ball_trajectory",
            num_envs=n_envs,
            device="cpu",
            continuous_actions=True,
            seed=0,
            # Environment specific variables
            **kwargs,
        )

    @pytest.mark.parametrize("joints", [True, False])
    def test_all_agents_get_the_team_reward(self, joints, n_envs=4, n_steps=10):
        self.setup_env(
            n_envs, joints=joints, pos_shaping_factor=1, dist_shaping_factor=1
        )
        for _ in range(n_steps):
            _, rews, _, infos = self.env.step(self.env.get_random_actions())

            assert (rews[0] != 0).all()
            torch.testing.assert_close(rews[0], rews[1])
            for rew, info in zip(rews, infos):
                torch.testing.assert_close(
                    rew, info["pos_rew"] + info["speed_rew"] + info["dist_rew"]
                )

    def test_partial_reset_does_not_change_other_rewards(self, n_envs=3, n_steps=5):
        rewards = []
        for reset in [False, True]:
            self.setup_env(n_envs, pos_shaping_factor=1)
            actions = [torch.full((n_envs, 2), 0.5), torch.full((n_envs, 2), -0.2)]
            for _ in range(n_steps):
                self.env.step(actions)
            if reset:
                self.env.reset_at(0)
            _, rews, _, _ = self.env.step(actions)
            rewards.append(rews[0][1:])

        torch.testing.assert_close(rewards[0], rewards[1])
