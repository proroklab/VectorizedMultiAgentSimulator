#  Copyright (c) ProrokLab.
#
#  This source code is licensed under the license found in the
#  LICENSE file in the root directory of this source tree.

import torch

from vmas import make_env


class TestWindFlocking:
    def test_reset(self, n_envs=10, n_steps=20):
        """An episode must not depend on the previous one."""
        env = make_env(scenario="wind_flocking", num_envs=n_envs, seed=0)
        actions = [env.get_random_actions() for _ in range(n_steps)]

        def rollout():
            env.seed(0)
            for i in range(n_envs):
                env.reset_at(i)
            return [env.step(a) for a in actions]

        for (obs, rews, _, _), (next_obs, next_rews, _, _) in zip(rollout(), rollout()):
            for agent in range(env.n_agents):
                assert torch.equal(obs[agent], next_obs[agent])
                assert torch.equal(rews[agent], next_rews[agent])
