#  Copyright (c) ProrokLab.
#
#  This source code is licensed under the license found in the
#  LICENSE file in the root directory of this source tree.

import pytest
import torch

from vmas import make_env


class TestSampling:
    @pytest.mark.parametrize("spawn_same_pos", [True, False])
    def test_no_collisions(self, spawn_same_pos, n_envs=4, n_steps=5):
        env = make_env(
            scenario="sampling",
            num_envs=n_envs,
            seed=0,
            collisions=False,
            spawn_same_pos=spawn_same_pos,
        )
        obs = env.reset()
        # Position, velocity and the samples of the 8 cells around the agent
        assert all(o.shape == (n_envs, 2 + 2 + 8) for o in obs)
        if spawn_same_pos:
            assert all(torch.equal(o[:, :2], torch.zeros(n_envs, 2)) for o in obs)
        for _ in range(n_steps):
            obs, _, _, _ = env.step(env.get_random_actions())
            env.reset_at(0)
