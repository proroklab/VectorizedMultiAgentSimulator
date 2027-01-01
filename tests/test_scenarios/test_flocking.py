#  Copyright (c) ProrokLab.
#
#  This source code is licensed under the license found in the
#  LICENSE file in the root directory of this source tree.

import pytest
import torch

from vmas import make_env
from vmas.scenarios import flocking


class TestFlocking:
    def setup_env(
        self,
        n_envs,
        **kwargs,
    ) -> None:
        self.env = make_env(
            scenario="flocking",
            num_envs=n_envs,
            device="cpu",
            # Environment specific variables
            **kwargs,
        )
        self.env.seed(0)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    def test_heuristic_cuda(self):
        policy = flocking.HeuristicPolicy(continuous_action=True)
        obs = torch.rand(4, 18, device="cuda")
        action = policy.compute_action(obs, u_range=1.0)
        assert torch.allclose(action.cpu(), policy.compute_action(obs.cpu(), 1.0))

    @pytest.mark.parametrize("n_agents", [1, 5])
    def test_heuristic(self, n_agents, n_steps=50, n_envs=4):
        self.setup_env(n_agents=n_agents, n_envs=n_envs)
        policy = flocking.HeuristicPolicy(True)

        obs = self.env.reset()

        for _ in range(n_steps):
            actions = []
            for i in range(n_agents):
                obs_agent = obs[i]

                action_agent = policy.compute_action(
                    obs_agent, self.env.agents[i].u_range
                )

                actions.append(action_agent)

            obs, new_rews, dones, _ = self.env.step(actions)

    @pytest.mark.parametrize("movable_target", [True, False])
    def test_movable_target(self, movable_target, n_steps=10, n_envs=4):
        self.setup_env(n_envs=n_envs, movable_target=movable_target)
        self.env.reset()

        target = self.env.world.agents[0]
        assert target.name == "target"
        # The target is scripted, so it is never a policy agent
        assert target not in self.env.world.policy_agents
        initial_pos = target.state.pos.clone()

        for _ in range(n_steps):
            actions = [torch.zeros(n_envs, 2) for _ in self.env.world.policy_agents]
            self.env.step(actions)

        if movable_target:
            assert not torch.allclose(target.state.pos, initial_pos)
        else:
            assert torch.allclose(target.state.pos, initial_pos)
