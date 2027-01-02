#  Copyright (c) ProrokLab.
#
#  This source code is licensed under the license found in the
#  LICENSE file in the root directory of this source tree.

import pytest
import torch

from vmas import make_env


class TestPassage:
    def setup_env(
        self,
        n_envs,
        **kwargs,
    ) -> None:
        self.n_passages = kwargs.get("n_passages", 4)

        self.continuous_actions = True
        self.env = make_env(
            scenario="passage",
            num_envs=n_envs,
            device="cpu",
            continuous_actions=self.continuous_actions,
            # Environment specific variables
            **kwargs,
        )
        self.env.seed(0)

    def test_heuristic(self, n_envs=4):
        self.setup_env(n_passages=1, shared_reward=True, n_envs=4)

        obs = self.env.reset()
        agent_switched = torch.full((5, n_envs), False)
        all_done = torch.full((n_envs,), False)
        while not all_done.all():
            actions = []

            for i in range(5):
                obs_agent = obs[i]
                dist_to_passage = obs_agent[:, 6:8]
                dist_to_goal = obs_agent[:, 4:6]
                dist_to_passage_is_close = (
                    torch.linalg.vector_norm(dist_to_passage, dim=1) <= 0.025
                )

                action_agent = torch.clamp(
                    2 * dist_to_passage,
                    min=-self.env.agents[i].u_range,
                    max=self.env.agents[i].u_range,
                )
                agent_switched[i] += dist_to_passage_is_close
                action_agent[agent_switched[i]] = torch.clamp(
                    2 * dist_to_goal,
                    min=-self.env.agents[i].u_range,
                    max=self.env.agents[i].u_range,
                )[agent_switched[i]]

                actions.append(action_agent)

            obs, new_rews, dones, _ = self.env.step(actions)

            if dones.any():
                all_done += dones
                for env_index, done in enumerate(dones):
                    if done:
                        agent_switched[:, env_index] = False
                        self.env.reset_at(env_index)

    @pytest.mark.parametrize("pair", [(0, 1), (3, 4), (0, 4)])
    @pytest.mark.parametrize("shared_reward", [True, False])
    def test_collision_rewards(self, pair, shared_reward):
        self.setup_env(n_passages=1, shared_reward=shared_reward, n_envs=3)
        self.env.reset()
        scenario = self.env.scenario
        agents = self.env.agents
        n_agents = len(agents)

        # All agents are apart, then the pair touches in env 0 and the second
        # agent of the pair also touches a passage wall in env 1
        for i, agent in enumerate(agents):
            agent.set_pos(torch.tensor([-0.8 + 0.3 * i, -0.8]), batch_index=None)
        agents[pair[1]].set_pos(agents[pair[0]].state.pos[0] + 0.01, batch_index=0)
        wall = [w for w in self.env.world.landmarks[n_agents:] if w.collide][-1]
        agents[pair[1]].set_pos(wall.state.pos[1], batch_index=1)

        penalties = torch.zeros(n_agents, 3)
        penalties[pair, 0] = -10
        penalties[pair[1], 1] = -10
        progress = torch.stack(
            [
                a.global_shaping
                - torch.linalg.vector_norm(a.state.pos - a.goal.state.pos, dim=1)
                * scenario.shaping_factor
                for a in agents
            ]
        )

        rews = torch.stack([scenario.reward(a).clone() for a in agents])

        if shared_reward:
            # Every agent gets the same team reward, whatever its place in the order
            expected = (progress.sum(0) + penalties.sum(0)).expand(n_agents, -1)
        else:
            expected = progress + penalties
        torch.testing.assert_close(rews, expected)
