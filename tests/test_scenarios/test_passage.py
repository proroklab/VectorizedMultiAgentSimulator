#  Copyright (c) ProrokLab.
#
#  This source code is licensed under the license found in the
#  LICENSE file in the root directory of this source tree.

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

    def test_shared_reward_keeps_collisions_individual(self):
        self.setup_env(n_passages=1, shared_reward=True, n_envs=2)
        self.env.reset()
        agents = self.env.agents
        # Agents 0 and 1 touch in the first env, all the others are apart
        for i, agent in enumerate(agents):
            agent.set_pos(torch.tensor([-0.8 + 0.3 * i, -0.8]), batch_index=None)
        agents[1].set_pos(agents[0].state.pos[0] + 0.01, batch_index=0)

        rews = torch.stack([self.env.scenario.reward(a).clone() for a in agents])
        shared_rew = rews[-1]

        expected = shared_rew.expand(len(agents), -1).clone()
        expected[:2, 0] -= 10
        torch.testing.assert_close(rews, expected)
        # Without a collision the whole reward is the progress towards the goals
        torch.testing.assert_close(shared_rew, self.env.scenario.rew)
