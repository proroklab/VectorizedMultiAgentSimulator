#  Copyright (c) ProrokLab.
#  All rights reserved.

"""
Implementing a scenario
=======================

Tutorial level: Level 2 — Writing scenarios. Prerequisite: Level 1 tutorials.

A scenario subclasses ``BaseScenario`` and implements four methods:
``make_world``, ``reset_world_at``, ``observation`` and ``reward``
(``done`` and ``info`` are optional). Everything is written in a
vectorized way: tensors always carry the batch dimension of parallel
envs. Here we build a minimal "reach the goal" task and run it.
"""

######################################################################
# The scenario class
# ------------------
#
# ``make_world`` receives the batch dimension and device, plus any extra
# keyword arguments passed to ``make_env``. It creates the ``World``,
# adds agents and landmarks, and returns the world. ``reset_world_at``
# respawns entities: ``env_index=None`` means "reset all envs at once",
# an integer means "only this env" (used by ``env.reset_at``), so the
# position tensors get either ``batch_dim`` rows or 1 row.
#

import torch

import vmas
from vmas.simulator.core import Agent, Landmark, Sphere, World
from vmas.simulator.scenario import BaseScenario
from vmas.simulator.utils import Color


class ReachGoal(BaseScenario):
    def make_world(self, batch_dim, device, **kwargs):
        self.n_agents = kwargs.pop("n_agents", 2)
        assert not kwargs, f"Unexpected kwargs: {kwargs}"

        world = World(batch_dim, device, x_semidim=1, y_semidim=1)
        for i in range(self.n_agents):
            world.add_agent(
                Agent(
                    name=f"agent_{i}",
                    shape=Sphere(radius=0.05),
                    color=Color.BLUE,
                )
            )
        self.goal = Landmark(
            name="goal",
            collide=False,
            shape=Sphere(radius=0.05),
            color=Color.GREEN,
        )
        world.add_landmark(self.goal)
        return world

    def reset_world_at(self, env_index=None):
        rows = self.world.batch_dim if env_index is None else 1
        for agent in self.world.agents:
            agent.set_pos(
                torch.rand(rows, 2, device=self.world.device) - 0.5,
                batch_index=env_index,
            )
        self.goal.set_pos(
            torch.rand(rows, 2, device=self.world.device) - 0.5,
            batch_index=env_index,
        )

    def observation(self, agent):
        # Own position and velocity, plus goal position relative to us.
        return torch.cat(
            [agent.state.pos, agent.state.vel, self.goal.state.pos - agent.state.pos],
            dim=-1,
        )

    def reward(self, agent):
        # Negative distance to the goal, shape (batch_dim,).
        return -torch.linalg.vector_norm(agent.state.pos - self.goal.state.pos, dim=-1)

    def done(self):
        # Done when every agent is close to the goal.
        return torch.stack(
            [
                torch.linalg.vector_norm(agent.state.pos - self.goal.state.pos, dim=-1)
                < 0.1
                for agent in self.world.agents
            ],
            dim=-1,
        ).all(-1)

    def info(self, agent):
        return {"distance_to_goal": -self.reward(agent).unsqueeze(-1)}


######################################################################
# Running the custom scenario
# ---------------------------
#
# Pass an *instance* of the scenario to ``make_env`` instead of a name;
# extra keyword arguments (``n_agents`` here) are forwarded to
# ``make_world``. From then on it behaves like any built-in scenario.
#

env = vmas.make_env(ReachGoal(), num_envs=4, seed=0, n_agents=3)
obs = env.reset(seed=0)
print(f"custom scenario, {env.n_agents} agents, obs shape {tuple(obs[0].shape)}")
print(
    f"initial mean distance to goal: {-env.scenario.reward(env.agents[0]).mean():.3f}"
)

######################################################################
# A hand-written controller
# -------------------------
#
# The last two observation entries are the goal position relative to the
# agent, so a proportional controller is just "push towards the goal",
# clamped to the action range. After 50 steps the agents should be much
# closer than at reset.
#

for _ in range(50):
    actions = [o[:, -2:].clamp(-1, 1) for o in obs]
    obs, rewards, dones, infos = env.step(actions)

final_distance = infos[0]["distance_to_goal"].mean().item()
print(f"final mean distance to goal (agent 0): {final_distance:.3f}")
print(f"dones: {dones.tolist()}")
assert final_distance < 0.2
print("agents reached the goal with a proportional controller")

# sphinx_gallery_thumbnail_path = "../../tutorials/_thumbs/implementing_a_scenario.png"
