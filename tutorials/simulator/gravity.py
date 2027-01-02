#  Copyright (c) ProrokLab.
#  All rights reserved.


"""

Gravity: side-view worlds where things fall
===========================================

Tutorial level: Level 3 — Inside the simulator. Prerequisite: Level 2 (writing scenarios).

Most VMAS scenarios are top-down and have no gravity. For side-view
tasks, ``World`` accepts a ``gravity`` vector: every movable entity then
feels a force of ``mass * gravity`` each step. The ``balance`` scenario
uses ``gravity=(0, -0.05)`` so a package resting on a line can tip over
and fall. Here we first drop a ball with and without gravity, then look
at ``balance`` itself.
"""

######################################################################
# Dropping a ball, with and without gravity
# -----------------------------------------
#
# A minimal scenario: one agent (standing still, out of the way) and one
# movable landmark -- the ball -- spawned at ``y = 0.5``. The only
# difference between the two runs is the ``gravity`` argument of
# ``World``, forwarded here through a scenario keyword argument.
#

import torch

import vmas
from vmas.simulator.core import Agent, Landmark, Sphere, World
from vmas.simulator.scenario import BaseScenario
from vmas.simulator.utils import Color


class DropBall(BaseScenario):
    def make_world(self, batch_dim, device, **kwargs):
        gravity = kwargs.pop("gravity", (0.0, 0.0))
        assert not kwargs, f"Unexpected kwargs: {kwargs}"

        world = World(batch_dim, device, gravity=gravity)
        world.add_agent(
            Agent(name="observer", collide=False, shape=Sphere(radius=0.05))
        )
        self.ball = Landmark(
            name="ball",
            collide=False,
            movable=True,
            shape=Sphere(radius=0.05),
            color=Color.RED,
        )
        world.add_landmark(self.ball)
        return world

    def reset_world_at(self, env_index=None):
        rows = self.world.batch_dim if env_index is None else 1
        self.world.agents[0].set_pos(
            torch.tensor([[-0.8, 0.5]], device=self.world.device).expand(rows, 2),
            batch_index=env_index,
        )
        self.ball.set_pos(
            torch.tensor([[0.0, 0.5]], device=self.world.device).expand(rows, 2),
            batch_index=env_index,
        )

    def observation(self, agent):
        return self.ball.state.pos

    def reward(self, agent):
        return torch.zeros(self.world.batch_dim, device=self.world.device)


def drop(gravity):
    env = vmas.make_env(DropBall(), num_envs=1, seed=0, gravity=gravity)
    env.reset(seed=0)
    for _ in range(20):
        env.step([torch.zeros(1, 2)])
    return env.scenario.ball.state.pos[0, 1].item()


y_no_gravity = drop((0.0, 0.0))
y_gravity = drop((0.0, -0.5))
print(f"ball height after 20 steps, no gravity: {y_no_gravity:.3f}")
print(f"ball height after 20 steps, gravity=(0, -0.5): {y_gravity:.3f}")
assert abs(y_no_gravity - 0.5) < 1e-5
assert y_gravity < y_no_gravity - 0.1
print("gravity pulls the ball down; without it, it floats")

######################################################################
# Gravity in a built-in scenario: ``balance``
# -------------------------------------------
#
# In ``balance`` three agents support a line with a package on it, under
# ``gravity=(0, -0.05)``, above a floor. With zero actions nothing holds
# the line up, so line and package sink until they rest on the floor.
#

env = vmas.make_env("balance", num_envs=2, seed=0)
env.reset(seed=0)
package = env.scenario.package
print(f"package height at reset: {package.state.pos[:, 1].tolist()}")

for _ in range(30):
    env.step([torch.zeros(2, 2) for _ in env.agents])

print(f"package height after 30 idle steps: {package.state.pos[:, 1].tolist()}")
print(f"line height after 30 idle steps: {env.scenario.line.state.pos[:, 1].tolist()}")

######################################################################
# Per-entity gravity
# ------------------
#
# Individual entities can also carry their own ``gravity`` (an ``Agent``
# or ``Landmark`` constructor argument, or the ``entity.gravity``
# property). It is applied *in addition to* the world gravity, which is
# handy for e.g. a heavy package in an otherwise weightless world.

######################################################################
# .. image:: ../../../../../tutorials/simulator/gravity.gif
#    :alt: No gravity vs world gravity vs per-entity gravity
#    :width: 100%

# sphinx_gallery_thumbnail_path = "../../tutorials/simulator/gravity.gif"
