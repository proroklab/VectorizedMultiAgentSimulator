#  Copyright (c) ProrokLab.
#  All rights reserved.


"""

Dynamics models: how actions move an agent
==========================================

Tutorial level: Level 3 — Inside the simulator. Prerequisite: Level 2 (writing scenarios).

An agent's *dynamics* translate its action into forces and torques. The
default is ``Holonomic`` -- the action is a 2D force, so the agent can
accelerate in any direction regardless of its orientation. Other models
constrain motion, e.g. ``DiffDrive`` (a unicycle: forward velocity +
angular velocity, like a wheeled robot). This tutorial puts both in one
world and sends them the same action.
"""

######################################################################
# One world, two dynamics models
# ------------------------------
#
# Dynamics are chosen per agent in the ``Agent`` constructor. Note that
# ``DiffDrive`` needs the world (for the timestep), while ``Holonomic``
# takes no arguments. The dynamics also decide the action size: both
# models here need 2 action dimensions, but they mean different things.
# Other built-in models are ``HolonomicWithRotation`` (3: force +
# torque), ``Forward`` (1), ``Rotation`` (1), ``KinematicBicycle`` (2),
# ``Drone`` (4) and ``Static`` (0, for immovable agents).
#

import torch

import vmas
from vmas.simulator.core import Agent, Sphere, World
from vmas.simulator.dynamics.diff_drive import DiffDrive
from vmas.simulator.dynamics.holonomic import Holonomic
from vmas.simulator.scenario import BaseScenario


class TwoDynamics(BaseScenario):
    def make_world(self, batch_dim, device, **kwargs):
        world = World(batch_dim, device, substeps=10)
        world.add_agent(
            Agent(
                name="holonomic",
                shape=Sphere(radius=0.05),
                dynamics=Holonomic(),  # this is also the default
            )
        )
        world.add_agent(
            Agent(
                name="diff_drive",
                shape=Sphere(radius=0.05),
                dynamics=DiffDrive(world, integration="rk4"),
            )
        )
        return world

    def reset_world_at(self, env_index=None):
        rows = self.world.batch_dim if env_index is None else 1
        starts = [(-0.5, 0.0), (0.5, 0.0)]
        for agent, (x, y) in zip(self.world.agents, starts):
            agent.set_pos(
                torch.tensor([[x, y]], device=self.world.device).expand(rows, 2),
                batch_index=env_index,
            )
            agent.set_rot(
                torch.zeros(rows, 1, device=self.world.device),
                batch_index=env_index,
            )

    def observation(self, agent):
        return torch.cat([agent.state.pos, agent.state.vel, agent.state.rot], dim=-1)

    def reward(self, agent):
        return torch.zeros(self.world.batch_dim, device=self.world.device)


env = vmas.make_env(TwoDynamics(), num_envs=1, seed=0)
env.reset(seed=0)
for agent in env.agents:
    print(
        f"{agent.name}: dynamics={type(agent.dynamics).__name__}, "
        f"action size={agent.action_size}"
    )

######################################################################
# The same action, two different motions
# --------------------------------------
#
# Send both agents the constant action ``[0, 1]`` for 20 steps. For the
# holonomic agent that is a force in +y, so it slides sideways. For the
# differential-drive agent the second component is an angular velocity:
# it rotates on the spot and barely translates -- it cannot move
# sideways at all.
#

start = [agent.state.pos.clone() for agent in env.world.agents]
action = torch.tensor([[0.0, 1.0]])
for _ in range(20):
    env.step([action, action])

for agent, pos0 in zip(env.world.agents, start):
    displacement = (agent.state.pos - pos0)[0]
    print(
        f"{agent.name}: displacement=({displacement[0]:.3f}, "
        f"{displacement[1]:.3f}), rotation={agent.state.rot[0, 0]:.3f} rad"
    )

holonomic, diff_drive = env.world.agents
assert holonomic.state.pos[0, 1] > 0.1  # moved in +y
assert diff_drive.state.rot[0, 0].abs() > 0.5  # rotated instead
assert (diff_drive.state.pos - start[1]).norm() < 0.05  # stayed put
print("same action: holonomic translates, diff-drive rotates")

######################################################################
# .. image:: ../../../../../tutorials/simulator/dynamics.gif
#    :alt: Holonomic vs diff-drive under the same actions
#    :width: 100%

# sphinx_gallery_thumbnail_path = "../../tutorials/simulator/dynamics.gif"
