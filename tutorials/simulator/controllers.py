#  Copyright (c) ProrokLab.
#  All rights reserved.


"""

Velocity controllers: actions as velocities, not forces
========================================================

Tutorial level: Level 3 — Inside the simulator. Prerequisite: Level 2 (writing scenarios).

By default a holonomic agent's action is a force. Attach a
``VelocityController`` and the same action slot becomes a *desired
velocity*: a PID controller turns the velocity error into the force
that tracks it. This is how scenarios like ``give_way`` expose
velocity actions -- closer to how real robots are commanded -- while
the physics underneath stays force-based.
"""

######################################################################
# The action bounds tell you which one it is
# ------------------------------------------
#
# In ``give_way`` the velocity controller is on by default, so actions
# are bounded by ``v_range`` (0.5). Turn it off with
# ``use_velocity_controller=False`` and actions become forces, bounded
# by ``f_range = a_range + linear_friction = 1.0 + 0.1``. Same
# scenario, same action size -- different meaning and different range.
#

import torch

import vmas

env = vmas.make_env("give_way", num_envs=1, seed=0)
print(f"with controller (velocity actions): {env.action_space[0]}")

force_env = vmas.make_env("give_way", num_envs=1, seed=0, use_velocity_controller=False)
print(f"without controller (force actions): {force_env.action_space[0]}")

assert env.action_space[0].high[0] == 0.5
assert abs(force_env.action_space[0].high[0] - 1.1) < 1e-6

######################################################################
# A constant action: track it, or overshoot it
# --------------------------------------------
#
# Send the constant action ``[0.4, 0]`` to agent 0 for 60 steps, then
# ``[0, 0]`` for 60 more. With the controller, 0.4 is a velocity
# target: the agent accelerates to about 0.39 and then actively
# brakes to a stop when the target becomes zero. Without it, 0.4 is a
# constant force: the agent overshoots 0.4 and pins against the
# ``v_range`` cap of 0.5, and with zero force it only coasts down
# through friction and drag.
#


def constant_action_run(env):
    env.reset(seed=0)
    agent = env.world.agents[0]
    for _ in range(60):
        env.step([torch.tensor([[0.4, 0.0]]), torch.zeros(1, 2)])
    velocity = agent.state.vel[0, 0].item()
    for _ in range(60):
        env.step([torch.zeros(1, 2), torch.zeros(1, 2)])
    braked_velocity = agent.state.vel[0, 0].item()
    return velocity, braked_velocity


velocity, braked = constant_action_run(env)
print(f"with controller:    velocity {velocity:.3f}, after braking {braked:.3f}")
assert 0.35 < velocity < 0.4  # tracks the 0.4 target from below
assert abs(braked) < 0.01  # actively brakes to ~0

force_velocity, force_braked = constant_action_run(force_env)
print(
    f"without controller: velocity {force_velocity:.3f}, "
    f"after zero force {force_braked:.3f}"
)
assert force_velocity > 0.45  # 0.4 force overshoots, capped at v_range
assert force_braked > 0.1  # no braking, only coasting

######################################################################
# Adding a controller in your own scenario
# ----------------------------------------
#
# Three pieces of wiring, all in the scenario:
#
# 1. Create the controller after the agent and the world exist and
#    attach it as ``agent.controller``. Set ``u_range`` to the velocity
#    range you want to expose, and ``f_range`` to the force limit the
#    controller may use (it also bounds the integrator, see below).
# 2. Call ``agent.controller.process_force()`` from the scenario's
#    ``process_action`` hook: it reads the desired velocity from
#    ``agent.action.u`` and overwrites it with the computed force,
#    before the dynamics consume it.
# 3. Reset the controller in ``reset_world_at`` so its integral and
#    derivative state do not leak across episodes (``env_index`` is
#    forwarded, so partial resets only clear that env).
#
# ``ctrl_params`` in the default ``"standard"`` form is
# ``[gain, integral_ts, derivative_ts]``; in ``"parallel"`` form it is
# ``[kP, kI, kD]``. A zero integral/derivative term disables it.
#

from vmas.simulator.controllers.velocity_controller import VelocityController
from vmas.simulator.core import Agent, Sphere, World
from vmas.simulator.scenario import BaseScenario


class VelocityTracking(BaseScenario):
    def __init__(self, ctrl_params):
        super().__init__()
        self.ctrl_params = ctrl_params

    def make_world(self, batch_dim, device, **kwargs):
        world = World(batch_dim, device)
        agent = Agent(
            name="agent_0",
            shape=Sphere(radius=0.05),
            u_range=0.5,  # actions are desired velocities in [-0.5, 0.5]
            f_range=10.0,  # force limit available to the controller
        )
        agent.controller = VelocityController(
            agent, world, self.ctrl_params, "standard"
        )
        world.add_agent(agent)
        return world

    def reset_world_at(self, env_index=None):
        rows = self.world.batch_dim if env_index is None else 1
        agent = self.world.agents[0]
        agent.set_pos(
            torch.zeros(rows, 2, device=self.world.device),
            batch_index=env_index,
        )
        agent.set_vel(
            torch.zeros(rows, 2, device=self.world.device),
            batch_index=env_index,
        )
        agent.controller.reset(env_index)

    def observation(self, agent):
        return torch.cat([agent.state.pos, agent.state.vel], dim=-1)

    def reward(self, agent):
        return torch.zeros(self.world.batch_dim, device=self.world.device)

    def process_action(self, agent):
        # Desired velocity in agent.action.u -> force, in place.
        agent.controller.process_force()


######################################################################
# Why the integral term matters: drag
# -----------------------------------
#
# The world applies drag (default ``drag=0.25``): every step each
# entity keeps only ``1 - drag`` of its velocity, so holding a
# constant velocity needs a constant force. A proportional-only
# controller ``[5, 0, 0]`` only produces force from a persistent
# velocity error, so it plateaus below the 0.4 target. Adding the
# integral term ``[5, 2, 0]`` accumulates that error until the force
# balances drag, and the velocity reaches the target.
#


def tracking_run(ctrl_params):
    env = vmas.make_env(VelocityTracking(ctrl_params), num_envs=1, seed=0)
    env.reset(seed=0)
    for _ in range(100):
        env.step([torch.tensor([[0.4, 0.0]])])
    return env.world.agents[0].state.vel[0, 0].item()


p_only_velocity = tracking_run([5, 0, 0])
pi_velocity = tracking_run([5, 2, 0])
print(f"P-only [5, 0, 0]: velocity {p_only_velocity:.3f} (target 0.4)")
print(f"PI     [5, 2, 0]: velocity {pi_velocity:.3f} (target 0.4)")
assert p_only_velocity < 0.3  # plateaus: error must persist to fight drag
assert pi_velocity > 0.38  # integral term closes the gap
print("integral action is what cancels the steady-state drag error")

######################################################################
# .. image:: ../../../../../tutorials/simulator/controllers.gif
#    :alt: Velocity controller tracking vs force coasting
#    :width: 100%

# sphinx_gallery_thumbnail_path = "../../tutorials/simulator/controllers.gif"
