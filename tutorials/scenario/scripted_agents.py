#  Copyright (c) ProrokLab.
#  All rights reserved.


"""

Scripted agents and heuristic policies
======================================

Tutorial level: Level 2 — Writing scenarios. Prerequisite: Level 1 tutorials.

Not every agent in a world is controlled by your policy. An agent with
an ``action_script`` is *scripted*: the scenario itself sets its action
at every step, and the agent is hidden from the env interface. This is
how moving targets, opponents and other non-learning actors are built.
Scenarios can also ship a ``HeuristicPolicy`` -- a hand-written policy
for the agents you do control, useful as a baseline. We look at both
in ``flocking``, then write a scripted agent of our own.
"""

######################################################################
# Policy agents vs scripted agents in ``flocking``
# ------------------------------------------------
#
# The flocking world contains 5 agents: a ``target`` plus 4 flocking
# agents. The target has an action script (it flies in a circle), so it
# is a scripted agent: ``env.agents``, the observation/action spaces
# and the rewards only cover the 4 policy agents. Your policy never
# sees an action slot for the target, but the target is still a
# physical agent the flock reacts to.
#

import torch

import vmas

env = vmas.make_env("flocking", num_envs=8, seed=0)
env.reset(seed=0)

print(f"agents in the world: {[agent.name for agent in env.world.agents]}")
print(f"scripted agents: {[agent.name for agent in env.world.scripted_agents]}")
print(f"policy agents (env.agents): {[agent.name for agent in env.agents]}")
print(
    f"spaces: {len(env.observation_space)} observation, "
    f"{len(env.action_space)} action (policy agents only)"
)
assert len(env.world.agents) == 5
assert len(env.agents) == 4
assert [agent.name for agent in env.world.scripted_agents] == ["target"]

######################################################################
# The scripted target moves on its own
# ------------------------------------
#
# Send zero actions for all policy agents: the target still moves,
# driven by its script. Scenarios often expose a switch for this --
# ``movable_target=False`` makes flocking's script output zero force
# (and the target immovable), which is handy for debugging or for a
# static-target variant of the task.
#

target = env.world.scripted_agents[0]
target_start = target.state.pos.clone()
zero_actions = [torch.zeros(8, 2) for _ in env.agents]
for _ in range(50):
    env.step(zero_actions)
displacement = (target.state.pos - target_start).norm(dim=-1).mean()
print(f"target mean displacement under zero policy actions: {displacement:.3f}")
assert displacement > 0.5

frozen_env = vmas.make_env("flocking", num_envs=8, seed=0, movable_target=False)
frozen_env.reset(seed=0)
frozen_target = frozen_env.world.scripted_agents[0]
frozen_start = frozen_target.state.pos.clone()
for _ in range(50):
    frozen_env.step(zero_actions)
frozen_displacement = (frozen_target.state.pos - frozen_start).abs().max()
print(f"target displacement with movable_target=False: {frozen_displacement:.3f}")
assert frozen_displacement == 0

######################################################################
# Writing your own scripted agent
# -------------------------------
#
# Pass ``action_script`` to the ``Agent`` constructor in
# ``make_world``. The script is a callable ``(agent, world)`` invoked
# at every step before the physics; it must set ``agent.action.u`` to
# a ``(batch_dim, action_size)`` tensor within the agent's ``u_range``.
# Here a scripted ``prey`` constantly pushes in +x while the single
# policy agent is left under your control.
#

from vmas.simulator.core import Agent, Sphere, World
from vmas.simulator.scenario import BaseScenario
from vmas.simulator.utils import Color


class Chaser(BaseScenario):
    def make_world(self, batch_dim, device, **kwargs):
        world = World(batch_dim, device)

        def prey_script(agent, world):
            # Constant force in +x, for every parallel env at once.
            agent.action.u = torch.tensor([[0.5, 0.0]], device=world.device).expand(
                world.batch_dim, 2
            )

        self.prey = Agent(
            name="prey",
            shape=Sphere(radius=0.05),
            color=Color.GREEN,
            action_script=prey_script,
        )
        world.add_agent(self.prey)
        world.add_agent(Agent(name="chaser", shape=Sphere(radius=0.05)))
        return world

    def reset_world_at(self, env_index=None):
        rows = self.world.batch_dim if env_index is None else 1
        starts = [(-0.5, 0.0), (0.5, 0.0)]
        for agent, (x, y) in zip(self.world.agents, starts):
            agent.set_pos(
                torch.tensor([[x, y]], device=self.world.device).expand(rows, 2),
                batch_index=env_index,
            )
            agent.set_vel(
                torch.zeros(rows, 2, device=self.world.device),
                batch_index=env_index,
            )

    def observation(self, agent):
        # Own position/velocity plus the prey position relative to us.
        return torch.cat(
            [agent.state.pos, agent.state.vel, self.prey.state.pos - agent.state.pos],
            dim=-1,
        )

    def reward(self, agent):
        return -torch.linalg.vector_norm(agent.state.pos - self.prey.state.pos, dim=-1)


chaser_env = vmas.make_env(Chaser(), num_envs=4, seed=0)
chaser_env.reset(seed=0)
print(f"chaser env policy agents: {[agent.name for agent in chaser_env.agents]}")
prey_start = chaser_env.world.scripted_agents[0].state.pos.clone()
for _ in range(20):
    # One action tensor only: the prey needs none.
    chaser_env.step([torch.zeros(4, 2)])
prey_displacement = (
    (chaser_env.world.scripted_agents[0].state.pos - prey_start).norm(dim=-1).mean()
)
print(f"scripted prey mean displacement: {prey_displacement:.3f}")
assert len(chaser_env.agents) == 1
assert prey_displacement > 0.1

######################################################################
# Heuristic policies as baselines
# -------------------------------
#
# Many scenarios ship a ``HeuristicPolicy`` in their module: a
# hand-written ``compute_action(observation, u_range)`` for the policy
# agents. Rollouts against it (and against random and zero actions)
# give a reference return to sanity-check a learned policy against.
# Below: 200 steps, 8 envs, return summed over agents and steps and
# averaged over envs. ``RandomPolicy`` draws from the global ``torch``
# generator, so we seed that explicitly for reproducibility.
#

from vmas.scenarios.flocking import HeuristicPolicy
from vmas.simulator.heuristic_policy import RandomPolicy


def rollout(policy=None):
    env = vmas.make_env("flocking", num_envs=8, seed=0)
    obs = env.reset(seed=0)
    total_return = 0.0
    for _ in range(200):
        if policy is None:
            actions = [torch.zeros(8, 2) for _ in env.agents]
        else:
            actions = [
                policy.compute_action(agent_obs, agent.u_range)
                for agent_obs, agent in zip(obs, env.agents)
            ]
        obs, rewards, dones, infos = env.step(actions)
        total_return += sum(reward.mean().item() for reward in rewards)
    return total_return


heuristic_return = rollout(HeuristicPolicy(continuous_action=True))
torch.manual_seed(0)
random_return = rollout(RandomPolicy(continuous_action=True))
zero_return = rollout()
print(f"heuristic return: {heuristic_return:.2f}")
print(f"random return:    {random_return:.2f}")
print(f"zero return:      {zero_return:.2f}")
assert heuristic_return > random_return
assert heuristic_return > zero_return
print("the hand-written heuristic beats random and zero baselines")

######################################################################
# .. image:: ../../../../../tutorials/scenario/scripted_agents.gif
#    :alt: Scripted target with heuristic flocking agents
#    :width: 100%

# sphinx_gallery_thumbnail_path = "../../tutorials/scenario/scripted_agents.gif"
