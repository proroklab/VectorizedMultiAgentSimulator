#  Copyright (c) ProrokLab.
#  All rights reserved.


"""

Differentiability: backprop through the simulator
=================================================

Tutorial level: Level 1 — Using the environment. Prerequisite: quickstart.

VMAS is implemented in PyTorch, so with ``grad_enabled=True`` gradients
flow from observations and rewards back to the actions that caused them.
That means you can optimise actions directly by gradient descent
through the true dynamics, instead of learning a model first.
"""

######################################################################
# Enabling gradients
# ------------------
#
# By default VMAS detaches actions on entry, so no graph is built. Pass
# ``grad_enabled=True`` to ``make_env`` and give actions that require
# gradients; the returned observations and rewards then carry a
# ``grad_fn``.
#

import torch

import vmas

env = vmas.make_env("navigation", num_envs=4, seed=0, n_agents=2, grad_enabled=True)
env.reset(seed=0)

actions = [torch.zeros(4, 2, requires_grad=True) for _ in env.agents]
obs, rewards, dones, infos = env.step(actions)
print(f"obs requires_grad: {obs[0].requires_grad}")
print(f"reward requires_grad: {rewards[0].requires_grad}")

loss = obs[0].sum() + rewards[0].sum()
loss.backward()
print(f"gradient wrt agent 0 actions:\n{actions[0].grad}")
assert actions[0].grad is not None and actions[0].grad.abs().sum() > 0

######################################################################
# Optimising an action by gradient descent
# ----------------------------------------
#
# The payoff: choose a constant force for agent 0 that brings it close
# to its goal after 50 steps, by differentiating through all 50 steps.
# Navigation observations start with ``[pos (2), vel (2), goal rel. pos
# (2), lidar (12)]``, so the goal offset is ``obs[0][:, 4:6]``.
#

env = vmas.make_env("navigation", num_envs=1, seed=0, n_agents=1, grad_enabled=True)
force = torch.zeros(1, 2, requires_grad=True)
optimizer = torch.optim.Adam([force], lr=0.1)
for iteration in range(60):
    env.reset(seed=0)
    for _ in range(50):
        obs, rewards, dones, infos = env.step([torch.tanh(force)])  # keep in [-1, 1]
    loss = (obs[0][:, 4:6] ** 2).sum()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if iteration % 10 == 0 or iteration == 59:
        print(f"iteration {iteration}: squared goal distance {loss.item():.4f}")
assert loss.item() < 0.05
print(f"optimised constant force: {torch.tanh(force).detach().tolist()}")

######################################################################
# Without ``grad_enabled`` there is no graph
# ------------------------------------------
#
# The same code with the default ``grad_enabled=False`` detaches the
# actions, which is faster and uses less memory when you do not need
# derivatives -- the usual case when training a policy from rewards.
#

plain_env = vmas.make_env("navigation", num_envs=4, seed=0, n_agents=2)
plain_env.reset(seed=0)
actions = [torch.zeros(4, 2, requires_grad=True) for _ in plain_env.agents]
obs, rewards, dones, infos = plain_env.step(actions)
print(f"obs requires_grad without grad_enabled: {obs[0].requires_grad}")
assert not obs[0].requires_grad

######################################################################
# .. image:: ../../../../../tutorials/environment/differentiability.gif
#    :alt: Gradient descent on a constant force, iteration by iteration
#    :width: 100%

# sphinx_gallery_thumbnail_path = "../../tutorials/environment/differentiability.gif"
