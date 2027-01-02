#  Copyright (c) ProrokLab.
#  All rights reserved.


"""

Differentiability: backprop through the simulator
=================================================

Tutorial level: Level 1 — Using the environment. Prerequisite: quickstart.

VMAS is implemented in PyTorch, so with ``grad_enabled=True`` gradients
flow from observations and rewards back to the actions that caused them.
This enables analytic policy gradients and model-based planning through
the true dynamics instead of a learned model.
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
# Backpropagating through several steps
# -------------------------------------
#
# The graph unrolls through time: keep the first step's actions and
# differentiate a loss computed after several steps with respect to
# them. Here the loss is agent 0's final mean observation plus reward,
# five steps after the actions we differentiate.
#

env.reset(seed=0)
first_actions = None
for step in range(5):
    actions = [torch.zeros(4, 2, requires_grad=True) for _ in env.agents]
    if step == 0:
        first_actions = actions
    obs, rewards, dones, infos = env.step(actions)

loss = obs[0].mean() + rewards[0].mean()
grad = torch.autograd.grad(loss, first_actions[0])[0]
print(f"gradient of step-5 loss wrt step-0 actions:\n{grad}")
assert grad.abs().sum() > 0
print("gradients flow through 5 simulator steps")

######################################################################
# Without ``grad_enabled`` there is no graph
# ------------------------------------------
#
# The same code with the default ``grad_enabled=False`` detaches the
# actions, which is faster and uses less memory when you do not need
# derivatives -- for example when training with a score-function
# estimator such as PPO.
#

plain_env = vmas.make_env("navigation", num_envs=4, seed=0, n_agents=2)
plain_env.reset(seed=0)
actions = [torch.zeros(4, 2, requires_grad=True) for _ in plain_env.agents]
obs, rewards, dones, infos = plain_env.step(actions)
print(f"obs requires_grad without grad_enabled: {obs[0].requires_grad}")
assert not obs[0].requires_grad

# sphinx_gallery_thumbnail_path = "../../tutorials/_thumbs/differentiability.png"
