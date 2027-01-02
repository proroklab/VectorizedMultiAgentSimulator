#  Copyright (c) ProrokLab.
#  All rights reserved.


"""

Observation and action spaces
=============================

Tutorial level: Level 1 — Using the environment. Prerequisite: quickstart.

VMAS exposes gym-style spaces per agent: ``env.observation_space`` and
``env.action_space`` are tuples (or dicts, with ``dict_spaces=True``) with
one entry per agent. Actions can be continuous, discrete, or
multi-discrete; this tutorial compares the three on the same scenario.
"""

######################################################################
# Continuous actions (the default)
# --------------------------------
#
# Each agent in ``navigation`` is controlled by a 2D force, so its action
# space is ``Box(-1, 1, (2,))`` -- the bounds come from the agent's
# ``u_range``. Observation spaces are unbounded ``Box``\ es whose shape is
# inferred from a first reset. Actions outside the box raise an error
# unless you pass ``clamp_actions=True`` to ``make_env``.
#

import vmas

env = vmas.make_env("navigation", num_envs=4, seed=0, n_agents=2)
env.reset(seed=0)
print(f"continuous action space: {env.action_space}")
print(f"observation space: {env.observation_space}")

actions = env.get_random_actions()
print(f"sampled action shapes: {[tuple(a.shape) for a in actions]}")
print(f"action range: [{actions[0].min():.2f}, {actions[0].max():.2f}]")

######################################################################
# Discrete actions
# ----------------
#
# With ``continuous_actions=False`` each action dimension is discretized
# (3 values by default: push negative, stay, push positive) and the
# combinations are flattened into a single ``Discrete`` space: here
# ``3 * 3 = 9``. A discrete action is then one integer per agent and env,
# so the action tensor has shape ``(num_envs,)``.
#

discrete_env = vmas.make_env(
    "navigation", num_envs=4, seed=0, n_agents=2, continuous_actions=False
)
discrete_env.reset(seed=0)
print(f"discrete action space: {discrete_env.action_space}")

actions = discrete_env.get_random_actions()
print(f"sampled discrete actions (agent 0): {actions[0].tolist()}")
obs, rewards, dones, infos = discrete_env.step(actions)
print(f"stepped with discrete actions, reward shape {tuple(rewards[0].shape)}")

######################################################################
# Multi-discrete actions
# ----------------------
#
# ``multidiscrete_actions=True`` (which requires
# ``continuous_actions=False``) keeps one discrete choice per action
# dimension instead of flattening: ``MultiDiscrete([3, 3])``, with action
# tensors of shape ``(num_envs, 2)``. This is usually the nicer interface
# for factorized policies.
#

multi_env = vmas.make_env(
    "navigation",
    num_envs=4,
    seed=0,
    n_agents=2,
    continuous_actions=False,
    multidiscrete_actions=True,
)
multi_env.reset(seed=0)
print(f"multi-discrete action space: {multi_env.action_space}")

actions = multi_env.get_random_actions()
print(f"sampled multi-discrete actions (agent 0): {actions[0].tolist()}")
obs, rewards, dones, infos = multi_env.step(actions)
print(f"stepped with multi-discrete actions, reward shape {tuple(rewards[0].shape)}")

######################################################################
# The observation space does not change
# -------------------------------------
#
# Switching the action type leaves observations untouched: the same
# scenario produces the same observation space in all three modes.
#

assert env.observation_space == discrete_env.observation_space
assert env.observation_space == multi_env.observation_space
print(f"observation space in all modes: {env.observation_space}")

# sphinx_gallery_thumbnail_path = "../../tutorials/_thumbs/spaces.png"
