#  Copyright (c) ProrokLab.
#  All rights reserved.


"""

Vectorization and partial resets
================================

Tutorial level: Level 1 — Using the environment. Prerequisite: quickstart.

VMAS simulates ``num_envs`` copies of a scenario in one batched tensor
computation. This tutorial shows the batch layout, how to reset a single
environment with ``reset_at`` (for example when one env finishes before
the others), and the dictionary interface enabled by ``dict_spaces``.
"""

######################################################################
# One batch dimension everywhere
# ------------------------------
#
# With ``num_envs=8`` every observation, action and reward carries a
# leading batch dimension of 8. There is no Python loop over envs: a
# single ``step`` advances all of them at once, which is what makes VMAS
# fast on GPU.
#

import torch

import vmas

env = vmas.make_env("navigation", num_envs=8, seed=0, n_agents=2)
obs = env.reset(seed=0)
print(f"obs shapes (8 envs, 2 agents): {[tuple(o.shape) for o in obs]}")

obs, rewards, dones, infos = env.step(env.get_random_actions())
print(f"dones for the 8 envs: {dones.tolist()}")
print(f"step counters: {env.steps.tolist()}")

######################################################################
# Resetting a single env with ``reset_at``
# ----------------------------------------
#
# In a training loop, envs finish at different times. ``reset_at(i)``
# respawns only env ``i`` and zeroes only its step counter; the other
# envs keep their state untouched. Note that it still returns the full
# batched observations for all envs, so you can keep using the same
# tensors and simply continue stepping.
#

positions_before = [agent.state.pos.clone() for agent in env.world.agents]

obs = env.reset_at(3)

print(f"step counters after reset_at(3): {env.steps.tolist()}")
assert env.steps[3] == 0 and env.steps[0] == 1
for agent, before in zip(env.world.agents, positions_before):
    # Env 0 was not touched, env 3 was respawned.
    assert torch.equal(agent.state.pos[0], before[0])
    assert not torch.equal(agent.state.pos[3], before[3])
print("env 0 state unchanged, env 3 respawned")
print(f"reset_at still returns full batch: {[tuple(o.shape) for o in obs]}")

######################################################################
# Dictionary spaces
# -----------------
#
# With ``dict_spaces=True``, observations, rewards and infos come back as
# dictionaries keyed by agent name instead of lists, and ``step`` accepts
# actions in the same format. This is convenient when agents are
# heterogeneous and you address them by name.
#

dict_env = vmas.make_env("navigation", num_envs=4, seed=0, n_agents=2, dict_spaces=True)
obs = dict_env.reset(seed=0)
print(f"dict obs keys: {list(obs)}")
print(f"dict action space: {dict_env.action_space}")

# get_random_actions() always returns a list; zip it with the agent
# names to build the dictionary step() expects.
random_actions = dict_env.get_random_actions()
actions = {agent.name: action for agent, action in zip(dict_env.agents, random_actions)}
obs, rewards, dones, infos = dict_env.step(actions)
mean_rewards = {name: round(r.mean().item(), 4) for name, r in rewards.items()}
print(f"dict rewards (mean over envs): {mean_rewards}")
assert isinstance(obs, dict) and isinstance(rewards, dict)
print("dict_spaces round-trip OK")

# sphinx_gallery_thumbnail_path = "../../tutorials/_thumbs/vectorization.png"
