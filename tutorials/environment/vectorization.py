#  Copyright (c) ProrokLab.
#  All rights reserved.


"""

Vectorization and partial resets
================================

Tutorial level: Level 1 — Using the environment. Prerequisite: quickstart.

VMAS simulates ``num_envs`` copies of a scenario in one batched tensor
computation. This tutorial shows the batch layout, how to reset a single
environment with ``reset_at`` (for example when one env finishes before
the others).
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
print(f"reward shapes: {[tuple(r.shape) for r in rewards]}")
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
# .. image:: ../../../../../tutorials/environment/vectorization.gif
#    :alt: Eight parallel envs; env 3 resets while the others keep moving
#    :width: 100%

# sphinx_gallery_thumbnail_path = "../../tutorials/environment/vectorization.gif"
