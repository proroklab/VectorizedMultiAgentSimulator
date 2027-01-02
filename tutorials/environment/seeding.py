#  Copyright (c) ProrokLab.
#  All rights reserved.


"""

Seeding and reproducibility
===========================

Tutorial level: Level 1 — Using the environment. Prerequisite: quickstart.

VMAS keeps its own random state, separate from the global ``torch``
(and ``numpy`` / ``random``) generators. Seeding an env therefore makes
resets and random actions reproducible without disturbing -- or being
disturbed by -- randomness elsewhere in your program. This tutorial
shows where to pass the seed and the one caveat to know about when
several envs coexist.
"""

######################################################################
# Same seed, same reset
# ---------------------
#
# Passing ``seed`` to ``reset`` restarts the VMAS random stream from
# that seed before respawning, so two resets with the same seed produce
# identical observations. Seeding at creation works too: ``make_env``
# seeds the stream while building the env, so the first (unseeded)
# reset after building with ``seed=7`` is the same draw every time --
# as long as nothing else draws from the stream in between (see the
# caveat at the end of this tutorial).
#

import torch

import vmas

env = vmas.make_env("navigation", num_envs=4, seed=0, n_agents=2)

obs_a = env.reset(seed=42)
obs_b = env.reset(seed=42)
print(f"agent 0 position, env 0: {obs_a[0][0, :2].tolist()}")
assert all(torch.equal(a, b) for a, b in zip(obs_a, obs_b))
print("reset(seed=42) is reproducible")

env_1 = vmas.make_env("navigation", num_envs=4, seed=7, n_agents=2)
obs_1 = env_1.reset()
env_2 = vmas.make_env("navigation", num_envs=4, seed=7, n_agents=2)
obs_2 = env_2.reset()
assert all(torch.equal(a, b) for a, b in zip(obs_1, obs_2))
print("make_env(seed=7) + reset() is reproducible across envs")

######################################################################
# Unseeded resets advance the stream
# ----------------------------------
#
# Without a seed, each reset draws the *next* values from the stream,
# so consecutive resets differ -- this is what you want during
# training. ``env.seed(42)`` restarts the stream explicitly and is
# equivalent to passing the seed to the following reset.
#

obs_c = env.reset()
obs_d = env.reset()
assert not all(torch.equal(a, b) for a, b in zip(obs_c, obs_d))
print("consecutive unseeded resets differ")

env.seed(42)
obs_seeded = env.reset()
assert all(torch.equal(a, b) for a, b in zip(obs_seeded, obs_a))
print("env.seed(42) then reset() equals reset(seed=42)")

######################################################################
# Separate from the global torch RNG
# ----------------------------------
#
# Env operations swap the VMAS random state in, draw from it, and swap
# it back out. Your global ``torch`` stream is left untouched, and
# conversely drawing from the global generator (or reseeding it) does
# not affect a seeded VMAS reset. There is no need to call
# ``torch.manual_seed`` to make VMAS reproducible, and doing so will
# not do it.
#

torch.manual_seed(123)
expected = torch.rand(3)

torch.manual_seed(123)
env.reset(seed=42)
env.step(env.get_random_actions())
actual = torch.rand(3)
assert torch.equal(expected, actual)
print("env reset/step leave the global torch RNG untouched")

torch.manual_seed(1)
obs_a = env.reset(seed=42)
torch.manual_seed(999)
torch.rand(100)  # advance the global stream
obs_b = env.reset(seed=42)
assert all(torch.equal(a, b) for a, b in zip(obs_a, obs_b))
print("seeded resets are immune to the global torch RNG")

######################################################################
# Reproducible random actions
# ---------------------------
#
# ``get_random_actions`` also draws from the VMAS stream, so seeding
# before sampling makes the sampled actions reproducible. This is
# handy for smoke tests and for replaying a fixed random baseline.
#

env.seed(42)
actions_a = env.get_random_actions()
env.seed(42)
actions_b = env.get_random_actions()
assert all(torch.equal(a, b) for a, b in zip(actions_a, actions_b))
print(f"random action after seed(42), agent 0 env 0: {actions_a[0][0].tolist()}")
print("get_random_actions() is reproducible after seeding")

######################################################################
# Caveat: one stream shared by all envs
# -------------------------------------
#
# The VMAS random state is a single stream shared by every env in the
# process, not one stream per env. Unseeded operations on one env
# therefore advance the stream for the others: below, interleaving an
# unseeded reset of ``other_env`` changes what the next unseeded reset
# of ``env`` draws. When several envs coexist and you need a
# reproducible reset, seed at reset time -- ``reset(seed=...)`` pins
# the stream regardless of what other envs did in between.
#

other_env = vmas.make_env("navigation", num_envs=4, seed=0, n_agents=2)

env.reset(seed=42)
next_obs = env.reset()  # next draw from the stream after seed 42

env.reset(seed=42)
other_env.reset()  # consumes part of the shared stream
next_obs_interleaved = env.reset()

assert not all(torch.equal(a, b) for a, b in zip(next_obs, next_obs_interleaved))
print("an interleaved reset of another env changes the next unseeded reset")

obs_pinned = env.reset(seed=42)
assert all(torch.equal(a, b) for a, b in zip(obs_pinned, obs_a))
print("reset(seed=42) stays pinned: seed at reset when envs coexist")

######################################################################
# .. image:: ../../../../../tutorials/environment/seeding.gif
#    :alt: Same seed resets in lockstep; a different seed starts elsewhere
#    :width: 100%

# sphinx_gallery_thumbnail_path = "../../tutorials/environment/seeding.gif"
