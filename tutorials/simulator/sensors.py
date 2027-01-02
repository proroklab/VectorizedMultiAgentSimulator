#  Copyright (c) ProrokLab.
#  All rights reserved.


"""

Sensors: lidar range measurements
=================================

Tutorial level: Level 3 — Inside the simulator. Prerequisite: Level 2 (writing scenarios).

Agents can carry sensors; the built-in one is a ``Lidar`` that casts
rays around the agent and returns the distance to the nearest entity in
each direction (capped at ``max_range``). In ``navigation`` each agent
has a 12-ray lidar whose readings form the last part of its observation.
"""

######################################################################
# The lidar attached to an agent
# ------------------------------
#
# Sensors live on the agent (``agent.sensors``) and are configured by
# the scenario: here 12 rays over the full circle, range 0.35, filtered
# to only see other agents. ``measure()`` returns one distance per ray
# and env, with ``max_range`` meaning "nothing seen in that direction".
#

import torch

import vmas

env = vmas.make_env("navigation", num_envs=4, seed=0, n_agents=2)
obs = env.reset(seed=0)

lidar = env.world.agents[0].sensors[0]
print(f"sensor type: {type(lidar).__name__}")  # configured by the scenario

measurements = lidar.measure()
print(f"measurement shape (envs, rays): {tuple(measurements.shape)}")
print(f"env 0 readings: {[round(v, 3) for v in measurements[0].tolist()]}")
assert (measurements <= 0.35).all()  # capped at lidar_range

######################################################################
# Where the readings appear in the observation
# --------------------------------------------
#
# The navigation observation is ``[pos (2), vel (2), goal rel. pos (2),
# lidar (12)]`` = 18 values. The scenario stores
# ``max_range - measure()`` so that larger values mean "something is
# close", which is a friendlier signal for learning.
#

n_rays = measurements.shape[-1]
lidar_in_obs = obs[0][:, -n_rays:]
print(f"obs size {obs[0].shape[-1]} = 6 proprioception/goal + {n_rays} lidar")
assert torch.allclose(lidar_in_obs, 0.35 - measurements)
print("last 12 observation entries are max_range - lidar distance")

# Move the other agent close by, and the rays pointing at it shorten.
env.world.agents[1].set_pos(
    env.world.agents[0].state.pos + torch.tensor([0.2, 0.0]),
    batch_index=None,
)
close_measurements = lidar.measure()
print(
    "shortest ray with the other agent 0.2 away: "
    f"{close_measurements[0].min():.3f} (max_range {0.35})"
)
assert close_measurements[0].min() < 0.35

######################################################################
# Configuring the sensor through scenario kwargs
# ----------------------------------------------
#
# Scenarios expose their sensor parameters as ``make_env`` keyword
# arguments. Asking navigation for 24 rays with a longer range changes
# both the sensor and the observation size accordingly.
#

env24 = vmas.make_env(
    "navigation",
    num_envs=2,
    seed=0,
    n_agents=2,
    n_lidar_rays=24,
    lidar_range=0.5,
)
obs24 = env24.reset(seed=0)
lidar24 = env24.world.agents[0].sensors[0]
print(f"24-ray lidar measurement shape: {tuple(lidar24.measure().shape)}")
print(f"observation size now: {obs24[0].shape[-1]}")

######################################################################
# Adding a lidar in your own scenario
# -----------------------------------
#
# Pass sensors to the ``Agent`` constructor in ``make_world``; the
# ``entity_filter`` decides what the rays can hit:
#
# .. code-block:: python
#
#     from vmas.simulator.sensors import Lidar
#
#     agent = Agent(
#         name="agent_0",
#         sensors=[Lidar(world, n_rays=12, max_range=0.35)],
#     )
#
# and include ``agent.sensors[0].measure()`` in your ``observation``
# method. The ``discovery`` scenario goes further and gives each agent
# two lidars (one for targets, one for other agents).

######################################################################
# .. image:: ../../../../../tutorials/simulator/sensors.gif
#    :alt: Lidar rays and per-ray readings as an obstacle approaches
#    :width: 100%

# sphinx_gallery_thumbnail_path = "../../tutorials/simulator/sensors.gif"
