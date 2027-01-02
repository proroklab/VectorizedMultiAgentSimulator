#  Copyright (c) ProrokLab.
#  All rights reserved.


"""

1D camera: seeing colours instead of distances
===============================================

Tutorial level: Level 3 — Inside the simulator. Prerequisite: the sensors tutorial.

``Camera1D`` is a lidar that sees colours: a row of rays spread over a
field of view, centred on the agent's heading, where each ray returns
the RGB colour of the first entity it hits instead of the distance.
With an odd number of rays the middle ray points exactly where the
agent is facing, and rays that hit nothing within ``max_range`` see
the ``background_color``. Like the lidar, measurement is vectorized
over environments and rays.
"""

######################################################################
# Attaching a camera in navigation
# --------------------------------
#
# Sensors live on the agent, so we can add a camera to an existing
# scenario with ``add_sensor``. Note this does not change the
# observation -- you call ``measure()`` yourself and use the result.
# The ``entity_filter`` lambda decides what the rays can see; here we
# keep only entities that collide with the agent (navigation goals are
# non-collidable and ray casting cannot hit them, so they never show
# up). ``measure()`` returns ``(envs, rays, 3)`` RGB values. The field
# of view is centred on the agent's heading; navigation agents do not
# rotate, so here the camera always faces +x.
#

import math

import matplotlib.pyplot as plt
import torch

import vmas
from vmas.simulator.sensors import Camera1D

env = vmas.make_env("navigation", num_envs=4, seed=0, n_agents=4)
env.reset(seed=0)
agent = env.world.agents[0]
camera = Camera1D(
    env.world,
    fov=2 * math.pi / 3,
    n_rays=21,
    max_range=1.0,
    entity_filter=lambda e: e.collides(agent),
    background_color=(0.85, 0.85, 0.85),
)
agent.add_sensor(camera)

colours = camera.measure()
print(f"measurement shape (envs, rays, RGB): {tuple(colours.shape)}")
assert colours.shape == (4, 21, 3)

######################################################################
# What the agent sees during a rollout
# ------------------------------------
#
# Stepping the env with random actions and measuring each step gives
# a 1D image stream. Below is the strip agent 0 sees in env 0 after
# 30 steps: grey is background, coloured cells are other agents in
# front of it. The middle cell is straight ahead.
#

for _ in range(30):
    env.step(env.get_random_actions())
    colours = camera.measure()

strip = colours[0].cpu().numpy()
fig, ax = plt.subplots(figsize=(10, 1.6))
ax.imshow(strip[None, :, :], aspect="auto")
ax.set_xticks(range(0, 21, 2))
ax.set_xticklabels([f"{a:.0f}°" for a in range(-57, 58, 11)])
ax.set_yticks([])
ax.set_xlabel("ray angle relative to heading (left = agent's right)")
ax.set_title("Camera1D output: one RGB pixel per ray")
plt.tight_layout()
plt.show()

######################################################################
# A navigation rollout
# --------------------
#
# Real rendering on the left, the camera strip on the right: the
# agent sees the other agents in front of it (goals are
# non-collidable, so they do not show up).
#
# .. image:: ../../../../../tutorials/simulator/camera.gif
#    :alt: Navigation rollout with Camera1D output strip
#    :width: 100%
#

######################################################################
# Optional distance channel
# -------------------------
#
# By default the camera returns colours only. With
# ``return_distance=True`` the distance travelled by each ray is
# appended as a fourth channel, giving ``(envs, rays, 4)`` — the
# lidar information and the colour in one measurement.
#

camera_with_distance = Camera1D(
    env.world,
    fov=2 * math.pi / 3,
    n_rays=21,
    max_range=1.0,
    entity_filter=lambda e: e.collides(agent),
    background_color=(0.85, 0.85, 0.85),
    return_distance=True,
)
agent.add_sensor(camera_with_distance)
measurement = camera_with_distance.measure()
print(f"with distance: {tuple(measurement.shape)} (RGB + distance)")
assert measurement.shape == (4, 21, 4)
assert torch.allclose(measurement[..., :3], colours)
print("first three channels are the same colours as before")

######################################################################
# Using it in your own scenario
# -----------------------------
#
# Pass the camera to the ``Agent`` constructor in ``make_world`` and
# include ``agent.sensors[-1].measure()`` (flattened) in your
# ``observation`` method, exactly like a lidar. Remember the
# limitation: non-collidable entities (such as goals) are invisible
# to ray casting, so filter them out with ``entity_filter`` as above.

# sphinx_gallery_thumbnail_path = "../../tutorials/simulator/camera.gif"
