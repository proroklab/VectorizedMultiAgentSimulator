#  Copyright (c) ProrokLab.
#  All rights reserved.


"""

Joints: rigidly connecting entities
===================================

Tutorial level: Level 3 — Inside the simulator. Prerequisite: Level 2 (writing scenarios).

A ``Joint`` constrains two entities to keep a fixed distance (and,
optionally, fixed relative rotation), like a rigid rod between them.
The ``joint_passage`` scenario joins two agents with a rod of length
0.5 -- plus a heavy mass attached to the rod -- and asks them to carry
it through a narrow passage, which requires rotating the rod.
"""

######################################################################
# Inspecting the joints of a scenario
# -----------------------------------
#
# ``world.joints`` exposes the low-level ``JointConstraint``\ s the
# physics engine enforces. A joint with ``dist > 0`` is implemented with
# an intermediate landmark (the rod itself, ``joint.landmark``) and two
# constraints, one at each end; the attached mass adds a third.
#

import torch

import vmas

env = vmas.make_env("joint_passage", num_envs=2, seed=0)
env.reset(seed=0)

joint = env.scenario.joint
print(f"joint connects: {joint.entity_a.name} <-> {joint.entity_b.name}")
print(f"rod landmark: {joint.landmark.name}")
for constraint in env.world.joints:
    print(
        f"constraint: {constraint.entity_a.name} <-> "
        f"{constraint.entity_b.name}, dist={constraint.dist}"
    )

######################################################################
# The constraint in action
# ------------------------
#
# Push the agents with random actions for 20 steps. However they move,
# the distance between them stays at the joint length of 0.5: the joint
# forces pull them back whenever the rod would stretch or compress.
# (For stable joint physics the world uses several physics substeps per
# step; ``World.add_joint`` requires ``substeps > 1``.)
#


def agent_distance():
    pos_a, pos_b = (agent.state.pos for agent in env.world.agents)
    return torch.linalg.vector_norm(pos_a - pos_b, dim=-1)


print(f"initial agent distance: {agent_distance().tolist()}")
for _ in range(20):
    env.step(env.get_random_actions())
distance = agent_distance()
print(f"agent distance after 20 random steps: {distance.tolist()}")
assert torch.allclose(distance, torch.full_like(distance, 0.5), atol=0.05)
print("joint keeps the agents 0.5 apart")

######################################################################
# Creating your own joint
# -----------------------
#
# In your own scenario, joints are
# created in ``make_world`` after adding the entities:
#
# .. code-block:: python
#
#     from vmas.simulator.joints import Joint
#
#     world = World(batch_dim, device, substeps=10)  # substeps > 1
#     # ... add agents / landmarks ...
#     joint = Joint(
#         world.agents[0],
#         world.agents[1],
#         anchor_a=(0, 0),   # attachment point, in [-1, 1] entity coords
#         anchor_b=(0, 0),
#         dist=0.5,          # rod length; 0 pins the anchors together
#         rotate_a=True,     # allow rotation around the anchor
#         rotate_b=True,
#         collidable=True,   # the rod itself collides with entities
#     )
#     world.add_joint(joint)
#
# The flags, visually (same push in every panel below):
#
# .. list-table::
#    :header-rows: 1
#
#    * - Setting
#      - Effect
#    * - ``dist=0.5, rotate_a=rotate_b=True``
#      - hinge: rod swings, agents keep their own orientation
#    * - ``rotate_*=False`` + ``fixed_rotation_*``
#      - weld: assembly rotates as one rigid body
#    * - ``dist=0, anchor=(1, 0)``
#      - pin at the edge: agents swing like hinged doors
#    * - ``collidable=True, width>0``
#      - the rod itself blocks other entities (default: passes through)
#    * - chain: ``Joint`` between consecutive entities
#      - a linked chain (as in the ``waterfall`` debug scenario)
#    * - ``Joint(mass, joint.landmark, dist=0)``
#      - a mass attached to the rod itself (as in ``joint_passage``)

######################################################################
# .. image:: ../../../../../tutorials/simulator/joints.gif
#    :alt: Six joint configurations under the same push
#    :width: 100%

# sphinx_gallery_thumbnail_path = "../../tutorials/simulator/joints.gif"
