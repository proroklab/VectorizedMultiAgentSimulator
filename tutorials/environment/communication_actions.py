#  Copyright (c) ProrokLab.
#  All rights reserved.


"""

Communication actions
=====================

Tutorial level: Level 1 — Using the environment (advanced). Prerequisite: spaces tutorial.

Agents can exchange learned messages: a scenario sets ``dim_c`` on the
world, and every non-silent agent gets ``dim_c`` extra action dimensions
whose values are delivered to the other agents' observations. We use the
MPE ``simple_speaker_listener`` scenario, where a stationary speaker sees
the listener's goal color and must tell the listener where to go.
"""

######################################################################
# Who can speak, and how wide is the channel?
# -------------------------------------------
#
# The world was created with ``dim_c=3``. The speaker is not silent, so
# its action space has 2 physical + 3 communication dimensions, with the
# message part bounded in ``[0, 1]``. The listener is silent and only
# has its 2 physical dimensions. The speaker observes the goal color
# (3 values); the listener observes its velocity, the relative landmark
# positions, and finally the speaker's 3-value message (11 in total).
#

import torch

import vmas

env = vmas.make_env("simple_speaker_listener", num_envs=2, seed=0)
print(f"communication channel width (world.dim_c): {env.world.dim_c}")
for agent in env.agents:
    print(f"{agent.name}: silent={agent.silent}, movable={agent.movable}")
print(f"action space: {env.action_space}")
print(f"observation space: {env.observation_space}")

######################################################################
# Sending a message
# -----------------
#
# Communication actions are simply appended to the physical action. Here
# the speaker sends the one-hot message ``[1, 0, 0]`` in env 0 and
# ``[0, 0, 1]`` in env 1, while the listener stands still. After the
# step, the last 3 entries of the listener's observation are exactly the
# message that was sent.
#

obs = env.reset(seed=0)
print(f"speaker obs (goal color): {obs[0].tolist()}")

speaker_action = torch.tensor(
    [
        [0.0, 0.0, 1.0, 0.0, 0.0],  # physical (ignored: speaker cannot move) + msg
        [0.0, 0.0, 0.0, 0.0, 1.0],
    ]
)
listener_action = torch.zeros(2, 2)
obs, rewards, dones, infos = env.step([speaker_action, listener_action])

received = obs[1][:, -env.world.dim_c :]
print(f"message received by listener: {received.tolist()}")
assert torch.equal(received, speaker_action[:, -env.world.dim_c :])
print("listener observation ends with the speaker's message")

######################################################################
# Discrete communication
# ----------------------
#
# With ``continuous_actions=False`` the message becomes a single discrete
# symbol: the speaker's space is ``Discrete(27) = 9`` physical
# combinations times ``3`` possible symbols, and the chosen symbol is
# delivered as a one-hot vector in the listener's observation.
#

discrete_env = vmas.make_env(
    "simple_speaker_listener",
    num_envs=2,
    seed=0,
    continuous_actions=False,
)
discrete_env.reset(seed=0)
print(f"discrete action space: {discrete_env.action_space}")

obs, rewards, dones, infos = discrete_env.step(discrete_env.get_random_actions())
received = obs[1][:, -discrete_env.world.dim_c :]
print(f"one-hot message received by listener: {received.tolist()}")
assert torch.allclose(received.sum(dim=-1), torch.ones(2))
print("discrete messages arrive as one-hot vectors")

######################################################################
# The listener acts on the message
# --------------------------------
#
# Below, a hand-written listener decodes the one-hot message, picks the
# landmark of that colour, and drives to it -- the loop a learned
# policy would have to discover. The speaker only ever sends the goal
# colour; it cannot move.
#
# .. image:: ../../../../../tutorials/environment/communication.gif
#    :alt: Speaker messages the goal colour; listener drives to that landmark
#    :width: 100%

# sphinx_gallery_thumbnail_path = "../../tutorials/_thumbs/communication_actions.png"
