Passages & physical coupling
============================

Tight spaces, wall gaps, and bodies linked by joints.

.. raw:: html

   <div class="scenario-grid">
   <a class="scenario-card" href="#passage"><img src="https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/passage.gif" alt="passage animation" loading="lazy"><span class="scenario-name">passage</span><span class="scenario-meta">5 agents</span><span class="scenario-purpose">Formation through a wall gap · Medium</span></a>
   <a class="scenario-card" href="#ball_passage"><img src="https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/ball_passage.gif" alt="ball_passage animation" loading="lazy"><span class="scenario-name">ball_passage</span><span class="scenario-meta">2 agents</span><span class="scenario-purpose">Push ball through passage · Medium</span></a>
   <a class="scenario-card" href="#joint_passage"><img src="https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/joint_passage.gif" alt="joint_passage animation" loading="lazy"><span class="scenario-name">joint_passage</span><span class="scenario-meta">2 agents</span><span class="scenario-purpose">Move a jointed linkage · Hard</span></a>
   <a class="scenario-card" href="#joint_passage_size"><img src="https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/joint_passage_size.gif" alt="joint_passage_size animation" loading="lazy"><span class="scenario-name">joint_passage_size</span><span class="scenario-meta">2 agents</span><span class="scenario-purpose">Jointed linkage, unequal agents · Hard</span></a>
   <a class="scenario-card" href="#buzz_wire"><img src="https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/buzz_wire.gif" alt="buzz_wire animation" loading="lazy"><span class="scenario-name">buzz_wire</span><span class="scenario-meta">2 agents</span><span class="scenario-purpose">Thread corridor without touching · Hard</span></a>
   <a class="scenario-card" href="#wheel"><img src="https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/wheel.gif" alt="wheel animation" loading="lazy"><span class="scenario-name">wheel</span><span class="scenario-meta">1+ agents (default 4)</span><span class="scenario-purpose">Spin a line by pushing · Medium</span></a>
   <a class="scenario-card" href="#ball_trajectory"><img src="https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/ball_trajectory.gif" alt="ball_trajectory animation" loading="lazy"><span class="scenario-name">ball_trajectory</span><span class="scenario-meta">2 agents</span><span class="scenario-purpose">Track a circular trajectory · Medium-hard</span></a>
   </div>

.. _passage:

passage
~~~~~~~

In this scenario, a team of 5 robots is spawned in formation at a random
location in the bottom part of the environment. A simular formation of goals is
spawned at random in the top part. Each robot has to reach its corresponding
goal. In the middle of the environment there is a wall with ``n_passages``.
Each passage is large enough to fit one robot at a time. Each agent receives a
reward which is proportional to the distance variation between itself and the
goal. In other words, getting closer to the goal will give a positive reward,
while moving it away, a negative one. This reward will be shared in case
``shared_reward`` is true. If collisions among robots occur, each robot
involved will get a reward of -10. Each agent observes: its position, velocity,
relative position to the goal and relative position to the center of each
passage. The environment terminates when all the robots reach their goal.

.. image:: https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/passage.gif
   :width: 360px
   :align: center
   :alt: passage — real VMAS render, heuristic behaviour

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 5
   * - Observation
     - ``[8]`` per agent
   * - Reward idea
     - Formation-to-goals distance shaping.
   * - Difficulty / use case
     - Medium — formation keeping through a gap.
   * - Key kwargs (defaults)
     - `n_passages=1`, `shared_reward=False`

.. code-block:: python

    env = vmas.make_env("passage", num_envs=32)

.. _ball_passage:

ball_passage
~~~~~~~~~~~~

This is the same as ``joint_passage.py``, except now the agents are not
connected by linkages and need to push a ball through the passage. The reward
is only dependent on the ball and it's shaped to guide it through the passage.

.. image:: https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/ball_passage.gif
   :width: 360px
   :align: center
   :alt: ball_passage — real VMAS render, heuristic behaviour

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 2
   * - Observation
     - ``[10]`` per agent
   * - Reward idea
     - Ball-to-goal distance shaping.
   * - Difficulty / use case
     - Medium — indirect manipulation.
   * - Key kwargs (defaults)
     - `n_passages=1`, `fixed_passage=False`

.. code-block:: python

    env = vmas.make_env("ball_passage", num_envs=32)

.. _joint_passage:

joint_passage
~~~~~~~~~~~~~

This is the same as ``joint_passage_size.py`` with the difference that the
robots are now physically identical, but the linkage has an asymmetric mass
(black circle). The passage is a single gap, positioned randomly on the wall.
The agents need to cross it while keeping the linkage perpendicular to the wall
and avoiding collisions. The team and the goal are spawned in a random
position, order, and rotation on opposite sides of the passage.

.. image:: https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/joint_passage.gif
   :width: 360px
   :align: center
   :alt: joint_passage — real VMAS render, heuristic behaviour

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 2
   * - Observation
     - ``[10]`` per agent
   * - Reward idea
     - Linkage pose matching (position + angle).
   * - Difficulty / use case
     - Hard — jointed body control.
   * - Key kwargs (defaults)
     - `joint_length=0.5`, `n_passages=1`

.. code-block:: python

    env = vmas.make_env("joint_passage", num_envs=32)

.. _joint_passage_size:

joint_passage_size
~~~~~~~~~~~~~~~~~~

Here, two robots of different sizes (blue circles),connected by a linkage
through two revolute joints, need to cross a passage while keeping the linkage
parallel to it and then match the desired goal position (green circles) on the
other side. The passage is comprised of a bigger and a smaller gap, which are
spawned in a random position and order on the wall, but always at the same
distance between each other. The team is spawned in a random order and position
on the lower side with the linkage always perpendicular to the passage. The
goal is spawned horizontally in a random position on the upper side. Each robot
observes its velocity, relative position to each gap, and relative position to
the goal center. The robots receive a shaped global reward that guides them to
the goal without colliding with the passage.

.. image:: https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/joint_passage_size.gif
   :width: 360px
   :align: center
   :alt: joint_passage_size — real VMAS render, heuristic behaviour

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 2
   * - Observation
     - ``[12]`` per agent
   * - Reward idea
     - Linkage pose matching, different-sized agents.
   * - Difficulty / use case
     - Hard.
   * - Key kwargs (defaults)
     - `joint_length=0.52`, `mass_ratio=1`

.. code-block:: python

    env = vmas.make_env("joint_passage_size", num_envs=32)

.. _buzz_wire:

buzz_wire
~~~~~~~~~

Two agents are connected to a mass through linkages and need to play the `Buzz
Wire game <https://en.wikipedia.org/wiki/Wire_loop_game>`_ in a straight
corridor. Be careful not to touch the borders, or the episode ends!

.. image:: https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/buzz_wire.gif
   :width: 360px
   :align: center
   :alt: buzz_wire — real VMAS render, heuristic behaviour

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 2
   * - Observation
     - ``[6]`` per agent
   * - Reward idea
     - Progress along corridor; touching the borders ends the episode.
   * - Difficulty / use case
     - Hard — precision.
   * - Key kwargs (defaults)
     - `collision_reward=-10`

.. code-block:: python

    env = vmas.make_env("buzz_wire", num_envs=32)

.. _wheel:

wheel
~~~~~

In this scenario, ``n_agents`` are spawned at random positions between -1 and
1. One line with ``line_length`` and ``line_mass`` is spawned in the middle.
The line is constrained in the origin and can rotate. The goal of the agents is
to make the absolute angular velocity of the line match ``desired_velocity``.
Therefore, it is not sufficient for the agents to all push in the extrema of
the line, but they need to organize to achieve, and not exceed, the desired
velocity. Each agent observes its position, velocity, the current angle of the
line module pi, the absolute difference between the current angular velocity of
the line and the desired one, and the relative position to the two line
extrema. The reward is shared and it is the absolute difference between the
current angular velocity of the line and the desired one.

.. image:: https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/wheel.gif
   :width: 360px
   :align: center
   :alt: wheel — real VMAS render, heuristic behaviour

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 1+ (default 4, via ``n_agents``)
   * - Observation
     - varies with agent count — ``[13]`` at default
   * - Reward idea
     - Absolute difference between the line's angular velocity and ``desired_velocity``.
   * - Difficulty / use case
     - Medium — torque coordination.
   * - Key kwargs (defaults)
     - `n_agents=4`, `desired_velocity=0.05`

.. code-block:: python

    env = vmas.make_env("wheel", num_envs=32)

.. _ball_trajectory:

ball_trajectory
~~~~~~~~~~~~~~~

This is the same as ``circle_trajectory.py`` except the trajectory reward is
now dependent on a ball object. Two agents need to drive the ball in a circular
trajectory. If ``joints=True`` the agents are connected to the ball with
linkages.

.. image:: https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/ball_trajectory.gif
   :width: 360px
   :align: center
   :alt: ball_trajectory — real VMAS render, heuristic behaviour

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 2
   * - Observation
     - ``[8]`` per agent
   * - Reward idea
     - Desired radius/speed tracking errors.
   * - Difficulty / use case
     - Medium-hard — trajectory control.
   * - Key kwargs (defaults)
     - `joints=True`, `speed_shaping_factor=1`

.. code-block:: python

    env = vmas.make_env("ball_trajectory", num_envs=32)
