Passages & physical coupling
============================

Tight spaces, wall gaps, and bodies linked by joints.

.. raw:: html

   <div class="scenario-grid">
   <a class="scenario-card" href="#passage"><img src="../_static/scenarios/passage.gif" alt="passage animation" loading="lazy"><span class="scenario-name">passage</span><span class="scenario-meta">5 agents</span><span class="scenario-purpose">Formation through a wall gap · Medium</span></a>
   <a class="scenario-card" href="#ball_passage"><img src="../_static/scenarios/ball_passage.gif" alt="ball_passage animation" loading="lazy"><span class="scenario-name">ball_passage</span><span class="scenario-meta">2 agents</span><span class="scenario-purpose">Push ball through passage · Medium</span></a>
   <a class="scenario-card" href="#joint_passage"><img src="../_static/scenarios/joint_passage.gif" alt="joint_passage animation" loading="lazy"><span class="scenario-name">joint_passage</span><span class="scenario-meta">2 agents</span><span class="scenario-purpose">Move a jointed linkage · Hard</span></a>
   <a class="scenario-card" href="#joint_passage_size"><img src="../_static/scenarios/joint_passage_size.gif" alt="joint_passage_size animation" loading="lazy"><span class="scenario-name">joint_passage_size</span><span class="scenario-meta">2 agents</span><span class="scenario-purpose">Jointed linkage, unequal agents · Hard</span></a>
   <a class="scenario-card" href="#buzz_wire"><img src="../_static/scenarios/buzz_wire.gif" alt="buzz_wire animation" loading="lazy"><span class="scenario-name">buzz_wire</span><span class="scenario-meta">2 agents</span><span class="scenario-purpose">Thread corridor without touching · Hard</span></a>
   <a class="scenario-card" href="#wheel"><img src="../_static/scenarios/wheel.gif" alt="wheel animation" loading="lazy"><span class="scenario-name">wheel</span><span class="scenario-meta">1+ agents (default 4)</span><span class="scenario-purpose">Spin a line by pushing · Medium</span></a>
   <a class="scenario-card" href="#ball_trajectory"><img src="../_static/scenarios/ball_trajectory.gif" alt="ball_trajectory animation" loading="lazy"><span class="scenario-name">ball_trajectory</span><span class="scenario-meta">2 agents</span><span class="scenario-purpose">Track a circular trajectory · Medium-hard</span></a>
   </div>

.. _passage:

passage
~~~~~~~

Five agents spawned in formation cross a wall passage to reach the matching formation of goals on the other side.

.. image:: ../_static/scenarios/passage.gif
   :width: 360px
   :align: center
   :alt: passage — real VMAS render, random actions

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

Two unconnected agents push a ball through a gap in a wall towards the goal.

.. image:: ../_static/scenarios/ball_passage.gif
   :width: 360px
   :align: center
   :alt: ball_passage — real VMAS render, random actions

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

Two identical agents linked by an asymmetric-mass linkage cross a single wall gap and match the goal linkage pose.

.. image:: ../_static/scenarios/joint_passage.gif
   :width: 360px
   :align: center
   :alt: joint_passage — real VMAS render, random actions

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

Two different-sized agents linked by a linkage cross passages keeping it parallel, then match the goal pose.

.. image:: ../_static/scenarios/joint_passage_size.gif
   :width: 360px
   :align: center
   :alt: joint_passage_size — real VMAS render, random actions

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

Two agents linked to a ball move it along a narrow straight corridor to the goal without touching the walls.

.. image:: ../_static/scenarios/buzz_wire.gif
   :width: 360px
   :align: center
   :alt: buzz_wire — real VMAS render, random actions

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 2
   * - Observation
     - ``[6]`` per agent
   * - Reward idea
     - Progress along corridor, wall-touch penalty.
   * - Difficulty / use case
     - Hard — precision.
   * - Key kwargs (defaults)
     - `collision_reward=-10`

.. code-block:: python

    env = vmas.make_env("buzz_wire", num_envs=32)

.. _wheel:

wheel
~~~~~

Agents push a centrally constrained line to maximise its absolute angular velocity, like spinning a wheel.

.. image:: ../_static/scenarios/wheel.gif
   :width: 360px
   :align: center
   :alt: wheel — real VMAS render, random actions

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 1+ (default 4, via ``n_agents``)
   * - Observation
     - varies with agent count — ``[13]`` at default
   * - Reward idea
     - Absolute angular velocity of the line.
   * - Difficulty / use case
     - Medium — torque coordination.
   * - Key kwargs (defaults)
     - `n_agents=4`, `desired_velocity=0.05`

.. code-block:: python

    env = vmas.make_env("wheel", num_envs=32)

.. _ball_trajectory:

ball_trajectory
~~~~~~~~~~~~~~~

Two agents (joint-linked to the ball by default) drive a ball around a circular trajectory at a desired radius/speed.

.. image:: ../_static/scenarios/ball_trajectory.gif
   :width: 360px
   :align: center
   :alt: ball_trajectory — real VMAS render, random actions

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
