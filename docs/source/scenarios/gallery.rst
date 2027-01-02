Scenario gallery
================

Every VMAS scenario, grouped by the kind of problem it poses, plus
the MPE scenarios at the end. Animations are real VMAS renders (seed 0, random
actions); run ``env.render()`` for the interactive viewer.

Policy agents are controlled by your algorithm; scripted agents follow
fixed heuristics. Observation ``[18]`` means an 18-dimensional vector
per agent.

Jump to: `Navigation and coverage`_ · `Cooperation and transport`_ ·
`Passages and coordination`_ · `Flocking and control`_ · `Competition`_ · `MPE`_

Navigation and coverage
-----------------------

Get agents to places: goals, targets, density fields, road networks.

.. raw:: html

   <div class="scenario-grid">
   <a class="scenario-card" href="#navigation"><img src="../_static/scenarios/navigation.gif" alt="navigation animation" loading="lazy"><span class="scenario-name">navigation</span><span class="scenario-meta">1+ agents (default 4)</span><span class="scenario-purpose">Reach your goal, avoid collisions · Easy</span></a>
   <a class="scenario-card" href="#discovery"><img src="../_static/scenarios/discovery.gif" alt="discovery animation" loading="lazy"><span class="scenario-name">discovery</span><span class="scenario-meta">1+ agents (default 5)</span><span class="scenario-purpose">Cover all targets as a team · Medium</span></a>
   <a class="scenario-card" href="#dispersion"><img src="../_static/scenarios/dispersion.gif" alt="dispersion animation" loading="lazy"><span class="scenario-name">dispersion</span><span class="scenario-meta">1+ agents (default 4)</span><span class="scenario-purpose">Spread out to food/goals · Easy-medium</span></a>
   <a class="scenario-card" href="#sampling"><img src="../_static/scenarios/sampling.gif" alt="sampling animation" loading="lazy"><span class="scenario-name">sampling</span><span class="scenario-meta">1+ agents (default 3)</span><span class="scenario-purpose">Sample a hidden density field · Medium</span></a>
   <a class="scenario-card" href="#road_traffic"><img src="../_static/scenarios/road_traffic.gif" alt="road_traffic animation" loading="lazy"><span class="scenario-name">road_traffic</span><span class="scenario-meta">1+ agents (default 20)</span><span class="scenario-purpose">Drive routes on a road map · Hard</span></a>
   </div>

.. _navigation:

navigation
~~~~~~~~~~

Randomly spawned agents navigate to their individual goals, avoiding collisions (lidar observations by default).

.. image:: ../_static/scenarios/navigation.gif
   :width: 360px
   :align: center
   :alt: navigation — real VMAS render, random actions

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 1+ (default 4, via ``n_agents``)
   * - Observation
     - varies with agent count — ``[18]`` at default
   * - Reward idea
     - Distance-to-goal shaping minus collision penalties.
   * - Difficulty / use case
     - Easy — the default first VMAS task.
   * - Key kwargs (defaults)
     - `n_agents=4`, `collisions=True`, `lidar_range=0.35`

.. code-block:: python

    env = vmas.make_env("navigation", num_envs=32)

.. _discovery:

discovery
~~~~~~~~~

A team coordinates to cover targets (2 agents per target by default) as quickly as possible while avoiding collisions.

.. image:: ../_static/scenarios/discovery.gif
   :width: 360px
   :align: center
   :alt: discovery — real VMAS render, random actions

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 1+ (default 5, via ``n_agents``)
   * - Observation
     - varies with agent count — ``[19]`` at default
   * - Reward idea
     - Team reward for covering targets quickly.
   * - Difficulty / use case
     - Medium — assignment/coordination.
   * - Key kwargs (defaults)
     - `n_agents=5`, `n_targets=7`, `covering_range=0.25`

.. code-block:: python

    env = vmas.make_env("discovery", num_envs=32)

.. _dispersion:

dispersion
~~~~~~~~~~

Agents starting together disperse to reach food/goals spread across the workspace.

.. image:: ../_static/scenarios/dispersion.gif
   :width: 360px
   :align: center
   :alt: dispersion — real VMAS render, random actions

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 1+ (default 4, via ``n_agents``)
   * - Observation
     - varies with agent count — ``[16]`` at default
   * - Reward idea
     - Reward for reaching spread-out food/goals.
   * - Difficulty / use case
     - Easy-medium.
   * - Key kwargs (defaults)
     - `n_agents=4`, `share_reward=False`

.. code-block:: python

    env = vmas.make_env("dispersion", num_envs=32)

.. _sampling:

sampling
~~~~~~~~

Agents collect samples from an underlying Gaussian-mixture density field; already-sampled grid cells give diminishing reward.

.. image:: ../_static/scenarios/sampling.gif
   :width: 360px
   :align: center
   :alt: sampling — real VMAS render, random actions

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 1+ (default 3, via ``n_agents``)
   * - Observation
     - varies with agent count — ``[24]`` at default
   * - Reward idea
     - Sampled density, diminishing returns per grid cell.
   * - Difficulty / use case
     - Medium — exploration of a hidden field.
   * - Key kwargs (defaults)
     - `n_agents=3`, `shared_rew=True`, `grid_spacing=0.05`

.. code-block:: python

    env = vmas.make_env("sampling", num_envs=32)

.. _road_traffic:

road_traffic
~~~~~~~~~~~~

Connected/automated vehicles drive on an HD-map road network (CPM Lab testbed), following lanes/routes and avoiding collisions.

.. image:: ../_static/scenarios/road_traffic.gif
   :width: 360px
   :align: center
   :alt: road_traffic — real VMAS render, random actions

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 1+ (default 20, via ``n_agents``)
   * - Observation
     - varies with agent count — ``[32]`` at default
   * - Reward idea
     - Route progress + velocity, collision penalties.
   * - Difficulty / use case
     - Hard — many agents, HD map, bicycle dynamics.
   * - Key kwargs (defaults)
     - `n_agents=20`, `max_speed=1.0`

.. code-block:: python

    env = vmas.make_env("road_traffic", num_envs=32)

Cooperation and transport
-------------------------

Move something together that no agent can move alone.

.. raw:: html

   <div class="scenario-grid">
   <a class="scenario-card" href="#transport"><img src="../_static/scenarios/transport.gif" alt="transport animation" loading="lazy"><span class="scenario-name">transport</span><span class="scenario-meta">1+ agents (default 4)</span><span class="scenario-purpose">Push a heavy package to goal · Medium</span></a>
   <a class="scenario-card" href="#reverse_transport"><img src="../_static/scenarios/reverse_transport.gif" alt="reverse_transport animation" loading="lazy"><span class="scenario-name">reverse_transport</span><span class="scenario-meta">1+ agents (default 4)</span><span class="scenario-purpose">Push package from inside · Hard</span></a>
   <a class="scenario-card" href="#balance"><img src="../_static/scenarios/balance.gif" alt="balance animation" loading="lazy"><span class="scenario-name">balance</span><span class="scenario-meta">1+ agents (default 3)</span><span class="scenario-purpose">Balance package on a line · Hard</span></a>
   <a class="scenario-card" href="#passage"><img src="../_static/scenarios/passage.gif" alt="passage animation" loading="lazy"><span class="scenario-name">passage</span><span class="scenario-meta">5 agents</span><span class="scenario-purpose">Formation through a wall gap · Medium</span></a>
   <a class="scenario-card" href="#dropout"><img src="../_static/scenarios/dropout.gif" alt="dropout animation" loading="lazy"><span class="scenario-name">dropout</span><span class="scenario-meta">1+ agents (default 4)</span><span class="scenario-purpose">Learn who should move · Medium</span></a>
   </div>

.. _transport:

transport
~~~~~~~~~

Agents cooperatively push a heavy package (box) across the workspace to the goal.

.. image:: ../_static/scenarios/transport.gif
   :width: 360px
   :align: center
   :alt: transport — real VMAS render, random actions

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 1+ (default 4, via ``n_agents``)
   * - Observation
     - varies with agent count — ``[11]`` at default
   * - Reward idea
     - Package-to-goal distance shaping.
   * - Difficulty / use case
     - Medium — cooperative pushing.
   * - Key kwargs (defaults)
     - `n_agents=4`, `package_mass=50`

.. code-block:: python

    env = vmas.make_env("transport", num_envs=32)

.. _reverse_transport:

reverse_transport
~~~~~~~~~~~~~~~~~

Transport variant where agents spawn inside a single large package and push it from inside to the goal.

.. image:: ../_static/scenarios/reverse_transport.gif
   :width: 360px
   :align: center
   :alt: reverse_transport — real VMAS render, random actions

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 1+ (default 4, via ``n_agents``)
   * - Observation
     - varies with agent count — ``[10]`` at default
   * - Reward idea
     - Package-to-goal distance, pushing from inside.
   * - Difficulty / use case
     - Hard — constrained contact.
   * - Key kwargs (defaults)
     - `n_agents=4`, `package_mass=50`

.. code-block:: python

    env = vmas.make_env("reverse_transport", num_envs=32)

.. _balance:

balance
~~~~~~~

Agents spaced under a line carry a spherical package on it under gravity up to a goal; dropping the package/line to the floor is penalised.

.. image:: ../_static/scenarios/balance.gif
   :width: 360px
   :align: center
   :alt: balance — real VMAS render, random actions

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 1+ (default 3, via ``n_agents``)
   * - Observation
     - varies with agent count — ``[16]`` at default
   * - Reward idea
     - Package height/goal progress, drop penalties.
   * - Difficulty / use case
     - Hard — gravity, fragile balance.
   * - Key kwargs (defaults)
     - `n_agents=3`, `package_mass=5`

.. code-block:: python

    env = vmas.make_env("balance", num_envs=32)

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

.. _dropout:

dropout
~~~~~~~

Only the closest agent should go to the shared goal: team reward for reaching it minus an energy penalty on every agent's movement.

.. image:: ../_static/scenarios/dropout.gif
   :width: 360px
   :align: center
   :alt: dropout — real VMAS render, random actions

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 1+ (default 4, via ``n_agents``)
   * - Observation
     - varies with agent count — ``[7]`` at default
   * - Reward idea
     - Shared goal reward minus movement energy.
   * - Difficulty / use case
     - Medium — learn who should act.
   * - Key kwargs (defaults)
     - `n_agents=4`, `start_same_point=False`

.. code-block:: python

    env = vmas.make_env("dropout", num_envs=32)

Passages and coordination
-------------------------

Tight spaces, shared corridors, and linked bodies.

.. raw:: html

   <div class="scenario-grid">
   <a class="scenario-card" href="#give_way"><img src="../_static/scenarios/give_way.gif" alt="give_way animation" loading="lazy"><span class="scenario-name">give_way</span><span class="scenario-meta">2 agents</span><span class="scenario-purpose">Yield in a shared corridor · Medium</span></a>
   <a class="scenario-card" href="#multi_give_way"><img src="../_static/scenarios/multi_give_way.gif" alt="multi_give_way animation" loading="lazy"><span class="scenario-name">multi_give_way</span><span class="scenario-meta">1+ agents (default 4)</span><span class="scenario-purpose">Four-way corridor negotiation · Hard</span></a>
   <a class="scenario-card" href="#ball_passage"><img src="../_static/scenarios/ball_passage.gif" alt="ball_passage animation" loading="lazy"><span class="scenario-name">ball_passage</span><span class="scenario-meta">2 agents</span><span class="scenario-purpose">Push ball through passage · Medium</span></a>
   <a class="scenario-card" href="#joint_passage"><img src="../_static/scenarios/joint_passage.gif" alt="joint_passage animation" loading="lazy"><span class="scenario-name">joint_passage</span><span class="scenario-meta">2 agents</span><span class="scenario-purpose">Move a jointed linkage · Hard</span></a>
   <a class="scenario-card" href="#joint_passage_size"><img src="../_static/scenarios/joint_passage_size.gif" alt="joint_passage_size animation" loading="lazy"><span class="scenario-name">joint_passage_size</span><span class="scenario-meta">2 agents</span><span class="scenario-purpose">Jointed linkage, unequal agents · Hard</span></a>
   <a class="scenario-card" href="#buzz_wire"><img src="../_static/scenarios/buzz_wire.gif" alt="buzz_wire animation" loading="lazy"><span class="scenario-name">buzz_wire</span><span class="scenario-meta">2 agents</span><span class="scenario-purpose">Thread corridor without touching · Hard</span></a>
   </div>

.. _give_way:

give_way
~~~~~~~~

Two agents swap places in a narrow corridor with an asymmetric passage, each reaching its own coloured goal.

.. image:: ../_static/scenarios/give_way.gif
   :width: 360px
   :align: center
   :alt: give_way — real VMAS render, random actions

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 2
   * - Observation
     - ``[4]`` per agent
   * - Reward idea
     - Own-goal distance, collision penalties.
   * - Difficulty / use case
     - Medium — yielding in a corridor.
   * - Key kwargs (defaults)
     - `box_agents=False`, `mirror_passage=False`

.. code-block:: python

    env = vmas.make_env("give_way", num_envs=32)

.. _multi_give_way:

multi_give_way
~~~~~~~~~~~~~~

Four agents in crossing corridors give way to each other to reach their opposite goals.

.. image:: ../_static/scenarios/multi_give_way.gif
   :width: 360px
   :align: center
   :alt: multi_give_way — real VMAS render, random actions

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 1+ (default 4, via ``n_agents``)
   * - Observation
     - varies with agent count — ``[7]`` at default
   * - Reward idea
     - Shared goal reward in crossing corridors.
   * - Difficulty / use case
     - Hard — four-way negotiation.
   * - Key kwargs (defaults)
     - `shared_rew=True`, `comms_range=5`

.. code-block:: python

    env = vmas.make_env("multi_give_way", num_envs=32)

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

Flocking and control
--------------------

Collective motion and precise dynamical control.

.. raw:: html

   <div class="scenario-grid">
   <a class="scenario-card" href="#flocking"><img src="../_static/scenarios/flocking.gif" alt="flocking animation" loading="lazy"><span class="scenario-name">flocking</span><span class="scenario-meta">4 (+1 scripted) agents</span><span class="scenario-purpose">Flock to a moving target · Medium</span></a>
   <a class="scenario-card" href="#wind_flocking"><img src="../_static/scenarios/wind_flocking.gif" alt="wind_flocking animation" loading="lazy"><span class="scenario-name">wind_flocking</span><span class="scenario-meta">2 agents</span><span class="scenario-purpose">Flock north against wind · Hard</span></a>
   <a class="scenario-card" href="#wheel"><img src="../_static/scenarios/wheel.gif" alt="wheel animation" loading="lazy"><span class="scenario-name">wheel</span><span class="scenario-meta">1+ agents (default 4)</span><span class="scenario-purpose">Spin a line by pushing · Medium</span></a>
   <a class="scenario-card" href="#ball_trajectory"><img src="../_static/scenarios/ball_trajectory.gif" alt="ball_trajectory animation" loading="lazy"><span class="scenario-name">ball_trajectory</span><span class="scenario-meta">2 agents</span><span class="scenario-purpose">Track a circular trajectory · Medium-hard</span></a>
   </div>

.. _flocking:

flocking
~~~~~~~~

Agents flock around a moving scripted target, staying together and moving fast while avoiding obstacles and each other.

.. image:: ../_static/scenarios/flocking.gif
   :width: 360px
   :align: center
   :alt: flocking — real VMAS render, random actions

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 4 (+1 scripted)
   * - Observation
     - varies with agent count — ``[18]`` at default
   * - Reward idea
     - Cohesion + speed towards moving target, collision penalty.
   * - Difficulty / use case
     - Medium — classic flocking.
   * - Key kwargs (defaults)
     - `n_agents=4`, `n_obstacles=5`, `movable_target=True`

.. code-block:: python

    env = vmas.make_env("flocking", num_envs=32)

.. _wind_flocking:

wind_flocking
~~~~~~~~~~~~~

Two physically heterogeneous agents flock northwards at a set distance against a north-to-south wind.

.. image:: ../_static/scenarios/wind_flocking.gif
   :width: 360px
   :align: center
   :alt: wind_flocking — real VMAS render, random actions

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 2
   * - Observation
     - ``[4]`` per agent
   * - Reward idea
     - Northward flocking against wind, distance keeping.
   * - Difficulty / use case
     - Hard — heterogeneous agents, wind.
   * - Key kwargs (defaults)
     - `vel_shaping_factor=1`, `wind_shaping_factor=1`

.. code-block:: python

    env = vmas.make_env("wind_flocking", num_envs=32)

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

Competition
-----------

Teams against teams.

.. raw:: html

   <div class="scenario-grid">
   <a class="scenario-card" href="#football"><img src="../_static/scenarios/football.gif" alt="football animation" loading="lazy"><span class="scenario-name">football</span><span class="scenario-meta">3 (+4 scripted) agents</span><span class="scenario-purpose">Score goals vs scripted team · Hard</span></a>
   </div>

.. _football:

football
~~~~~~~~

Blue policy team plays football against a red AI team (default) and must score in the opponent's goal.

.. image:: ../_static/scenarios/football.gif
   :width: 360px
   :align: center
   :alt: football — real VMAS render, random actions

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 3 (+4 scripted)
   * - Observation
     - ``[56]`` per agent
   * - Reward idea
     - Goals scored/conceded plus shaping.
   * - Difficulty / use case
     - Hard — adversarial, scripted opponents by default.
   * - Key kwargs (defaults)
     - `n_blue_agents=3`, `n_red_agents=3`, `ai_red_agents=True`

.. code-block:: python

    env = vmas.make_env("football", num_envs=32)

MPE
---

The Multi-Agent Particle Environments from the MADDPG paper, reimplemented
in VMAS. Loaded by bare filename like native scenarios; the full list is
``vmas.mpe_scenarios``.

.. raw:: html

   <div class="scenario-grid">
   <a class="scenario-card" href="#simple_spread"><img src="../_static/scenarios/simple_spread.gif" alt="simple_spread animation" loading="lazy"><span class="scenario-name">simple_spread</span><span class="scenario-meta">1+ agents (default 3)</span><span class="scenario-purpose">Cover landmarks, avoid collisions · Easy</span></a>
   <a class="scenario-card" href="#simple_adversary"><img src="../_static/scenarios/simple_adversary.gif" alt="simple_adversary animation" loading="lazy"><span class="scenario-name">simple_adversary</span><span class="scenario-meta">3 agents (1 adversary)</span><span class="scenario-purpose">Hide the target landmark · Medium</span></a>
   <a class="scenario-card" href="#simple_push"><img src="../_static/scenarios/simple_push.gif" alt="simple_push animation" loading="lazy"><span class="scenario-name">simple_push</span><span class="scenario-meta">2 agents (1 adversary)</span><span class="scenario-purpose">Keep-away from the goal · Medium</span></a>
   <a class="scenario-card" href="#simple_tag"><img src="../_static/scenarios/simple_tag.gif" alt="simple_tag animation" loading="lazy"><span class="scenario-name">simple_tag</span><span class="scenario-meta">4 agents (3 adversaries)</span><span class="scenario-purpose">Predator-prey chase · Medium</span></a>
   <a class="scenario-card" href="#simple_world_comm"><img src="../_static/scenarios/simple_world_comm.gif" alt="simple_world_comm animation" loading="lazy"><span class="scenario-name">simple_world_comm</span><span class="scenario-meta">6 agents (4 adversaries)</span><span class="scenario-purpose">Tag with food, forests, comms · Hard</span></a>
   <a class="scenario-card" href="#simple_reference"><img src="../_static/scenarios/simple_reference.gif" alt="simple_reference animation" loading="lazy"><span class="scenario-name">simple_reference</span><span class="scenario-meta">2 agents</span><span class="scenario-purpose">Communicate each other's goals · Hard</span></a>
   <a class="scenario-card" href="#simple_speaker_listener"><img src="../_static/scenarios/simple_speaker_listener.gif" alt="simple_speaker_listener animation" loading="lazy"><span class="scenario-name">simple_speaker_listener</span><span class="scenario-meta">2 agents</span><span class="scenario-purpose">Speaker guides listener · Medium</span></a>
   <a class="scenario-card" href="#simple_crypto"><img src="../_static/scenarios/simple_crypto.gif" alt="simple_crypto animation" loading="lazy"><span class="scenario-name">simple_crypto</span><span class="scenario-meta">3 agents (1 adversary)</span><span class="scenario-purpose">Covert communication · Hard</span></a>
   <a class="scenario-card" href="#simple"><img src="../_static/scenarios/simple.gif" alt="simple animation" loading="lazy"><span class="scenario-name">simple</span><span class="scenario-meta">1 agent</span><span class="scenario-purpose">Reach the landmark · Easy</span></a>
   </div>

.. _simple_spread:

simple_spread
~~~~~~~~~~~~~

Cooperative navigation: agents cover all landmarks (one per agent) while avoiding collisions with each other.

.. image:: ../_static/scenarios/simple_spread.gif
   :width: 360px
   :align: center
   :alt: simple_spread — real VMAS render, random actions

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 1+ (default 3, via ``n_agents``)
   * - Observation
     - varies with agent count — ``[14]`` at default
   * - Reward idea
     - Team reward for landmark coverage, collision penalties.
   * - Difficulty / use case
     - Easy — the classic MPE cooperative task.
   * - Key kwargs (defaults)
     - `n_agents=3`, `obs_agents=True`

.. code-block:: python

    env = vmas.make_env("simple_spread", num_envs=32)

.. _simple_adversary:

simple_adversary
~~~~~~~~~~~~~~~~

Physical deception: good agents must reach the target landmark without revealing which one it is to the adversary.

.. image:: ../_static/scenarios/simple_adversary.gif
   :width: 360px
   :align: center
   :alt: simple_adversary — real VMAS render, random actions

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 3 by default (1 adversary + 2 good, via ``n_agents``/``n_adversaries``)
   * - Observation
     - ``[8]`` adversary, ``[10]`` good agents at default
   * - Reward idea
     - Good agents rewarded for covering the target, penalised if the adversary does; adversary rewarded for reaching it.
   * - Difficulty / use case
     - Medium — deception emerges from covering both landmarks.
   * - Key kwargs (defaults)
     - `n_agents=3`, `n_adversaries=1`

.. code-block:: python

    env = vmas.make_env("simple_adversary", num_envs=32)

.. _simple_push:

simple_push
~~~~~~~~~~~

Keep-away: the agent must reach its goal landmark while the adversary tries to push it away and occupy the goal itself.

.. image:: ../_static/scenarios/simple_push.gif
   :width: 360px
   :align: center
   :alt: simple_push — real VMAS render, random actions

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 2 (1 adversary + 1 agent)
   * - Observation
     - ``[8]`` adversary, ``[19]`` agent
   * - Reward idea
     - Agent rewarded by goal distance; adversary rewarded for being at the goal and keeping the agent away.
   * - Difficulty / use case
     - Medium — direct physical competition.
   * - Key kwargs (defaults)
     - none

.. code-block:: python

    env = vmas.make_env("simple_push", num_envs=32)

.. _simple_tag:

simple_tag
~~~~~~~~~~

Predator-prey: slower adversaries chase a faster good agent around obstacle landmarks; catching it scores for the adversaries.

.. image:: ../_static/scenarios/simple_tag.gif
   :width: 360px
   :align: center
   :alt: simple_tag — real VMAS render, random actions

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 4 by default (3 adversaries + 1 good, via ``num_adversaries``/``num_good_agents``)
   * - Observation
     - ``[16]`` adversaries, ``[14]`` good agent at default
   * - Reward idea
     - Adversaries rewarded for catching the good agent, which is penalised when caught and for leaving the bounds.
   * - Difficulty / use case
     - Medium — the classic MPE competitive task.
   * - Key kwargs (defaults)
     - `num_good_agents=1`, `num_adversaries=3`, `num_landmarks=2`

.. code-block:: python

    env = vmas.make_env("simple_tag", num_envs=32)

.. _simple_world_comm:

simple_world_comm
~~~~~~~~~~~~~~~~~

Simple tag plus food the good agents collect, forests that hide agents inside them, and a leader adversary that sees everyone and can communicate with the other adversaries.

.. image:: ../_static/scenarios/simple_world_comm.gif
   :width: 360px
   :align: center
   :alt: simple_world_comm — real VMAS render, random actions

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 6 by default (4 adversaries incl. leader + 2 good)
   * - Observation
     - ``[60]`` adversaries, ``[56]`` good agents at default
   * - Reward idea
     - Good agents rewarded for food and penalised when caught; adversaries rewarded for catches.
   * - Difficulty / use case
     - Hard — partial observability plus communication.
   * - Key kwargs (defaults)
     - `num_good_agents=2`, `num_adversaries=4`, `num_food=2`, `num_forests=2`

.. code-block:: python

    env = vmas.make_env("simple_world_comm", num_envs=32)

.. _simple_reference:

simple_reference
~~~~~~~~~~~~~~~~

Each agent knows the other's target landmark but not its own, so both must communicate the goal and navigate to it.

.. image:: ../_static/scenarios/simple_reference.gif
   :width: 360px
   :align: center
   :alt: simple_reference — real VMAS render, random actions

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 2
   * - Observation
     - ``[21]`` per agent (includes 10-dim communication)
   * - Reward idea
     - Collective reward based on both agents' distances to their targets.
   * - Difficulty / use case
     - Hard — grounded communication both ways.
   * - Key kwargs (defaults)
     - none (communication dim fixed at 10)

.. code-block:: python

    env = vmas.make_env("simple_reference", num_envs=32)

.. _simple_speaker_listener:

simple_speaker_listener
~~~~~~~~~~~~~~~~~~~~~~~

Cooperative communication: the immobile speaker sees which landmark is the target and must tell the listener, who navigates to it.

.. image:: ../_static/scenarios/simple_speaker_listener.gif
   :width: 360px
   :align: center
   :alt: simple_speaker_listener — real VMAS render, random actions

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 2 (1 speaker + 1 listener)
   * - Observation
     - ``[3]`` speaker, ``[11]`` listener (includes 3-dim communication)
   * - Reward idea
     - Collective reward based on the listener's distance to the target landmark.
   * - Difficulty / use case
     - Medium — the canonical emergent-communication task.
   * - Key kwargs (defaults)
     - none (communication dim fixed at 3)

.. code-block:: python

    env = vmas.make_env("simple_speaker_listener", num_envs=32)

.. _simple_crypto:

simple_crypto
~~~~~~~~~~~~~

Alice sends Bob a private message over a public channel using a shared key; Eve listens and tries to reconstruct it. Agents do not move — only communicate.

.. image:: ../_static/scenarios/simple_crypto.gif
   :width: 360px
   :align: center
   :alt: simple_crypto — real VMAS render, random actions

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 3 (alice, bob, eve)
   * - Observation
     - ``[8]`` alice/bob, ``[4]`` eve at default
   * - Reward idea
     - Alice/Bob rewarded for Bob reconstructing the message, penalised if Eve can.
   * - Difficulty / use case
     - Hard — encryption must emerge.
   * - Key kwargs (defaults)
     - `dim_c=4`

.. code-block:: python

    env = vmas.make_env("simple_crypto", num_envs=32)

.. _simple:

simple
~~~~~~

Single agent rewarded for getting close to a landmark. Not multi-agent — useful for debugging policies.

.. image:: ../_static/scenarios/simple.gif
   :width: 360px
   :align: center
   :alt: simple — real VMAS render, random actions

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 1
   * - Observation
     - ``[4]``
   * - Reward idea
     - Negative squared distance to the landmark.
   * - Difficulty / use case
     - Easy — sanity-check task.
   * - Key kwargs (defaults)
     - none

.. code-block:: python

    env = vmas.make_env("simple", num_envs=32)
