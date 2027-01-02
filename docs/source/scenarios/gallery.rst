Scenario gallery
================

Every scenario shipped with VMAS, with its default configuration.
Animations are real VMAS renders (seed 0, random actions); run
``env.render()`` for the interactive viewer.

Policy agents are controlled by your algorithm; scripted agents follow
fixed heuristics. Observation ``[18]`` means an 18-dimensional vector
per agent. Every scenario is created the same way, e.g.
``vmas.make_env("navigation", num_envs=32)``.

.. list-table:: All scenarios
   :header-rows: 1
   :widths: 40 30 30

   * - Scenario
     - Policy agents
     - Observation dim
   * - :ref:`balance <balance>`
     - 3
     - 16
   * - :ref:`ball_passage <ball_passage>`
     - 2
     - 10
   * - :ref:`ball_trajectory <ball_trajectory>`
     - 2
     - 8
   * - :ref:`buzz_wire <buzz_wire>`
     - 2
     - 6
   * - :ref:`discovery <discovery>`
     - 5
     - 19
   * - :ref:`dispersion <dispersion>`
     - 4
     - 16
   * - :ref:`dropout <dropout>`
     - 4
     - 7
   * - :ref:`flocking <flocking>`
     - 4 (+1 scripted)
     - 18
   * - :ref:`football <football>`
     - 3 (+4 scripted)
     - 56
   * - :ref:`give_way <give_way>`
     - 2
     - 4
   * - :ref:`joint_passage <joint_passage>`
     - 2
     - 10
   * - :ref:`joint_passage_size <joint_passage_size>`
     - 2
     - 12
   * - :ref:`multi_give_way <multi_give_way>`
     - 4
     - 7
   * - :ref:`navigation <navigation>`
     - 4
     - 18
   * - :ref:`passage <passage>`
     - 5
     - 8
   * - :ref:`reverse_transport <reverse_transport>`
     - 4
     - 10
   * - :ref:`road_traffic <road_traffic>`
     - 20
     - 32
   * - :ref:`sampling <sampling>`
     - 3
     - 24
   * - :ref:`transport <transport>`
     - 4
     - 11
   * - :ref:`wheel <wheel>`
     - 4
     - 13
   * - :ref:`wind_flocking <wind_flocking>`
     - 2
     - 4

The 21 VMAS scenarios are shown; MPE scenarios are not included.
Action per agent is continuous, dim 2, in every scenario below
(discrete actions are available with ``continuous_actions=False``).

.. _balance:

balance
-------

Agents spaced under a line carry a spherical package on it under gravity up to a goal; dropping the package/line to the floor is penalised.

- Policy agents: 3
- Observation per agent: ``[16]``

.. image:: ../_static/scenarios/balance.gif
   :width: 360px
   :align: center

.. _ball_passage:

ball_passage
------------

Two unconnected agents push a ball through a gap in a wall towards the goal.

- Policy agents: 2
- Observation per agent: ``[10]``

.. image:: ../_static/scenarios/ball_passage.gif
   :width: 360px
   :align: center

.. _ball_trajectory:

ball_trajectory
---------------

Two agents (joint-linked to the ball by default) drive a ball around a circular trajectory at a desired radius/speed.

- Policy agents: 2
- Observation per agent: ``[8]``

.. image:: ../_static/scenarios/ball_trajectory.gif
   :width: 360px
   :align: center

.. _buzz_wire:

buzz_wire
---------

Two agents linked to a ball move it along a narrow straight corridor to the goal without touching the walls.

- Policy agents: 2
- Observation per agent: ``[6]``

.. image:: ../_static/scenarios/buzz_wire.gif
   :width: 360px
   :align: center

.. _discovery:

discovery
---------

A team coordinates to cover targets (2 agents per target by default) as quickly as possible while avoiding collisions.

- Policy agents: 5
- Observation per agent: ``[19]``

.. image:: ../_static/scenarios/discovery.gif
   :width: 360px
   :align: center

.. _dispersion:

dispersion
----------

Agents starting together disperse to reach food/goals spread across the workspace.

- Policy agents: 4
- Observation per agent: ``[16]``

.. image:: ../_static/scenarios/dispersion.gif
   :width: 360px
   :align: center

.. _dropout:

dropout
-------

Only the closest agent should go to the shared goal: team reward for reaching it minus an energy penalty on every agent's movement.

- Policy agents: 4
- Observation per agent: ``[7]``

.. image:: ../_static/scenarios/dropout.gif
   :width: 360px
   :align: center

.. _flocking:

flocking
--------

Agents flock around a moving scripted target, staying together and moving fast while avoiding obstacles and each other.

- Policy agents: 4 (+1 scripted)
- Observation per agent: ``[18]``

.. image:: ../_static/scenarios/flocking.gif
   :width: 360px
   :align: center

.. _football:

football
--------

Blue policy team plays football against a red AI team (default) and must score in the opponent's goal.

- Policy agents: 3 (+4 scripted)
- Observation per agent: ``[56]``

.. image:: ../_static/scenarios/football.gif
   :width: 360px
   :align: center

.. _give_way:

give_way
--------

Two agents swap places in a narrow corridor with an asymmetric passage, each reaching its own coloured goal.

- Policy agents: 2
- Observation per agent: ``[4]``

.. image:: ../_static/scenarios/give_way.gif
   :width: 360px
   :align: center

.. _joint_passage:

joint_passage
-------------

Two identical agents linked by an asymmetric-mass linkage cross a single wall gap and match the goal linkage pose.

- Policy agents: 2
- Observation per agent: ``[10]``

.. image:: ../_static/scenarios/joint_passage.gif
   :width: 360px
   :align: center

.. _joint_passage_size:

joint_passage_size
------------------

Two different-sized agents linked by a linkage cross passages keeping it parallel, then match the goal pose.

- Policy agents: 2
- Observation per agent: ``[12]``

.. image:: ../_static/scenarios/joint_passage_size.gif
   :width: 360px
   :align: center

.. _multi_give_way:

multi_give_way
--------------

Four agents in crossing corridors give way to each other to reach their opposite goals.

- Policy agents: 4
- Observation per agent: ``[7]``

.. image:: ../_static/scenarios/multi_give_way.gif
   :width: 360px
   :align: center

.. _navigation:

navigation
----------

Randomly spawned agents navigate to their individual goals, avoiding collisions (lidar observations by default).

- Policy agents: 4
- Observation per agent: ``[18]``

.. image:: ../_static/scenarios/navigation.gif
   :width: 360px
   :align: center

.. _passage:

passage
-------

Five agents spawned in formation cross a wall passage to reach the matching formation of goals on the other side.

- Policy agents: 5
- Observation per agent: ``[8]``

.. image:: ../_static/scenarios/passage.gif
   :width: 360px
   :align: center

.. _reverse_transport:

reverse_transport
-----------------

Transport variant where agents spawn inside a single large package and push it from inside to the goal.

- Policy agents: 4
- Observation per agent: ``[10]``

.. image:: ../_static/scenarios/reverse_transport.gif
   :width: 360px
   :align: center

.. _road_traffic:

road_traffic
------------

Connected/automated vehicles drive on an HD-map road network (CPM Lab testbed), following lanes/routes and avoiding collisions.

- Policy agents: 20
- Observation per agent: ``[32]``

.. image:: ../_static/scenarios/road_traffic.gif
   :width: 360px
   :align: center

.. _sampling:

sampling
--------

Agents collect samples from an underlying Gaussian-mixture density field; already-sampled grid cells give diminishing reward.

- Policy agents: 3
- Observation per agent: ``[24]``

.. image:: ../_static/scenarios/sampling.gif
   :width: 360px
   :align: center

.. _transport:

transport
---------

Agents cooperatively push a heavy package (box) across the workspace to the goal.

- Policy agents: 4
- Observation per agent: ``[11]``

.. image:: ../_static/scenarios/transport.gif
   :width: 360px
   :align: center

.. _wheel:

wheel
-----

Agents push a centrally constrained line to maximise its absolute angular velocity, like spinning a wheel.

- Policy agents: 4
- Observation per agent: ``[13]``

.. image:: ../_static/scenarios/wheel.gif
   :width: 360px
   :align: center

.. _wind_flocking:

wind_flocking
-------------

Two physically heterogeneous agents flock northwards at a set distance against a north-to-south wind.

- Policy agents: 2
- Observation per agent: ``[4]``

.. image:: ../_static/scenarios/wind_flocking.gif
   :width: 360px
   :align: center
