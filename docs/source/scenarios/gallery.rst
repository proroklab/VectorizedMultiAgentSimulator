Scenario gallery
================

Every scenario shipped with VMAS, with its default configuration.
Animations are real VMAS renders (seed 0, random actions); run
``env.render()`` for the interactive viewer.

Policy agents are controlled by your algorithm; scripted agents follow
fixed heuristics. Observation ``[18]`` means an 18-dimensional vector
per agent. Every scenario is created the same way, e.g.
``vmas.make_env("navigation", num_envs=32)``.

balance
-------

Agents spaced under a line carry a spherical package on it under gravity up to a goal; dropping the package/line to the floor is penalised.

- Policy agents: 3
- Observation per agent: ``[16]``
- Action per agent: continuous, dim 2 (discrete available)

.. image:: ../_static/scenarios/balance.gif
   :width: 360px
   :align: center

ball_passage
------------

Two unconnected agents push a ball through a gap in a wall towards the goal.

- Policy agents: 2
- Observation per agent: ``[10]``
- Action per agent: continuous, dim 2 (discrete available)

.. image:: ../_static/scenarios/ball_passage.gif
   :width: 360px
   :align: center

ball_trajectory
---------------

Two agents (joint-linked to the ball by default) drive a ball around a circular trajectory at a desired radius/speed.

- Policy agents: 2
- Observation per agent: ``[8]``
- Action per agent: continuous, dim 2 (discrete available)

.. image:: ../_static/scenarios/ball_trajectory.gif
   :width: 360px
   :align: center

buzz_wire
---------

Two agents linked to a ball move it along a narrow straight corridor to the goal without touching the walls.

- Policy agents: 2
- Observation per agent: ``[6]``
- Action per agent: continuous, dim 2 (discrete available)

.. image:: ../_static/scenarios/buzz_wire.gif
   :width: 360px
   :align: center

discovery
---------

A team coordinates to cover targets (2 agents per target by default) as quickly as possible while avoiding collisions.

- Policy agents: 5
- Observation per agent: ``[19]``
- Action per agent: continuous, dim 2 (discrete available)

.. image:: ../_static/scenarios/discovery.gif
   :width: 360px
   :align: center

dispersion
----------

Agents starting together disperse to reach food/goals spread across the workspace.

- Policy agents: 4
- Observation per agent: ``[16]``
- Action per agent: continuous, dim 2 (discrete available)

.. image:: ../_static/scenarios/dispersion.gif
   :width: 360px
   :align: center

dropout
-------

Only the closest agent should go to the shared goal: team reward for reaching it minus an energy penalty on every agent's movement.

- Policy agents: 4
- Observation per agent: ``[7]``
- Action per agent: continuous, dim 2 (discrete available)

.. image:: ../_static/scenarios/dropout.gif
   :width: 360px
   :align: center

flocking
--------

Agents flock around a moving scripted target, staying together and moving fast while avoiding obstacles and each other.

- Policy agents: 4 (+1 scripted)
- Observation per agent: ``[18]``
- Action per agent: continuous, dim 2 (discrete available)

.. image:: ../_static/scenarios/flocking.gif
   :width: 360px
   :align: center

football
--------

Blue policy team plays football against a red AI team (default) and must score in the opponent's goal.

- Policy agents: 3 (+4 scripted)
- Observation per agent: ``[56]``
- Action per agent: continuous, dim 2 (discrete available)

.. image:: ../_static/scenarios/football.gif
   :width: 360px
   :align: center

give_way
--------

Two agents swap places in a narrow corridor with an asymmetric passage, each reaching its own coloured goal.

- Policy agents: 2
- Observation per agent: ``[4]``
- Action per agent: continuous, dim 2 (discrete available)

.. image:: ../_static/scenarios/give_way.gif
   :width: 360px
   :align: center

joint_passage
-------------

Two identical agents linked by an asymmetric-mass linkage cross a single wall gap and match the goal linkage pose.

- Policy agents: 2
- Observation per agent: ``[10]``
- Action per agent: continuous, dim 2 (discrete available)

.. image:: ../_static/scenarios/joint_passage.gif
   :width: 360px
   :align: center

joint_passage_size
------------------

Two different-sized agents linked by a linkage cross passages keeping it parallel, then match the goal pose.

- Policy agents: 2
- Observation per agent: ``[12]``
- Action per agent: continuous, dim 2 (discrete available)

.. image:: ../_static/scenarios/joint_passage_size.gif
   :width: 360px
   :align: center

multi_give_way
--------------

Four agents in crossing corridors give way to each other to reach their opposite goals.

- Policy agents: 4
- Observation per agent: ``[7]``
- Action per agent: continuous, dim 2 (discrete available)

.. image:: ../_static/scenarios/multi_give_way.gif
   :width: 360px
   :align: center

navigation
----------

Randomly spawned agents navigate to their individual goals, avoiding collisions (lidar observations by default).

- Policy agents: 4
- Observation per agent: ``[18]``
- Action per agent: continuous, dim 2 (discrete available)

.. image:: ../_static/scenarios/navigation.gif
   :width: 360px
   :align: center

passage
-------

Five agents spawned in formation cross a wall passage to reach the matching formation of goals on the other side.

- Policy agents: 5
- Observation per agent: ``[8]``
- Action per agent: continuous, dim 2 (discrete available)

.. image:: ../_static/scenarios/passage.gif
   :width: 360px
   :align: center

reverse_transport
-----------------

Transport variant where agents spawn inside a single large package and push it from inside to the goal.

- Policy agents: 4
- Observation per agent: ``[10]``
- Action per agent: continuous, dim 2 (discrete available)

.. image:: ../_static/scenarios/reverse_transport.gif
   :width: 360px
   :align: center

road_traffic
------------

Connected/automated vehicles drive on an HD-map road network (CPM Lab testbed), following lanes/routes and avoiding collisions.

- Policy agents: 20
- Observation per agent: ``[32]``
- Action per agent: continuous, dim 2 (discrete available)

.. image:: ../_static/scenarios/road_traffic.gif
   :width: 360px
   :align: center

sampling
--------

Agents collect samples from an underlying Gaussian-mixture density field; already-sampled grid cells give diminishing reward.

- Policy agents: 3
- Observation per agent: ``[24]``
- Action per agent: continuous, dim 2 (discrete available)

.. image:: ../_static/scenarios/sampling.gif
   :width: 360px
   :align: center

transport
---------

Agents cooperatively push a heavy package (box) across the workspace to the goal.

- Policy agents: 4
- Observation per agent: ``[11]``
- Action per agent: continuous, dim 2 (discrete available)

.. image:: ../_static/scenarios/transport.gif
   :width: 360px
   :align: center

wheel
-----

Agents push a centrally constrained line to maximise its absolute angular velocity, like spinning a wheel.

- Policy agents: 4
- Observation per agent: ``[13]``
- Action per agent: continuous, dim 2 (discrete available)

.. image:: ../_static/scenarios/wheel.gif
   :width: 360px
   :align: center

wind_flocking
-------------

Two physically heterogeneous agents flock northwards at a set distance against a north-to-south wind.

- Policy agents: 2
- Observation per agent: ``[4]``
- Action per agent: continuous, dim 2 (discrete available)

.. image:: ../_static/scenarios/wind_flocking.gif
   :width: 360px
   :align: center
