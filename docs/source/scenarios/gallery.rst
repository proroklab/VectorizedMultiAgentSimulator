Scenario gallery
================

Every scenario shipped with VMAS, with its default configuration.
Images are schematic renderings of the real world state (seed 0, after
20 random steps); run ``env.render()`` for the interactive viewer.

balance
-------

Agents spaced under a line carry a spherical package on it under gravity up to a goal; dropping the package/line to the floor is penalised.

- Policy agents: 3
- Observation per agent: ``[16]``
- Action per agent: continuous, dim 2 (discrete available)

.. image:: ../_static/scenarios/balance.png
   :width: 420px
   :align: center

.. code-block:: python

    env = vmas.make_env("balance", num_envs=32)

ball_passage
------------

Two unconnected agents push a ball through a gap in a wall towards the goal.

- Policy agents: 2
- Observation per agent: ``[10]``
- Action per agent: continuous, dim 2 (discrete available)

.. image:: ../_static/scenarios/ball_passage.png
   :width: 420px
   :align: center

.. code-block:: python

    env = vmas.make_env("ball_passage", num_envs=32)

ball_trajectory
---------------

Two agents (joint-linked to the ball by default) drive a ball around a circular trajectory at a desired radius/speed.

- Policy agents: 2
- Observation per agent: ``[8]``
- Action per agent: continuous, dim 2 (discrete available)

.. image:: ../_static/scenarios/ball_trajectory.png
   :width: 420px
   :align: center

.. code-block:: python

    env = vmas.make_env("ball_trajectory", num_envs=32)

buzz_wire
---------

Two agents linked to a ball move it along a narrow straight corridor to the goal without touching the walls.

- Policy agents: 2
- Observation per agent: ``[6]``
- Action per agent: continuous, dim 2 (discrete available)

.. image:: ../_static/scenarios/buzz_wire.png
   :width: 420px
   :align: center

.. code-block:: python

    env = vmas.make_env("buzz_wire", num_envs=32)

discovery
---------

A team coordinates to cover targets (2 agents per target by default) as quickly as possible while avoiding collisions.

- Policy agents: 5
- Observation per agent: ``[19]``
- Action per agent: continuous, dim 2 (discrete available)

.. image:: ../_static/scenarios/discovery.png
   :width: 420px
   :align: center

.. code-block:: python

    env = vmas.make_env("discovery", num_envs=32)

dispersion
----------

Agents starting together disperse to reach food/goals spread across the workspace.

- Policy agents: 4
- Observation per agent: ``[16]``
- Action per agent: continuous, dim 2 (discrete available)

.. image:: ../_static/scenarios/dispersion.png
   :width: 420px
   :align: center

.. code-block:: python

    env = vmas.make_env("dispersion", num_envs=32)

dropout
-------

Only the closest agent should go to the shared goal: team reward for reaching it minus an energy penalty on every agent's movement.

- Policy agents: 4
- Observation per agent: ``[7]``
- Action per agent: continuous, dim 2 (discrete available)

.. image:: ../_static/scenarios/dropout.png
   :width: 420px
   :align: center

.. code-block:: python

    env = vmas.make_env("dropout", num_envs=32)

flocking
--------

Agents flock around a moving scripted target, staying together and moving fast while avoiding obstacles and each other.

- Policy agents: 4 (+1 scripted)
- Observation per agent: ``[18]``
- Action per agent: continuous, dim 2 (discrete available)

.. image:: ../_static/scenarios/flocking.png
   :width: 420px
   :align: center

.. code-block:: python

    env = vmas.make_env("flocking", num_envs=32)

football
--------

Blue policy team plays football against a red AI team (default) and must score in the opponent's goal.

- Policy agents: 3 (+4 scripted)
- Observation per agent: ``[56]``
- Action per agent: continuous, dim 2 (discrete available)

.. image:: ../_static/scenarios/football.png
   :width: 420px
   :align: center

.. code-block:: python

    env = vmas.make_env("football", num_envs=32)

give_way
--------

Two agents swap places in a narrow corridor with an asymmetric passage, each reaching its own coloured goal.

- Policy agents: 2
- Observation per agent: ``[4]``
- Action per agent: continuous, dim 2 (discrete available)

.. image:: ../_static/scenarios/give_way.png
   :width: 420px
   :align: center

.. code-block:: python

    env = vmas.make_env("give_way", num_envs=32)

joint_passage
-------------

Two identical agents linked by an asymmetric-mass linkage cross a single wall gap and match the goal linkage pose.

- Policy agents: 2
- Observation per agent: ``[10]``
- Action per agent: continuous, dim 2 (discrete available)

.. image:: ../_static/scenarios/joint_passage.png
   :width: 420px
   :align: center

.. code-block:: python

    env = vmas.make_env("joint_passage", num_envs=32)

joint_passage_size
------------------

Two different-sized agents linked by a linkage cross passages keeping it parallel, then match the goal pose.

- Policy agents: 2
- Observation per agent: ``[12]``
- Action per agent: continuous, dim 2 (discrete available)

.. image:: ../_static/scenarios/joint_passage_size.png
   :width: 420px
   :align: center

.. code-block:: python

    env = vmas.make_env("joint_passage_size", num_envs=32)

multi_give_way
--------------

Four agents in crossing corridors give way to each other to reach their opposite goals.

- Policy agents: 4
- Observation per agent: ``[7]``
- Action per agent: continuous, dim 2 (discrete available)

.. image:: ../_static/scenarios/multi_give_way.png
   :width: 420px
   :align: center

.. code-block:: python

    env = vmas.make_env("multi_give_way", num_envs=32)

navigation
----------

Randomly spawned agents navigate to their individual goals, avoiding collisions (lidar observations by default).

- Policy agents: 4
- Observation per agent: ``[18]``
- Action per agent: continuous, dim 2 (discrete available)

.. image:: ../_static/scenarios/navigation.png
   :width: 420px
   :align: center

.. code-block:: python

    env = vmas.make_env("navigation", num_envs=32)

passage
-------

Five agents spawned in formation cross a wall passage to reach the matching formation of goals on the other side.

- Policy agents: 5
- Observation per agent: ``[8]``
- Action per agent: continuous, dim 2 (discrete available)

.. image:: ../_static/scenarios/passage.png
   :width: 420px
   :align: center

.. code-block:: python

    env = vmas.make_env("passage", num_envs=32)

reverse_transport
-----------------

Transport variant where agents spawn inside a single large package and push it from inside to the goal.

- Policy agents: 4
- Observation per agent: ``[10]``
- Action per agent: continuous, dim 2 (discrete available)

.. image:: ../_static/scenarios/reverse_transport.png
   :width: 420px
   :align: center

.. code-block:: python

    env = vmas.make_env("reverse_transport", num_envs=32)

road_traffic
------------

Connected/automated vehicles drive on an HD-map road network (CPM Lab testbed), following lanes/routes and avoiding collisions.

- Policy agents: 20
- Observation per agent: ``[32]``
- Action per agent: continuous, dim 2 (discrete available)

.. image:: ../_static/scenarios/road_traffic.png
   :width: 420px
   :align: center

.. code-block:: python

    env = vmas.make_env("road_traffic", num_envs=32)

sampling
--------

Agents collect samples from an underlying Gaussian-mixture density field; already-sampled grid cells give diminishing reward.

- Policy agents: 3
- Observation per agent: ``[24]``
- Action per agent: continuous, dim 2 (discrete available)

.. image:: ../_static/scenarios/sampling.png
   :width: 420px
   :align: center

.. code-block:: python

    env = vmas.make_env("sampling", num_envs=32)

transport
---------

Agents cooperatively push a heavy package (box) across the workspace to the goal.

- Policy agents: 4
- Observation per agent: ``[11]``
- Action per agent: continuous, dim 2 (discrete available)

.. image:: ../_static/scenarios/transport.png
   :width: 420px
   :align: center

.. code-block:: python

    env = vmas.make_env("transport", num_envs=32)

wheel
-----

Agents push a centrally constrained line to maximise its absolute angular velocity, like spinning a wheel.

- Policy agents: 4
- Observation per agent: ``[13]``
- Action per agent: continuous, dim 2 (discrete available)

.. image:: ../_static/scenarios/wheel.png
   :width: 420px
   :align: center

.. code-block:: python

    env = vmas.make_env("wheel", num_envs=32)

wind_flocking
-------------

Two physically heterogeneous agents flock northwards at a set distance against a north-to-south wind.

- Policy agents: 2
- Observation per agent: ``[4]``
- Action per agent: continuous, dim 2 (discrete available)

.. image:: ../_static/scenarios/wind_flocking.png
   :width: 420px
   :align: center

.. code-block:: python

    env = vmas.make_env("wind_flocking", num_envs=32)
