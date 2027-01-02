Driving
=======

Connected/automated vehicles on a road network.

.. raw:: html

   <div class="scenario-grid">
   <a class="scenario-card" href="#road_traffic"><img src="../_static/scenarios/road_traffic.gif" alt="road_traffic animation" loading="lazy"><span class="scenario-name">road_traffic</span><span class="scenario-meta">1+ agents (default 20)</span><span class="scenario-purpose">Drive routes on a road map · Hard</span></a>
   </div>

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
