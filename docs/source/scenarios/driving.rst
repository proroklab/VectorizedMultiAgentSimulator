Driving
=======

Connected/automated vehicles on a road network.

.. raw:: html

   <div class="scenario-grid">
   <a class="scenario-card" href="#road_traffic"><img src="https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/road_traffic.gif" alt="road_traffic animation" loading="lazy"><span class="scenario-name">road_traffic</span><span class="scenario-meta">1+ agents (default 20)</span><span class="scenario-purpose">Drive routes on a road map · Hard</span></a>
   </div>

.. _road_traffic:

road_traffic
~~~~~~~~~~~~

This scenario provides a MARL benchmark for Connected and Automated Vehicles
(CAVs) using a High-Definition (HD) map from the Cyber-Physical Mobility Lab
(`CPM Lab <https://cpm.embedded.rwth-aachen.de/>`_), an open-source testbed for
CAVs. The map features an eight-lane intersection and a loop-shaped highway
with multiple merge-in and -outs, offering a range of challenging traffic
conditions. Forty loop-shaped reference paths are predefined, allowing for
simulations with infinite durations. You can initialize up to 100 agents, with
a default number of 20. In the event of collisions during training, the
scenario reinitializes all agents, randomly assigning them new reference paths,
initial positions, and speeds. This setup is designed to simulate the
unpredictability of real-world driving. Besides, the observations are designed
to promote sample efficiency and generalization (i.e., agents' ability to
generalize to unseen scenarios). In addition, both ego view and bird's-eye view
are implemented; partial observation is also supported to simulate partially
observable Markov Decision Processes. See `this paper
<https://arxiv.org/abs/2408.07644>`_ for more info.

.. image:: https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/road_traffic.gif
   :width: 360px
   :align: center
   :alt: road_traffic — real VMAS render, heuristic behaviour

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
