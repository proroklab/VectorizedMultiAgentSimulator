Heterogeneity
=============

Tasks that need agents to behave differently from each other.

.. raw:: html

   <div class="scenario-grid">
   <a class="scenario-card" href="#dropout"><img src="../_static/scenarios/dropout.gif" alt="dropout animation" loading="lazy"><span class="scenario-name">dropout</span><span class="scenario-meta">1+ agents (default 4)</span><span class="scenario-purpose">Learn who should move · Medium</span></a>
   <a class="scenario-card" href="#dispersion"><img src="../_static/scenarios/dispersion.gif" alt="dispersion animation" loading="lazy"><span class="scenario-name">dispersion</span><span class="scenario-meta">1+ agents (default 4)</span><span class="scenario-purpose">Spread out to food/goals · Easy-medium</span></a>
   <a class="scenario-card" href="#wind_flocking"><img src="../_static/scenarios/wind_flocking.gif" alt="wind_flocking animation" loading="lazy"><span class="scenario-name">wind_flocking</span><span class="scenario-meta">2 agents</span><span class="scenario-purpose">Flock north against wind · Hard</span></a>
   </div>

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
