Navigation
==========

Get agents to their goals, yielding to each other on the way.

Every VMAS scenario, grouped by the kind of problem it poses. Animations
are real VMAS renders (seed 0, random actions); run ``env.render()`` for
the interactive viewer. Policy agents are controlled by your algorithm;
scripted agents follow fixed heuristics. Observation ``[18]`` means an
18-dimensional vector per agent.

.. raw:: html

   <div class="scenario-grid">
   <a class="scenario-card" href="#navigation"><img src="../_static/scenarios/navigation.gif" alt="navigation animation" loading="lazy"><span class="scenario-name">navigation</span><span class="scenario-meta">1+ agents (default 4)</span><span class="scenario-purpose">Reach your goal, avoid collisions · Easy</span></a>
   <a class="scenario-card" href="#give_way"><img src="../_static/scenarios/give_way.gif" alt="give_way animation" loading="lazy"><span class="scenario-name">give_way</span><span class="scenario-meta">2 agents</span><span class="scenario-purpose">Yield in a shared corridor · Medium</span></a>
   <a class="scenario-card" href="#multi_give_way"><img src="../_static/scenarios/multi_give_way.gif" alt="multi_give_way animation" loading="lazy"><span class="scenario-name">multi_give_way</span><span class="scenario-meta">1+ agents (default 4)</span><span class="scenario-purpose">Four-way corridor negotiation · Hard</span></a>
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
