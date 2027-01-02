Navigation
==========

Get agents to their goals, yielding to each other on the way.

Every VMAS scenario, grouped by the kind of problem it poses. Animations
are real VMAS renders (seed 0, heuristic behaviour); run ``env.render()`` for
the interactive viewer. Policy agents are controlled by your algorithm;
scripted agents follow fixed heuristics. Observation ``[18]`` means an
18-dimensional vector per agent.

.. raw:: html

   <div class="scenario-grid">
   <a class="scenario-card" href="#navigation"><img src="https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/navigation.gif" alt="navigation animation" loading="lazy"><span class="scenario-name">navigation</span><span class="scenario-meta">1+ agents (default 4)</span><span class="scenario-purpose">Reach your goal, avoid collisions · Easy</span></a>
   <a class="scenario-card" href="#give_way"><img src="https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/give_way.gif" alt="give_way animation" loading="lazy"><span class="scenario-name">give_way</span><span class="scenario-meta">2 agents</span><span class="scenario-purpose">Yield in a shared corridor · Medium</span></a>
   <a class="scenario-card" href="#multi_give_way"><img src="https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/multi_give_way.gif" alt="multi_give_way animation" loading="lazy"><span class="scenario-name">multi_give_way</span><span class="scenario-meta">1+ agents (default 4)</span><span class="scenario-purpose">Four-way corridor negotiation · Hard</span></a>
   </div>

.. _navigation:

navigation
~~~~~~~~~~

Randomly spawned agents need to navigate to their goal. Collisions can be
turned on and agents can use LIDARs to avoid running into each other. Rewards
can be shared or individual. Apart from position, velocity, and lidar readings,
each agent can be set up to observe just the relative distance to its goal, or
its relative distance to *all* goals (in this case the task needs heterogeneous
behavior to be solved). The scenario can also be set up so that multiple agents
share the same goal.

.. image:: https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/navigation.gif
   :width: 360px
   :align: center
   :alt: navigation — real VMAS render, heuristic behaviour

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

In this scenario, two agents and two goals are spawned in a narrow corridor.
The agents need to reach the goal with their color. The agents are standing in
front of each other's goal and thus need to swap places. In the middle of the
corridor there is an asymmetric opening which fits one agent only. Therefore
the optimal policy is for one agent to give way to the other. This requires
heterogeneous behaviour. Each agent observes its position, velocity and the
relative position to its goal. The scenario terminates when both agents reach
their goals.

.. image:: https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/give_way.gif
   :width: 360px
   :align: center
   :alt: give_way — real VMAS render, heuristic behaviour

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

This scenario is an extension of ``give_way.py`` where four agents have to
reach their goal by giving way to each other.

.. image:: https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/multi_give_way.gif
   :width: 360px
   :align: center
   :alt: multi_give_way — real VMAS render, heuristic behaviour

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
