Heterogeneity
=============

Tasks that need agents to behave differently from each other.

.. raw:: html

   <div class="scenario-grid">
   <a class="scenario-card" href="#dropout"><img src="https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/dropout.gif" alt="dropout animation" loading="lazy"><span class="scenario-name">dropout</span><span class="scenario-meta">1+ agents (default 4)</span><span class="scenario-purpose">Learn who should move · Medium</span></a>
   <a class="scenario-card" href="#dispersion"><img src="https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/dispersion.gif" alt="dispersion animation" loading="lazy"><span class="scenario-name">dispersion</span><span class="scenario-meta">1+ agents (default 4)</span><span class="scenario-purpose">Spread out to food/goals · Easy-medium</span></a>
   <a class="scenario-card" href="#wind_flocking"><img src="https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/wind_flocking.gif" alt="wind_flocking animation" loading="lazy"><span class="scenario-name">wind_flocking</span><span class="scenario-meta">2 agents</span><span class="scenario-purpose">Flock north against wind · Hard</span></a>
   </div>

.. _dropout:

dropout
~~~~~~~

In this scenario, ``n_agents`` and a goal are spawned at random positions
between -1 and 1. Agents cannot collide with each other and with the goal. The
reward is shared among all agents. The team receives a reward of 1 when at
least one agent reaches the goal. A penalty is given to the team proportional
to the sum of the magnitude of actions of every agent. This penalises agents
for moving. The impact of the energy reward can be tuned by setting
``energy_coeff``. The default coefficient is 0.02 makes it so that for one
agent it is always worth reaching the goal. The optimal policy consists in
agents sending only the closest agent to the goal and thus saving as much
energy as possible. Every agent observes its position, velocity, relative
position to the goal and a flag that is set when someone reaches the goal. The
environment terminates when when someone reaches the goal. To solve this
environment, communication is needed.

.. image:: https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/dropout.gif
   :width: 360px
   :align: center
   :alt: dropout — real VMAS render, heuristic behaviour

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

In this scenario, ``n_agents`` agents and goals are spawned. All agents spawn
in \[0,0\] and goals spawn at random positions between -1 and 1. Agents cannot
collide with each other and with the goals. Agents are tasked with reaching the
goals. When a goal is reached, the team gets a reward of 1 if ``share_reward``
is true, otherwise the agents which reach that goal in the same step split the
reward of 1. If ``penalise_by_time`` is true, every agent gets an additional
reward of -0.01 at each step. The optimal policy is for agents to disperse and
each tackle a different goal. This requires high coordination and diversity.
Every agent observes its position and velocity. For every goal it also observes
the relative position and a flag indicating if the goal has been already
reached by someone or not. The environment terminates when all the goals are
reached.

.. image:: https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/dispersion.gif
   :width: 360px
   :align: center
   :alt: dispersion — real VMAS render, heuristic behaviour

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 1+ (default 4, via ``n_agents``)
   * - Observation
     - varies with agent count — ``[16]`` at default
   * - Reward idea
     - Reward for reaching spread-out goals.
   * - Difficulty / use case
     - Easy-medium.
   * - Key kwargs (defaults)
     - `n_agents=4`, `share_reward=False`

.. code-block:: python

    env = vmas.make_env("dispersion", num_envs=32)

.. _wind_flocking:

wind_flocking
~~~~~~~~~~~~~

Two agents need to flock at a specified distance northwards. They are rewarded
for their distance and the alignment of their velocity vectors to the
reference. The scenario presents wind from north to south. The agents present
physical heterogeneity: the smaller one has some aerodynamical properties and
can shield the bigger one from wind, thus optimizing the flocking performance.
Thus, the optimal solution to this task consists in the agents performing
heterogeneous wind shielding. See the `SND paper
<https://matteobettini.github.io/publication/system-neural-diversity-measuring-behavioral-heterogeneity-in-multi-agent-learning/>`_
for more info.

.. image:: https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/wind_flocking.gif
   :width: 360px
   :align: center
   :alt: wind_flocking — real VMAS render, heuristic behaviour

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
