Coverage
========

Cover targets and sample density fields as a team.

.. raw:: html

   <div class="scenario-grid">
   <a class="scenario-card" href="#discovery"><img src="https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/discovery.gif" alt="discovery animation" loading="lazy"><span class="scenario-name">discovery</span><span class="scenario-meta">1+ agents (default 5)</span><span class="scenario-purpose">Cover all targets as a team · Medium</span></a>
   <a class="scenario-card" href="#sampling"><img src="https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/sampling.gif" alt="sampling animation" loading="lazy"><span class="scenario-name">sampling</span><span class="scenario-meta">1+ agents (default 3)</span><span class="scenario-purpose">Sample a hidden density field · Medium</span></a>
   </div>

.. _discovery:

discovery
~~~~~~~~~

In this scenario, a team of ``n_agents`` has to coordinate to cover
``n_targets`` targets as quickly as possible while avoiding collisions. A
target is considered covered if ``agents_per_target`` agents have approached a
target at a distance of at least ``covering_range``. After a target is covered,
the ``agents_per_target`` each receive a reward and the target is respawned to
a new random position. Agents receive a penalty if they collide with each
other. Every agent observes its position, velocity, LIDAR range measurements to
other agents and targets (independently). The episode terminates after a fixed
number of time steps.

.. image:: https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/discovery.gif
   :width: 360px
   :align: center
   :alt: discovery — real VMAS render, heuristic behaviour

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

.. _sampling:

sampling
~~~~~~~~

``n_agents`` are spawned randomly in a workspace with an underlying gaussian
density function composed of ``n_gaussians`` modes. Agents need to collect
samples by moving in this field. The field is discretized to a grid and once an
agent visits a cell its sample is collected without replacement and given as
reward to the whole team (or just to the agent if ``shared_rew=False``). Agents
can use a lidar to sens each other. Apart from lidar, position and velocity
observations, each agent observes the values of samples in the 3x3 grid around
it.

.. image:: https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/sampling.gif
   :width: 360px
   :align: center
   :alt: sampling — real VMAS render, heuristic behaviour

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
