Coverage
========

Cover targets and sample density fields as a team.

.. raw:: html

   <div class="scenario-grid">
   <a class="scenario-card" href="#discovery"><img src="../_static/scenarios/discovery.gif" alt="discovery animation" loading="lazy"><span class="scenario-name">discovery</span><span class="scenario-meta">1+ agents (default 5)</span><span class="scenario-purpose">Cover all targets as a team · Medium</span></a>
   <a class="scenario-card" href="#sampling"><img src="../_static/scenarios/sampling.gif" alt="sampling animation" loading="lazy"><span class="scenario-name">sampling</span><span class="scenario-meta">1+ agents (default 3)</span><span class="scenario-purpose">Sample a hidden density field · Medium</span></a>
   </div>

.. _discovery:

discovery
~~~~~~~~~

A team coordinates to cover targets (2 agents per target by default) as quickly as possible while avoiding collisions.

.. image:: ../_static/scenarios/discovery.gif
   :width: 360px
   :align: center
   :alt: discovery — real VMAS render, random actions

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

Agents collect samples from an underlying Gaussian-mixture density field; already-sampled grid cells give diminishing reward.

.. image:: ../_static/scenarios/sampling.gif
   :width: 360px
   :align: center
   :alt: sampling — real VMAS render, random actions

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
