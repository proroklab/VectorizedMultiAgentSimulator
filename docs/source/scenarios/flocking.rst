Flocking
========

Collective motion around a moving target.

.. raw:: html

   <div class="scenario-grid">
   <a class="scenario-card" href="#flocking"><img src="../_static/scenarios/flocking.gif" alt="flocking animation" loading="lazy"><span class="scenario-name">flocking</span><span class="scenario-meta">4 (+1 scripted) agents</span><span class="scenario-purpose">Flock to a moving target · Medium</span></a>
   </div>

.. _flocking:

flocking
~~~~~~~~

Agents flock around a moving scripted target, staying together and moving fast while avoiding obstacles and each other.

.. image:: ../_static/scenarios/flocking.gif
   :width: 360px
   :align: center
   :alt: flocking — real VMAS render, random actions

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 4 (+1 scripted)
   * - Observation
     - varies with agent count — ``[18]`` at default
   * - Reward idea
     - Cohesion + speed towards moving target, collision penalty.
   * - Difficulty / use case
     - Medium — classic flocking.
   * - Key kwargs (defaults)
     - `n_agents=4`, `n_obstacles=5`, `movable_target=True`

.. code-block:: python

    env = vmas.make_env("flocking", num_envs=32)
