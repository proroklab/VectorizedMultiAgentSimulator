Flocking
========

Collective motion around a moving target.

.. raw:: html

   <div class="scenario-grid">
   <a class="scenario-card" href="#flocking"><img src="https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/flocking.gif" alt="flocking animation" loading="lazy"><span class="scenario-name">flocking</span><span class="scenario-meta">4 (+1 scripted) agents</span><span class="scenario-purpose">Flock to a moving target · Medium</span></a>
   </div>

.. _flocking:

flocking
~~~~~~~~

In this scenario, a team of ``n_agents`` has to flock around a target while
staying together and maximising their velocity without colliding with each
other and a number of ``n_obstacles`` obstacles. Agents are penalized for
colliding with each other and with obstacles, and are rewarded for maximising
velocity and minimising the span of the flock (cohesion). Every agent observes
its position, velocity, and LIDAR range measurements to other agents. The
episode terminates after a fixed number of time steps.

.. image:: https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/flocking.gif
   :width: 360px
   :align: center
   :alt: flocking — real VMAS render, heuristic behaviour

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 4 (+1 scripted)
   * - Observation
     - varies with agent count — ``[18]`` at default
   * - Reward idea
     - Cohesion + velocity, collision penalties.
   * - Difficulty / use case
     - Medium — classic flocking.
   * - Key kwargs (defaults)
     - `n_agents=4`, `n_obstacles=5`, `movable_target=True`

.. code-block:: python

    env = vmas.make_env("flocking", num_envs=32)
