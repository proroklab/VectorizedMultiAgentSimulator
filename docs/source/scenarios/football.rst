Football
========

Team against team.

.. raw:: html

   <div class="scenario-grid">
   <a class="scenario-card" href="#football"><img src="../_static/scenarios/football.gif" alt="football animation" loading="lazy"><span class="scenario-name">football</span><span class="scenario-meta">3 (+4 scripted) agents</span><span class="scenario-purpose">Score goals vs scripted team · Hard</span></a>
   </div>

.. _football:

football
~~~~~~~~

Blue policy team plays football against a red AI team (default) and must score in the opponent's goal.

.. image:: ../_static/scenarios/football.gif
   :width: 360px
   :align: center
   :alt: football — real VMAS render, random actions

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 3 (+4 scripted)
   * - Observation
     - ``[56]`` per agent
   * - Reward idea
     - Goals scored/conceded plus shaping.
   * - Difficulty / use case
     - Hard — adversarial, scripted opponents by default.
   * - Key kwargs (defaults)
     - `n_blue_agents=3`, `n_red_agents=3`, `ai_red_agents=True`

.. code-block:: python

    env = vmas.make_env("football", num_envs=32)
