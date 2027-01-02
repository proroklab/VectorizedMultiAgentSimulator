Football
========

Team against team.

.. raw:: html

   <div class="scenario-grid">
   <a class="scenario-card" href="#football"><img src="https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/football.gif" alt="football animation" loading="lazy"><span class="scenario-name">football</span><span class="scenario-meta">3 (+4 scripted) agents</span><span class="scenario-purpose">Score goals vs scripted team · Hard</span></a>
   </div>

.. _football:

football
~~~~~~~~

In this scenario, a team of ``n_blue_agents`` play football against a team of
``n_red_agents``. The boolean parameters ``ai_blue_agents`` and
``ai_red_agents`` specify whether each team is controlled by action inputs or a
programmed AI. Consequently, football can be treated as either a cooperative or
competitive task. The reward in this scenario can be tuned with
``dense_reward_ratio``, where a value of 0 denotes a fully sparse reward (1 for
a goal scored, -1 for a goal conceded), and 1 denotes a fully dense reward
(based on the the difference of the "attacking value" of each team, which
considers the distance from the ball to the goal and the presence of open
dribbling/shooting lanes to the goal). Every agent observes its position,
velocity, relative position to the ball, and relative velocity to the ball. The
episode terminates when one team scores a goal.

.. image:: https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/football.gif
   :width: 360px
   :align: center
   :alt: football — real VMAS render, heuristic behaviour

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
