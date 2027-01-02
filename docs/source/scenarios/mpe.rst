MPE
===

The Multi-Agent Particle Environments from the MADDPG paper, reimplemented
in VMAS. Loaded by bare filename like native scenarios; the full list is
``vmas.mpe_scenarios``.

.. raw:: html

   <div class="scenario-grid">
   <a class="scenario-card" href="#simple_spread"><img src="../_static/scenarios/simple_spread.gif" alt="simple_spread animation" loading="lazy"><span class="scenario-name">simple_spread</span><span class="scenario-meta">1+ agents (default 3)</span><span class="scenario-purpose">Cover landmarks, avoid collisions · Easy</span></a>
   <a class="scenario-card" href="#simple_adversary"><img src="../_static/scenarios/simple_adversary.gif" alt="simple_adversary animation" loading="lazy"><span class="scenario-name">simple_adversary</span><span class="scenario-meta">3 agents (1 adversary)</span><span class="scenario-purpose">Hide the target landmark · Medium</span></a>
   <a class="scenario-card" href="#simple_push"><img src="../_static/scenarios/simple_push.gif" alt="simple_push animation" loading="lazy"><span class="scenario-name">simple_push</span><span class="scenario-meta">2 agents (1 adversary)</span><span class="scenario-purpose">Keep-away from the goal · Medium</span></a>
   <a class="scenario-card" href="#simple_tag"><img src="../_static/scenarios/simple_tag.gif" alt="simple_tag animation" loading="lazy"><span class="scenario-name">simple_tag</span><span class="scenario-meta">4 agents (3 adversaries)</span><span class="scenario-purpose">Predator-prey chase · Medium</span></a>
   <a class="scenario-card" href="#simple_world_comm"><img src="../_static/scenarios/simple_world_comm.gif" alt="simple_world_comm animation" loading="lazy"><span class="scenario-name">simple_world_comm</span><span class="scenario-meta">6 agents (4 adversaries)</span><span class="scenario-purpose">Tag with food, forests, comms · Hard</span></a>
   <a class="scenario-card" href="#simple_reference"><img src="../_static/scenarios/simple_reference.gif" alt="simple_reference animation" loading="lazy"><span class="scenario-name">simple_reference</span><span class="scenario-meta">2 agents</span><span class="scenario-purpose">Communicate each other's goals · Hard</span></a>
   <a class="scenario-card" href="#simple_speaker_listener"><img src="../_static/scenarios/simple_speaker_listener.gif" alt="simple_speaker_listener animation" loading="lazy"><span class="scenario-name">simple_speaker_listener</span><span class="scenario-meta">2 agents</span><span class="scenario-purpose">Speaker guides listener · Medium</span></a>
   <a class="scenario-card" href="#simple_crypto"><img src="../_static/scenarios/simple_crypto.gif" alt="simple_crypto animation" loading="lazy"><span class="scenario-name">simple_crypto</span><span class="scenario-meta">3 agents (1 adversary)</span><span class="scenario-purpose">Covert communication · Hard</span></a>
   <a class="scenario-card" href="#simple"><img src="../_static/scenarios/simple.gif" alt="simple animation" loading="lazy"><span class="scenario-name">simple</span><span class="scenario-meta">1 agent</span><span class="scenario-purpose">Reach the landmark · Easy</span></a>
   </div>

.. _simple_spread:

simple_spread
~~~~~~~~~~~~~

Cooperative navigation: agents cover all landmarks (one per agent) while avoiding collisions with each other.

.. image:: ../_static/scenarios/simple_spread.gif
   :width: 360px
   :align: center
   :alt: simple_spread — real VMAS render, random actions

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 1+ (default 3, via ``n_agents``)
   * - Observation
     - varies with agent count — ``[14]`` at default
   * - Reward idea
     - Team reward for landmark coverage, collision penalties.
   * - Difficulty / use case
     - Easy — the classic MPE cooperative task.
   * - Key kwargs (defaults)
     - `n_agents=3`, `obs_agents=True`

.. code-block:: python

    env = vmas.make_env("simple_spread", num_envs=32)

.. _simple_adversary:

simple_adversary
~~~~~~~~~~~~~~~~

Physical deception: good agents must reach the target landmark without revealing which one it is to the adversary.

.. image:: ../_static/scenarios/simple_adversary.gif
   :width: 360px
   :align: center
   :alt: simple_adversary — real VMAS render, random actions

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 3 by default (1 adversary + 2 good, via ``n_agents``/``n_adversaries``)
   * - Observation
     - ``[8]`` adversary, ``[10]`` good agents at default
   * - Reward idea
     - Good agents rewarded for covering the target, penalised if the adversary does; adversary rewarded for reaching it.
   * - Difficulty / use case
     - Medium — deception emerges from covering both landmarks.
   * - Key kwargs (defaults)
     - `n_agents=3`, `n_adversaries=1`

.. code-block:: python

    env = vmas.make_env("simple_adversary", num_envs=32)

.. _simple_push:

simple_push
~~~~~~~~~~~

Keep-away: the agent must reach its goal landmark while the adversary tries to push it away and occupy the goal itself.

.. image:: ../_static/scenarios/simple_push.gif
   :width: 360px
   :align: center
   :alt: simple_push — real VMAS render, random actions

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 2 (1 adversary + 1 agent)
   * - Observation
     - ``[8]`` adversary, ``[19]`` agent
   * - Reward idea
     - Agent rewarded by goal distance; adversary rewarded for being at the goal and keeping the agent away.
   * - Difficulty / use case
     - Medium — direct physical competition.
   * - Key kwargs (defaults)
     - none

.. code-block:: python

    env = vmas.make_env("simple_push", num_envs=32)

.. _simple_tag:

simple_tag
~~~~~~~~~~

Predator-prey: slower adversaries chase a faster good agent around obstacle landmarks; catching it scores for the adversaries.

.. image:: ../_static/scenarios/simple_tag.gif
   :width: 360px
   :align: center
   :alt: simple_tag — real VMAS render, random actions

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 4 by default (3 adversaries + 1 good, via ``num_adversaries``/``num_good_agents``)
   * - Observation
     - ``[16]`` adversaries, ``[14]`` good agent at default
   * - Reward idea
     - Adversaries rewarded for catching the good agent, which is penalised when caught and for leaving the bounds.
   * - Difficulty / use case
     - Medium — the classic MPE competitive task.
   * - Key kwargs (defaults)
     - `num_good_agents=1`, `num_adversaries=3`, `num_landmarks=2`

.. code-block:: python

    env = vmas.make_env("simple_tag", num_envs=32)

.. _simple_world_comm:

simple_world_comm
~~~~~~~~~~~~~~~~~

Simple tag plus food the good agents collect, forests that hide agents inside them, and a leader adversary that sees everyone and can communicate with the other adversaries.

.. image:: ../_static/scenarios/simple_world_comm.gif
   :width: 360px
   :align: center
   :alt: simple_world_comm — real VMAS render, random actions

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 6 by default (4 adversaries incl. leader + 2 good)
   * - Observation
     - ``[60]`` adversaries, ``[56]`` good agents at default
   * - Reward idea
     - Good agents rewarded for food and penalised when caught; adversaries rewarded for catches.
   * - Difficulty / use case
     - Hard — partial observability plus communication.
   * - Key kwargs (defaults)
     - `num_good_agents=2`, `num_adversaries=4`, `num_food=2`, `num_forests=2`

.. code-block:: python

    env = vmas.make_env("simple_world_comm", num_envs=32)

.. _simple_reference:

simple_reference
~~~~~~~~~~~~~~~~

Each agent knows the other's target landmark but not its own, so both must communicate the goal and navigate to it.

.. image:: ../_static/scenarios/simple_reference.gif
   :width: 360px
   :align: center
   :alt: simple_reference — real VMAS render, random actions

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 2
   * - Observation
     - ``[21]`` per agent (includes 10-dim communication)
   * - Reward idea
     - Collective reward based on both agents' distances to their targets.
   * - Difficulty / use case
     - Hard — grounded communication both ways.
   * - Key kwargs (defaults)
     - none (communication dim fixed at 10)

.. code-block:: python

    env = vmas.make_env("simple_reference", num_envs=32)

.. _simple_speaker_listener:

simple_speaker_listener
~~~~~~~~~~~~~~~~~~~~~~~

Cooperative communication: the immobile speaker sees which landmark is the target and must tell the listener, who navigates to it.

.. image:: ../_static/scenarios/simple_speaker_listener.gif
   :width: 360px
   :align: center
   :alt: simple_speaker_listener — real VMAS render, random actions

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 2 (1 speaker + 1 listener)
   * - Observation
     - ``[3]`` speaker, ``[11]`` listener (includes 3-dim communication)
   * - Reward idea
     - Collective reward based on the listener's distance to the target landmark.
   * - Difficulty / use case
     - Medium — the canonical emergent-communication task.
   * - Key kwargs (defaults)
     - none (communication dim fixed at 3)

.. code-block:: python

    env = vmas.make_env("simple_speaker_listener", num_envs=32)

.. _simple_crypto:

simple_crypto
~~~~~~~~~~~~~

Alice sends Bob a private message over a public channel using a shared key; Eve listens and tries to reconstruct it. Agents do not move — only communicate.

.. image:: ../_static/scenarios/simple_crypto.gif
   :width: 360px
   :align: center
   :alt: simple_crypto — real VMAS render, random actions

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 3 (alice, bob, eve)
   * - Observation
     - ``[8]`` alice/bob, ``[4]`` eve at default
   * - Reward idea
     - Alice/Bob rewarded for Bob reconstructing the message, penalised if Eve can.
   * - Difficulty / use case
     - Hard — encryption must emerge.
   * - Key kwargs (defaults)
     - `dim_c=4`

.. code-block:: python

    env = vmas.make_env("simple_crypto", num_envs=32)

.. _simple:

simple
~~~~~~

Single agent rewarded for getting close to a landmark. Not multi-agent — useful for debugging policies.

.. image:: ../_static/scenarios/simple.gif
   :width: 360px
   :align: center
   :alt: simple — real VMAS render, random actions

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 1
   * - Observation
     - ``[4]``
   * - Reward idea
     - Negative squared distance to the landmark.
   * - Difficulty / use case
     - Easy — sanity-check task.
   * - Key kwargs (defaults)
     - none

.. code-block:: python

    env = vmas.make_env("simple", num_envs=32)
