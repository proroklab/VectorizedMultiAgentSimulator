Transport
=========

Move something together that no agent can move alone.

.. raw:: html

   <div class="scenario-grid">
   <a class="scenario-card" href="#transport"><img src="../_static/scenarios/transport.gif" alt="transport animation" loading="lazy"><span class="scenario-name">transport</span><span class="scenario-meta">1+ agents (default 4)</span><span class="scenario-purpose">Push a heavy package to goal · Medium</span></a>
   <a class="scenario-card" href="#reverse_transport"><img src="../_static/scenarios/reverse_transport.gif" alt="reverse_transport animation" loading="lazy"><span class="scenario-name">reverse_transport</span><span class="scenario-meta">1+ agents (default 4)</span><span class="scenario-purpose">Push package from inside · Hard</span></a>
   <a class="scenario-card" href="#balance"><img src="../_static/scenarios/balance.gif" alt="balance animation" loading="lazy"><span class="scenario-name">balance</span><span class="scenario-meta">1+ agents (default 3)</span><span class="scenario-purpose">Balance package on a line · Hard</span></a>
   </div>

.. _transport:

transport
~~~~~~~~~

Agents cooperatively push a heavy package (box) across the workspace to the goal.

.. image:: ../_static/scenarios/transport.gif
   :width: 360px
   :align: center
   :alt: transport — real VMAS render, random actions

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 1+ (default 4, via ``n_agents``)
   * - Observation
     - varies with agent count — ``[11]`` at default
   * - Reward idea
     - Package-to-goal distance shaping.
   * - Difficulty / use case
     - Medium — cooperative pushing.
   * - Key kwargs (defaults)
     - `n_agents=4`, `package_mass=50`

.. code-block:: python

    env = vmas.make_env("transport", num_envs=32)

.. _reverse_transport:

reverse_transport
~~~~~~~~~~~~~~~~~

Transport variant where agents spawn inside a single large package and push it from inside to the goal.

.. image:: ../_static/scenarios/reverse_transport.gif
   :width: 360px
   :align: center
   :alt: reverse_transport — real VMAS render, random actions

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 1+ (default 4, via ``n_agents``)
   * - Observation
     - varies with agent count — ``[10]`` at default
   * - Reward idea
     - Package-to-goal distance, pushing from inside.
   * - Difficulty / use case
     - Hard — constrained contact.
   * - Key kwargs (defaults)
     - `n_agents=4`, `package_mass=50`

.. code-block:: python

    env = vmas.make_env("reverse_transport", num_envs=32)

.. _balance:

balance
~~~~~~~

Agents spaced under a line carry a spherical package on it under gravity up to a goal; dropping the package/line to the floor is penalised.

.. image:: ../_static/scenarios/balance.gif
   :width: 360px
   :align: center
   :alt: balance — real VMAS render, random actions

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 1+ (default 3, via ``n_agents``)
   * - Observation
     - varies with agent count — ``[16]`` at default
   * - Reward idea
     - Package height/goal progress, drop penalties.
   * - Difficulty / use case
     - Hard — gravity, fragile balance.
   * - Key kwargs (defaults)
     - `n_agents=3`, `package_mass=5`

.. code-block:: python

    env = vmas.make_env("balance", num_envs=32)
