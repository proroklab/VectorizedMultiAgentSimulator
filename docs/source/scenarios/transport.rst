Transport
=========

Move something together that no agent can move alone.

.. raw:: html

   <div class="scenario-grid">
   <a class="scenario-card" href="#transport"><img src="https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/transport.gif" alt="transport animation" loading="lazy"><span class="scenario-name">transport</span><span class="scenario-meta">1+ agents (default 4)</span><span class="scenario-purpose">Push a heavy package to goal · Medium</span></a>
   <a class="scenario-card" href="#reverse_transport"><img src="https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/reverse_transport.gif" alt="reverse_transport animation" loading="lazy"><span class="scenario-name">reverse_transport</span><span class="scenario-meta">1+ agents (default 4)</span><span class="scenario-purpose">Push package from inside · Hard</span></a>
   <a class="scenario-card" href="#balance"><img src="https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/balance.gif" alt="balance animation" loading="lazy"><span class="scenario-name">balance</span><span class="scenario-meta">1+ agents (default 3)</span><span class="scenario-purpose">Balance package on a line · Hard</span></a>
   </div>

.. _transport:

transport
~~~~~~~~~

In this scenario, ``n_agents``, ``n_packages`` (default 1) and a goal are
spawned at random positions between -1 and 1. Packages are boxes with
``package_mass`` mass (default 50 times agent mass) and ``package_width`` and
``package_length`` as sizes. The goal is for agents to push all packages to the
goal. When all packages overlap with the goal, the scenario ends. Each agent
receives the same reward which is proportional to the sum of the distance
variations between the packages and the goal. In other words, pushing a package
towards the goal will give a positive reward, while pushing it away, a negative
one. Once a package overlaps with the goal, it becomes green and its
contribution to the reward becomes 0. Each agent observes its position,
velocity, relative position to packages, package velocities, relative positions
between packages and the goal and a flag for each package indicating if it is
on the goal. By default packages are very heavy and one agent is barely able to
push them. Agents need to collaborate and push packages together to be able to
move them faster.

.. image:: https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/transport.gif
   :width: 360px
   :align: center
   :alt: transport — real VMAS render, heuristic behaviour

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

This is exactly the same of transport except with ``n_agents`` spawned inside a
single package. All the rest is the same.

.. image:: https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/reverse_transport.gif
   :width: 360px
   :align: center
   :alt: reverse_transport — real VMAS render, heuristic behaviour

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

In this scenario, ``n_agents`` are spawned uniformly spaced out under a line
upon which lies a spherical package of mass ``package_mass``. The team and the
line are spawned at a random X position at the bottom of the environment. The
environment has vertical gravity. If ``random_package_pos_on_line`` is True
(default), the relative X position of the package on the line is random. In the
top half of the environment a goal is spawned. The agents have to carry the
package to the goal. Each agent receives the same reward which is proportional
to the distance variation between the package and the goal. In other words,
getting the package closer to the goal will give a positive reward, while
moving it away, a negative one. The team receives a negative reward of -10 for
making the package or the line fall to the floor. The observations for each
agent are: its position, velocity, relative position to the package, relative
position to the line, relative position between package and goal, package
velocity, line velocity, line angular velocity, and line rotation mod pi. The
environment is done either when the package or the line fall or when the
package touches the goal.

.. image:: https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/balance.gif
   :width: 360px
   :align: center
   :alt: balance — real VMAS render, heuristic behaviour

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 1+ (default 3, via ``n_agents``)
   * - Observation
     - varies with agent count — ``[16]`` at default
   * - Reward idea
     - Package-to-goal distance progress, drop penalties.
   * - Difficulty / use case
     - Hard — gravity, fragile balance.
   * - Key kwargs (defaults)
     - `n_agents=3`, `package_mass=5`

.. code-block:: python

    env = vmas.make_env("balance", num_envs=32)
