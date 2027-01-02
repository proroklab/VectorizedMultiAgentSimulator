Debug
=====

Debug and dynamics-testbed scenarios (``vmas.debug_scenarios``). Useful for
testing dynamics, controllers and rendering — not for benchmarking.

.. raw:: html

   <div class="scenario-grid">
   <a class="scenario-card" href="#asym_joint"><img src="https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/asym_joint.gif" alt="asym_joint animation" loading="lazy"><span class="scenario-name">asym_joint</span><span class="scenario-meta">2 agents</span><span class="scenario-purpose">Asymmetric jointed package · Debug</span></a>
   <a class="scenario-card" href="#circle_trajectory"><img src="https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/circle_trajectory.gif" alt="circle_trajectory animation" loading="lazy"><span class="scenario-name">circle_trajectory</span><span class="scenario-meta">1 agent</span><span class="scenario-purpose">Follow a circular trajectory · Debug</span></a>
   <a class="scenario-card" href="#diff_drive"><img src="https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/diff_drive.gif" alt="diff_drive animation" loading="lazy"><span class="scenario-name">diff_drive</span><span class="scenario-meta">1+ agents (default 2)</span><span class="scenario-purpose">Differential-drive dynamics · Debug</span></a>
   <a class="scenario-card" href="#drone"><img src="https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/drone.gif" alt="drone animation" loading="lazy"><span class="scenario-name">drone</span><span class="scenario-meta">1+ agents (default 2)</span><span class="scenario-purpose">Drone dynamics · Debug</span></a>
   <a class="scenario-card" href="#goal"><img src="https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/goal.gif" alt="goal animation" loading="lazy"><span class="scenario-name">goal</span><span class="scenario-meta">1 agent</span><span class="scenario-purpose">Reach the goal · Debug</span></a>
   <a class="scenario-card" href="#het_mass"><img src="https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/het_mass.gif" alt="het_mass animation" loading="lazy"><span class="scenario-name">het_mass</span><span class="scenario-meta">2 agents</span><span class="scenario-purpose">Agents with different masses · Debug</span></a>
   <a class="scenario-card" href="#kinematic_bicycle"><img src="https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/kinematic_bicycle.gif" alt="kinematic_bicycle animation" loading="lazy"><span class="scenario-name">kinematic_bicycle</span><span class="scenario-meta">1+ agents (default 2)</span><span class="scenario-purpose">Kinematic bicycle model · Debug</span></a>
   <a class="scenario-card" href="#line_trajectory"><img src="https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/line_trajectory.gif" alt="line_trajectory animation" loading="lazy"><span class="scenario-name">line_trajectory</span><span class="scenario-meta">1 agent</span><span class="scenario-purpose">Follow a line trajectory · Debug</span></a>
   <a class="scenario-card" href="#pollock"><img src="https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/pollock.gif" alt="pollock animation" loading="lazy"><span class="scenario-name">pollock</span><span class="scenario-meta">1+ agents (default 15)</span><span class="scenario-purpose">Many entities stress test · Debug</span></a>
   <a class="scenario-card" href="#vel_control"><img src="https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/vel_control.gif" alt="vel_control animation" loading="lazy"><span class="scenario-name">vel_control</span><span class="scenario-meta">3 agents</span><span class="scenario-purpose">Velocity controllers · Debug</span></a>
   <a class="scenario-card" href="#waterfall"><img src="https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/waterfall.gif" alt="waterfall animation" loading="lazy"><span class="scenario-name">waterfall</span><span class="scenario-meta">1+ agents (default 5)</span><span class="scenario-purpose">Jointed chain waterfall · Debug</span></a>
   </div>

.. _asym_joint:

asym_joint
~~~~~~~~~~

Two agents are connected by a linkage with an asymmetric mass. The agents are
rewarded for bringing the linkage to a vertical position while consuming the
least team energy possible.

.. image:: https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/asym_joint.gif
   :width: 360px
   :align: center
   :alt: asym_joint — real VMAS render, heuristic behaviour

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 2 agents
   * - Observation
     - ``[4]`` per agent at default
   * - Difficulty / use case
     - Debug — dynamics/controller testbed, not for benchmarking.
   * - Key kwargs (defaults)
     - `joint_length=0.5`, `mass_ratio=5`, `asym_package=True`

.. code-block:: python

    env = vmas.make_env("asym_joint", num_envs=32)

.. _circle_trajectory:

circle_trajectory
~~~~~~~~~~~~~~~~~

One agent is rewarded to move in a circle trajectory at the ``desired_radius``.

.. image:: https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/circle_trajectory.gif
   :width: 360px
   :align: center
   :alt: circle_trajectory — real VMAS render, heuristic behaviour

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 1 agent
   * - Observation
     - ``[6]`` per agent at default
   * - Difficulty / use case
     - Debug — dynamics/controller testbed, not for benchmarking.
   * - Key kwargs (defaults)
     - `u_range=1`, `a_range=1`, `dt_delay=0`, `obs_noise=0.0`

.. code-block:: python

    env = vmas.make_env("circle_trajectory", num_envs=32)

.. _diff_drive:

diff_drive
~~~~~~~~~~

An example of the ``diff_drive`` dynamic model constraint. Both agents have
rotational actions which can be controlled interactively. The first agent has
differential drive dynamics. The second agent has standard vmas holonomic
dynamics.

.. image:: https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/diff_drive.gif
   :width: 360px
   :align: center
   :alt: diff_drive — real VMAS render, heuristic behaviour

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 1+ agents (default 2)
   * - Observation
     - ``[4]`` per agent at default
   * - Difficulty / use case
     - Debug — dynamics/controller testbed, not for benchmarking.
   * - Key kwargs (defaults)
     - `n_agents=2`

.. code-block:: python

    env = vmas.make_env("diff_drive", num_envs=32)

.. _drone:

drone
~~~~~

An example of the ``drone`` dynamic model.

.. image:: https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/drone.gif
   :width: 360px
   :align: center
   :alt: drone — real VMAS render, heuristic behaviour

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 1+ agents (default 2)
   * - Observation
     - ``[4]`` per agent at default
   * - Difficulty / use case
     - Debug — dynamics/controller testbed, not for benchmarking.
   * - Key kwargs (defaults)
     - `n_agents=2`

.. code-block:: python

    env = vmas.make_env("drone", num_envs=32)

.. _goal:

goal
~~~~

An agent with a velocity controller is spawned at random in the workspace. It
is rewarded for moving to a randomly initialised goal while consuming the least
energy. The agent observes its velocity and the relative position to the goal.

.. image:: https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/goal.gif
   :width: 360px
   :align: center
   :alt: goal — real VMAS render, heuristic behaviour

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 1 agent
   * - Observation
     - ``[6]`` per agent at default
   * - Difficulty / use case
     - Debug — dynamics/controller testbed, not for benchmarking.
   * - Key kwargs (defaults)
     - `u_range=1`, `a_range=1`, `dt_delay=0`, `obs_noise=0.0`

.. code-block:: python

    env = vmas.make_env("goal", num_envs=32)

.. _het_mass:

het_mass
~~~~~~~~

Two agents with different masses are spawned randomly in the workspace. They
are rewarded for maximising the team maximum speed while minimizing the team
energy expenditure. The optimal policy requires the heavy agent to stay still
while the light agent moves at maximum speed.

.. image:: https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/het_mass.gif
   :width: 360px
   :align: center
   :alt: het_mass — real VMAS render, heuristic behaviour

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 2 agents
   * - Observation
     - ``[4]`` per agent at default
   * - Difficulty / use case
     - Debug — dynamics/controller testbed, not for benchmarking.
   * - Key kwargs (defaults)
     - `green_mass=4`, `blue_mass=2`, `mass_noise=1`

.. code-block:: python

    env = vmas.make_env("het_mass", num_envs=32)

.. _kinematic_bicycle:

kinematic_bicycle
~~~~~~~~~~~~~~~~~

An example of ``kinematic_bicycle`` dynamic model constraint. Both agents have
rotational actions which can be controlled interactively. The first agent has
kinematic bicycle model dynamics. The second agent has standard vmas holonomic
dynamics.

.. image:: https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/kinematic_bicycle.gif
   :width: 360px
   :align: center
   :alt: kinematic_bicycle — real VMAS render, heuristic behaviour

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 1+ agents (default 2)
   * - Observation
     - ``[4]`` per agent at default
   * - Difficulty / use case
     - Debug — dynamics/controller testbed, not for benchmarking.
   * - Key kwargs (defaults)
     - `n_agents=2`, `max_speed=1.0`

.. code-block:: python

    env = vmas.make_env("kinematic_bicycle", num_envs=32)

.. _line_trajectory:

line_trajectory
~~~~~~~~~~~~~~~

One agent is rewarded to move in a line trajectory.

.. image:: https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/line_trajectory.gif
   :width: 360px
   :align: center
   :alt: line_trajectory — real VMAS render, heuristic behaviour

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 1 agent
   * - Observation
     - ``[6]`` per agent at default
   * - Difficulty / use case
     - Debug — dynamics/controller testbed, not for benchmarking.
   * - Key kwargs (defaults)
     - `obs_noise=0`

.. code-block:: python

    env = vmas.make_env("line_trajectory", num_envs=32)

.. _pollock:

pollock
~~~~~~~

Many agents, lines and boxes; rendering/physics stress test. Reward is zero.

.. image:: https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/pollock.gif
   :width: 360px
   :align: center
   :alt: pollock — real VMAS render, heuristic behaviour

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 1+ agents (default 15)
   * - Observation
     - ``[1]`` per agent at default
   * - Difficulty / use case
     - Debug — dynamics/controller testbed, not for benchmarking.
   * - Key kwargs (defaults)
     - `n_agents=15`, `n_lines=15`, `n_boxes=15`, `lidar=False`

.. code-block:: python

    env = vmas.make_env("pollock", num_envs=32)

.. _vel_control:

vel_control
~~~~~~~~~~~

Example scenario where three agents have velocity controllers with different
acceleration constraints

.. image:: https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/vel_control.gif
   :width: 360px
   :align: center
   :alt: vel_control — real VMAS render, heuristic behaviour

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 3 agents
   * - Observation
     - ``[4]`` per agent at default
   * - Difficulty / use case
     - Debug — dynamics/controller testbed, not for benchmarking.
   * - Key kwargs (defaults)
     - `green_mass=1`

.. code-block:: python

    env = vmas.make_env("vel_control", num_envs=32)

.. _waterfall:

waterfall
~~~~~~~~~

``n_agents`` agents are spawned in the top of the environment. They are all
connected to each other through collidable linkages. The last agent is
connected to a box. Each agent is rewarded based on how close it is to the
center of the black line at the bottom. Agents have to reach the line and in
doing so they might collide with each other and with boxes in the environment.

.. image:: https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/waterfall.gif
   :width: 360px
   :align: center
   :alt: waterfall — real VMAS render, heuristic behaviour

.. list-table::
   :widths: 30 70

   * - Policy agents
     - 1+ agents (default 5)
   * - Observation
     - ``[28]`` per agent at default
   * - Difficulty / use case
     - Debug — dynamics/controller testbed, not for benchmarking.
   * - Key kwargs (defaults)
     - `n_agents=5`, `joints=True`

.. code-block:: python

    env = vmas.make_env("waterfall", num_envs=32)
