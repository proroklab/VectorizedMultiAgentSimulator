Level 3 — Inside the simulator
==============================

You work below the scenario: world entities, dynamics, sensors, joints, gravity. Prerequisite: Level 2 (you are building or debugging a scenario and need its moving parts).

.. list-table:: The three tutorial levels
   :header-rows: 1
   :widths: 25 45 30

   * - Level
     - You are...
     - Start here if...
   * - 1 — Using the environment
     - treating VMAS as a black box (env API)
     - you want to run/train on scenarios
   * - 2 — Writing scenarios
     - defining the task (agents, rewards)
     - you want a new task
   * - 3 — Inside the simulator
     - composing physics (dynamics, sensors)
     - your scenario needs custom mechanics

The physics building blocks you compose inside a scenario:

- **Dynamics models** — how actions move an agent (holonomic, unicycle,
  bicycle, drone, ...).
- **Velocity controllers** — PID control so actions are desired
  velocities instead of forces.
- **Sensors** — lidar range measurements and how to add them.
- **1D camera** — RGB colour of the first entity each ray hits.
- **Joints** — rigidly connecting entities with rods.
- **Gravity** — side-view scenarios where things fall.
