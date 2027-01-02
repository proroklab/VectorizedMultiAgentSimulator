Level 2 — Writing scenarios
===========================

You define the task itself: agents, goals, observations, rewards. Prerequisite: Level 1 (you know the env API your scenario will be wrapped in).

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

- **Implementing a scenario** — a complete custom scenario, end to end.
- **Scripted agents and heuristic policies** — non-learning actors
  driven by an action script, and hand-written baselines.
