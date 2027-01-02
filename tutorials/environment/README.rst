Level 1 — Using the environment
===============================

You treat VMAS as a black box: create an env, read observations, send actions. Start here; prerequisite is only the 5-minute quickstart.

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

How you interact with a VMAS environment from the outside:

- **Vectorization and partial resets** — many parallel worlds in one
  batched tensor, and resetting a single env.
- **Seeding and reproducibility** — VMAS's own random stream, separate
  from the global torch RNG, and how to pin a reset.
- **Observation and action spaces** — continuous vs discrete vs
  multi-discrete actions, and what your policy must output.
- **Communication actions** — agents exchanging learned messages.
- **Differentiability** — backpropagating through the simulator.
