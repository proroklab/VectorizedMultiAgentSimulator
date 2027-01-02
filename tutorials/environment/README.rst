Level 1 — Using the environment
===============================

You treat VMAS as a black box: create an env, read observations, send actions. Start here; prerequisite is only the 5-minute quickstart.

How you interact with a VMAS environment from the outside:

- **Vectorization and partial resets** — many parallel worlds in one
  batched tensor, and resetting a single env.
- **Observation and action spaces** — continuous vs discrete vs
  multi-discrete actions, and what your policy must output.
- **Communication actions** — agents exchanging learned messages.
- **Differentiability** — backpropagating through the simulator.
