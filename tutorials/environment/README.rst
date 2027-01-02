Level 1 — Using the environment
===============================

You treat VMAS as a black box: create an env, read observations, send actions. Start here; prerequisite is only the 5-minute quickstart.


How you interact with a VMAS environment from the outside:

In order:

- **Vectorization and partial resets** — many parallel worlds in one
  batched tensor, and resetting a single env.
- **Observation and action spaces** — continuous vs discrete vs
  multi-discrete actions, dict spaces, and what your policy must output.
- **Seeding and reproducibility** — VMAS's own random stream, separate
  from the global torch RNG, and how to pin a reset.
- **Communication actions** (advanced) — agents exchanging learned messages.
- **Differentiability** (advanced) — backpropagating through the simulator.

Rendering (``env.render``) and GPU placement (``device="cuda"`` in
``make_env``) are covered in the quickstart and GPU guide.
