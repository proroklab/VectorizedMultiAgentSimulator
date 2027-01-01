GPU and vectorization
=====================

One environment, one device, many parallel worlds
-------------------------------------------------

A VMAS environment simulates ``num_envs`` copies of the same scenario in
parallel, all on a single device. There is no distributed mode: to use
several GPUs, run one environment per process (for example one per
process under PyTorch DDP, distributed data parallel), each on its
own GPU.

.. code-block:: python

    import vmas

    env = vmas.make_env("navigation", num_envs=1024, device="cuda", seed=0)
    obs = env.reset()  # list of (1024, obs_size) CUDA tensors

All tensors returned by ``reset`` and ``step`` live on the environment's
device, and actions must be passed on the same device — actions on
the wrong device raise a device-mismatch error. ``env.to(device)``
moves an existing environment.

What runs on GPU
----------------

Physics, scenario logic (observations, rewards, dones), sensors, joints
and scripted agents all run as batched tensor operations on the chosen
device, including the flocking heuristic and the ``diff_drive`` /
``kinematic_bicycle`` dynamics. Rendering is the exception: it draws one
environment on screen and is meant for inspection, not training.

Partial resets
--------------

``reset_at(index)`` resets a single vectorized environment without
touching the others, which is what you want when one env in the batch
terminates:

.. code-block:: python

    env = vmas.make_env("navigation", num_envs=8, seed=0)
    env.reset()
    obs = env.reset_at(3)  # only env 3 respawns; returns full-batch obs

Performance expectations
------------------------

Step cost is dominated by batched tensor ops, so throughput scales with
``num_envs`` until the device saturates: small batches are latency-bound
(especially on GPU, where kernel-launch overhead dominates), large
batches are compute-bound. As a rule of thumb, use ``num_envs`` in the
hundreds to thousands on GPU and tens to hundreds on CPU, and measure
with your scenario: sensors (lidar), joints and many agents all add
per-step work. Seeding/RNG isolation adds a fixed, tiny overhead per
call (only the environment's own GPU state is swapped), independent of
``num_envs``.

Measured on CPU (``navigation``, default agents, 4-vCPU VM; your
hardware and scenario will differ — measure, don't extrapolate):

.. list-table::
   :header-rows: 1

   * - ``num_envs``
     - Env-steps / second
   * - 1
     - 77
   * - 32
     - 1,287
   * - 256
     - 5,959
   * - 1,024
     - 13,601
