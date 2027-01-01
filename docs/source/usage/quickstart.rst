VMAS in 5 minutes
=================

Install
-------

.. code-block:: bash

    pip install vmas

Create an environment
---------------------

``make_env`` takes a scenario name, the number of vectorized environments
to simulate in parallel, and any keyword arguments the scenario accepts.
Everything runs on CPU by default; pass ``device="cuda"`` for GPU.

.. code-block:: python

    import vmas

    env = vmas.make_env("navigation", num_envs=4, seed=0, n_agents=2)
    print([agent.name for agent in env.agents])

Reset and step: everything is batched
-------------------------------------

``reset`` returns one observation tensor per agent, each of shape
``(num_envs, obs_size)``. ``step`` returns observations, rewards (one
scalar per env and agent), done flags (one per env) and per-agent info.

.. code-block:: python

    obs = env.reset()
    print([tuple(o.shape) for o in obs])

    for _ in range(20):
        obs, rews, dones, info = env.step(env.get_random_actions())
    print([tuple(r.shape) for r in rews], tuple(dones.shape))

Render
------

.. code-block:: python

    env.render()  # interactive viewer
    frame = env.render(mode="rgb_array")  # (height, width, 3) array

Seeding and reproducibility
---------------------------

Seeding an environment makes its rollouts reproducible: two environments
created with the same seed, fed the same actions, produce identical
observations and rewards. VMAS also isolates its random state from yours:
creating, resetting and stepping an environment does not disturb the
PyTorch, NumPy or Python random generators of your own code, on CPU or
GPU.

.. code-block:: python

    import torch

    torch.manual_seed(123)
    expected = torch.rand(3)

    torch.manual_seed(123)
    env = vmas.make_env("navigation", num_envs=4, seed=0, n_agents=2)
    env.reset()
    env.step(env.get_random_actions())
    assert torch.equal(torch.rand(3), expected)
