VMAS in 5 minutes
=================

Install
-------

.. code-block:: bash

    pip install vmas

Create an environment
---------------------

We will create *navigation*: agents drive to their individual goals,
avoiding each other. ``num_envs=4`` runs four independent copies of
the scenario at once, as batched tensors — that batching is the point
of VMAS. ``make_env`` also accepts any keyword arguments the scenario
defines (here ``n_agents``). Everything runs on CPU by default; pass
``device="cuda"`` for GPU.

.. code-block:: python

    import vmas

    env = vmas.make_env("navigation", num_envs=4, seed=0, n_agents=2)
    print([agent.name for agent in env.agents])
    # ['agent_0', 'agent_1']

Reset and step: everything is batched
-------------------------------------

``reset`` returns one observation tensor per agent, each of shape
``(num_envs, obs_size)``. ``step`` returns observations, rewards (one
scalar per env and agent), done flags (one per env) and per-agent info.
``get_random_actions()`` samples a random action for every agent —
useful for smoke tests before you have a policy.

.. code-block:: python

    obs = env.reset()
    print([tuple(o.shape) for o in obs])
    # [(4, 18), (4, 18)]

    for _ in range(20):
        obs, rews, dones, info = env.step(env.get_random_actions())
    print([tuple(r.shape) for r in rews], tuple(dones.shape))
    # [(4,), (4,)] (4,)

Render
------

``env.render()`` opens an interactive viewer (it blocks until you
close it). ``mode="rgb_array"`` instead returns one frame as a
``(height, width, 3)`` NumPy array, for logging videos during
training.

.. code-block:: python

    env.render()  # interactive viewer
    frame = env.render(mode="rgb_array")  # (height, width, 3) array

Seeding and reproducibility
---------------------------

Seeding an environment makes its rollouts reproducible: two
environments created with the same seed, fed the same actions, produce
identical observations and rewards. VMAS also isolates its random
state from yours: creating, resetting and stepping an environment does
not disturb the PyTorch, NumPy or Python random generators of your own
code, on CPU or GPU.

.. code-block:: python

    import torch

    torch.manual_seed(123)
    expected = torch.rand(3)

    torch.manual_seed(123)
    env = vmas.make_env("navigation", num_envs=4, seed=0, n_agents=2)
    env.reset()
    env.step(env.get_random_actions())
    assert torch.equal(torch.rand(3), expected)

Where next
----------

- Browse every scenario in the scenario gallery.
- Train agents with `BenchMARL <https://github.com/facebookresearch/BenchMARL>`_
  or `TorchRL <https://github.com/pytorch/rl>`_.
- Implement your own scenario (see the custom scenario walkthrough).
