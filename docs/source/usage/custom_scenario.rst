Implementing a custom scenario
==============================

A scenario is a subclass of ``BaseScenario``. Four methods are
required; ``done`` and ``info`` are optional and have defaults
(never done, empty info).

.. list-table::
   :header-rows: 1

   * - Method
     - Called
     - Must return
   * - ``make_world(batch_dim, device, **kwargs)``
     - Once, at ``make_env``
     - The ``World`` with agents and landmarks added
   * - ``reset_world_at(env_index=None)``
     - On reset; ``None`` = all envs, an int = only that env
     - Nothing; sets entity positions (batched)
   * - ``observation(agent)``
     - Every step, per agent
     - ``(num_envs, obs_size)`` tensor
   * - ``reward(agent)``
     - Every step, per agent
     - ``(num_envs,)`` tensor
   * - ``done()`` (optional)
     - Every step
     - ``(num_envs,)`` bool tensor
   * - ``info(agent)`` (optional)
     - Every step, per agent
     - Dict of per-agent info

Everything is vectorized: tensors always carry the batch dimension of
parallel envs. The complete runnable example is the
``implementing_a_scenario`` tutorial; its scenario class is:

.. literalinclude:: ../../../tutorials/scenario/implementing_a_scenario.py
   :language: python
   :lines: 35-95

Patterns to steal from the built-in scenarios: scripted agents for
targets and opponents (``flocking``, ``football``), lidar sensors
(``navigation``, ``discovery``), joints (``joint_passage``), gravity
(``balance``, ``wheel``) and communication actions (MPE
``simple_speaker_listener``). Each is showcased in the tutorials.
