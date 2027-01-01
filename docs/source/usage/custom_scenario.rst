Implementing a custom scenario
==============================

A scenario is a subclass of ``BaseScenario`` implementing five methods:
``make_world`` (build agents, landmarks and the world),
``reset_world_at`` (place entities for one env, or all when
``env_index is None``), ``observation``, ``reward`` and ``done``
(plus optional ``info``). The complete, runnable example below trains
nothing: a proportional controller drives two agents to their goals,
which is the fastest way to sanity-check a new scenario before
plugging in a learning algorithm.

.. literalinclude:: ../../../tutorials/scenario/implementing_a_scenario.py
   :language: python

Patterns to steal from the built-in scenarios: scripted agents for
targets and opponents (``flocking``, ``football``), lidar sensors
(``navigation``, ``discovery``), joints (``joint_passage``), gravity
(``balance``, ``wheel``) and communication actions (MPE
``simple_speaker_listener``). Each is showcased in the tutorials.
