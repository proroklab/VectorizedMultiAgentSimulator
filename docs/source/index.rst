
VMAS
====

.. discord_button::
   https://discord.gg/dg8txxDW5t

.. figure:: https://raw.githubusercontent.com/matteobettini/vmas-media/main/media/scenarios/navigation.gif
   :align: center
   :width: 420px
   :alt: VMAS navigation scenario, real render


:github:`null` `GitHub <https://github.com/proroklab/VectorizedMultiAgentSimulator>`__

VMAS is a vectorized multi-agent simulator for collective robot
learning. It simulates thousands of copies of a 2D physics scenario in
parallel as batched PyTorch tensors, on CPU or GPU, so MARL training
loops are not bottlenecked by environment stepping.

.. code-block:: bash

    pip install vmas

Browse the scenarios in the navigation to see every scenario shipped
with VMAS, grouped by category.

.. toctree::
   :maxdepth: 1
   :caption: Using

   usage/notebooks
   usage/installation
   usage/running
   usage/citing

.. toctree::
   :maxdepth: 2
   :caption: Scenarios

   scenarios/navigation
   scenarios/coverage
   scenarios/transport
   scenarios/passages
   scenarios/flocking
   scenarios/heterogeneity
   scenarios/football
   scenarios/driving
   scenarios/mpe
   scenarios/debug

.. toctree::
   :maxdepth: 1
   :caption: Concepts


.. toctree::
   :maxdepth: 1
   :caption: Package Reference

   modules/root
   modules/simulator
