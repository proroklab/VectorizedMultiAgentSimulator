Level 3 — Inside the simulator
==============================

You work below the scenario: world entities, dynamics, sensors, joints, gravity. Prerequisite: Level 2 (you are building or debugging a scenario and need its moving parts).


The physics building blocks you compose inside a scenario, in order
(controllers builds on dynamics; the camera builds on sensors):

- **Dynamics models** — choose how actions move an agent.
- **Velocity controllers** — command desired velocities instead of forces.
- **Sensors** — measure distances with a lidar.
- **1D camera** — see the colour of the first entity each ray hits.
- **Joints** — connect entities with rods, pins and welds.
- **Gravity** — make things fall in side-view scenarios.
