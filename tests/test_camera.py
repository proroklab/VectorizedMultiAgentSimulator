#  Copyright (c) ProrokLab.
#
#  This source code is licensed under the license found in the
#  LICENSE file in the root directory of this source tree.

import torch

from vmas.simulator.core import Agent, Box, Landmark, Sphere, World
from vmas.simulator.sensors import Camera1D
from vmas.simulator.utils import Color


def test_camera_1d(n_envs=12):
    torch.manual_seed(0)
    world = World(n_envs, "cpu")
    # Three rays at -30, 0 and 30 degrees from the agent heading
    camera = Camera1D(
        world,
        fov=torch.pi / 2,
        n_rays=3,
        max_range=1.0,
        background_color=Color.GRAY,
        return_distance=True,
    )
    agent = Agent("agent", rotatable=True, sensors=[camera])
    sphere = Landmark("sphere", shape=Sphere(radius=0.1), color=Color.RED)
    box = Landmark("box", shape=Box(length=0.1, width=0.1))
    world.add_landmark(sphere)
    world.add_landmark(box)
    world.add_agent(agent)
    world.reset(None)

    # A different box color in each environment
    box_colors = torch.rand(n_envs, 3)
    box.color = box_colors

    def direction(angle):
        return torch.cat([torch.cos(angle), torch.sin(angle)], dim=-1)

    # A different position and heading in each environment
    pos = torch.rand(n_envs, 2) * 2 - 1
    rot = torch.rand(n_envs, 1) * 2 * torch.pi
    agent.set_pos(pos, batch_index=None)
    agent.set_rot(rot, batch_index=None)
    # The sphere in front of the agent, the box on its left
    sphere.set_pos(pos + 0.5 * direction(rot), batch_index=None)
    box.set_pos(pos + 0.6 * direction(rot + torch.pi / 6), batch_index=None)
    # In the last environment, the sphere is in front of the agent but out of range
    sphere.set_pos(pos[-1] + 1.5 * direction(rot[-1]), batch_index=n_envs - 1)
    box.set_pos(pos[-1] - 2, batch_index=n_envs - 1)

    measurement = camera.measure()
    assert measurement.shape == (n_envs, 3, 4)
    colors, dists = measurement[..., :3], measurement[..., 3]
    red = torch.tensor(Color.RED.value)
    background = torch.tensor(Color.GRAY.value)

    # Right ray: nothing
    assert torch.allclose(colors[:, 0], background)
    assert torch.allclose(dists[:, 0], torch.tensor(1.0))
    # Middle ray: the sphere, 0.5 away minus its radius
    assert torch.allclose(colors[:-1, 1], red)
    assert torch.allclose(dists[:-1, 1], torch.tensor(0.4), atol=1e-4)
    # Left ray: the box, whose near face is at most its half diagonal closer than its center
    assert torch.allclose(colors[:-1, 2], box_colors[:-1])
    assert (dists[:-1, 2] < 0.6).all() and (dists[:-1, 2] > 0.6 - 0.05 * 2**0.5).all()
    # Last environment: only background
    assert torch.allclose(colors[-1], background.expand(3, 3))
    assert torch.allclose(dists[-1], torch.ones(3))

    # cast_rays gives the same distances with and without the entity index
    angles = torch.tensor([-torch.pi / 6, 0.0, torch.pi / 6]) + agent.state.rot
    dists_only = world.cast_rays(
        agent, angles, max_range=1.0, entity_filter=lambda _: True
    )
    dists_with_index, entity_index = world.cast_rays(
        agent,
        angles,
        max_range=1.0,
        entity_filter=lambda _: True,
        return_entity_index=True,
    )
    assert torch.allclose(dists_only, dists)
    assert torch.equal(dists_only, dists_with_index)
    expected_index = torch.tensor(
        [-1, world.entities.index(sphere), world.entities.index(box)]
    ).repeat(n_envs, 1)
    expected_index[-1] = -1
    assert torch.equal(entity_index, expected_index)

    # Without the distance, and with the sphere filtered out
    camera = Camera1D(
        world,
        fov=torch.pi / 2,
        n_rays=3,
        max_range=1.0,
        entity_filter=lambda e: e is not sphere,
    )
    camera.agent = agent
    colors = camera.measure()
    assert colors.shape == (n_envs, 3, 3)
    assert torch.allclose(colors[:, :2], torch.ones(n_envs, 2, 3))
    assert torch.allclose(colors[:-1, 2], box_colors[:-1])


def test_sensors_include_non_collidable():
    from vmas.simulator.sensors import Lidar

    world = World(2, "cpu")
    agent = Agent("agent", rotatable=True)
    goal = Landmark("goal", shape=Sphere(radius=0.1), color=Color.GREEN, collide=False)
    world.add_landmark(goal)
    world.add_agent(agent)
    world.reset(None)
    agent.set_pos(torch.zeros(2, 2), batch_index=None)
    goal.set_pos(torch.tensor([[0.5, 0.0], [0.5, 0.0]]), batch_index=None)

    for include, expected_color, expected_dist in [
        (False, Color.GRAY.value, 1.0),
        (True, Color.GREEN.value, 0.4),
    ]:
        camera = Camera1D(
            world,
            n_rays=1,
            background_color=Color.GRAY,
            include_non_collidable=include,
        )
        camera.agent = agent
        assert torch.allclose(camera.measure()[:, 0], torch.tensor(expected_color))
        lidar = Lidar(world, n_rays=1, include_non_collidable=include)
        lidar.agent = agent
        assert torch.allclose(
            lidar.measure()[:, 0], torch.tensor(expected_dist), atol=1e-4
        )
        assert torch.allclose(
            lidar.measure(vectorized=False)[:, 0],
            torch.tensor(expected_dist),
            atol=1e-4,
        )


def test_sensors_overlapping_entities():
    from vmas.simulator.sensors import Lidar

    # Agent inside a non-collidable goal: hit at distance 0 only with the flag
    for shape in [Sphere(radius=0.1), Box(length=0.2, width=0.2)]:
        for include, expected_color, expected_dist in [
            (False, Color.GRAY.value, 1.0),
            (True, Color.GREEN.value, 0.0),
        ]:
            world = World(1, "cpu")
            agent = Agent("agent", rotatable=True)
            goal = Landmark("goal", shape=shape, color=Color.GREEN, collide=False)
            world.add_landmark(goal)
            world.add_agent(agent)
            world.reset(None)
            agent.set_pos(torch.zeros(1, 2), batch_index=None)
            goal.set_pos(torch.zeros(1, 2), batch_index=None)
            camera = Camera1D(
                world,
                n_rays=1,
                background_color=Color.GRAY,
                include_non_collidable=include,
            )
            camera.agent = agent
            assert torch.allclose(camera.measure()[:, 0], torch.tensor(expected_color))
            lidar = Lidar(world, n_rays=1, include_non_collidable=include)
            lidar.agent = agent
            assert torch.allclose(lidar.measure()[:, 0], torch.tensor(expected_dist))
            assert torch.allclose(
                lidar.measure(vectorized=False)[:, 0], torch.tensor(expected_dist)
            )

    # Overlapping collidable and non-collidable: nearest hit wins, either order
    for goal_x, red_x, expected_color in [
        (0.45, 0.3, Color.RED.value),
        (0.3, 0.45, Color.GREEN.value),
    ]:
        world = World(1, "cpu")
        agent = Agent("agent", rotatable=True)
        goal = Landmark(
            "goal", shape=Sphere(radius=0.15), color=Color.GREEN, collide=False
        )
        red = Landmark("red", shape=Sphere(radius=0.15), color=Color.RED)
        world.add_landmark(goal)
        world.add_landmark(red)
        world.add_agent(agent)
        world.reset(None)
        agent.set_pos(torch.zeros(1, 2), batch_index=None)
        goal.set_pos(torch.tensor([[goal_x, 0.0]]), batch_index=None)
        red.set_pos(torch.tensor([[red_x, 0.0]]), batch_index=None)
        camera = Camera1D(
            world,
            n_rays=1,
            background_color=Color.GRAY,
            include_non_collidable=True,
            return_distance=True,
        )
        camera.agent = agent
        measurement = camera.measure()[:, 0]
        assert torch.allclose(measurement[:, :3], torch.tensor(expected_color))
        assert torch.allclose(measurement[:, 3], torch.tensor(0.15), atol=1e-4)
