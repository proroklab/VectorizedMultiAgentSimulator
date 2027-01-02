#  Copyright (c) ProrokLab.
#  All rights reserved.
"""Generate the animated GIFs used by the VMAS tutorials.

Every frame is a real VMAS render (``env.render(mode="rgb_array")``);
PIL is only used to compose small-multiple panels, add the panel
labels (which quote the exact constructor kwargs that differ between
panels), and draw synced read-outs (lidar bars, camera strip, velocity
chart) from the actual sensor/state values of that step.  Scenes are
deterministic: fixed seeds, staged initial positions, and scripted
actions -- no random rollouts.  Within each small-multiple figure the
initial state and the actions are identical across panels; only the
labelled flag/kwarg varies.

Usage (headless rendering needs a virtual display and Mesa libGL)::

    cd <repo root>
    LD_LIBRARY_PATH=$HOME/workspace/tools/blender/blender-4.2.0-linux-x64/lib/mesa \\
    PYTHONPATH=$PWD xvfb-run -a python tutorials/generate_tutorial_gifs.py [NAME ...]

With no arguments all twelve GIFs are regenerated in place under
``tutorials/<level>/``.  Pass names (see ``--list``) to regenerate a
subset, e.g. ``... generate_tutorial_gifs.py joints camera``.
"""

import argparse
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import torch
from PIL import Image, ImageDraw, ImageFont

import vmas
from vmas.scenarios.flocking import HeuristicPolicy
from vmas.simulator.controllers.velocity_controller import VelocityController
from vmas.simulator.core import Agent, Box, Landmark, Sphere, World
from vmas.simulator.dynamics.diff_drive import DiffDrive
from vmas.simulator.dynamics.holonomic import Holonomic
from vmas.simulator.joints import Joint
from vmas.simulator.scenario import BaseScenario
from vmas.simulator.sensors import Camera1D, Lidar
from vmas.simulator.utils import Color

TUTORIALS_DIR = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Compositing helpers (labels / read-outs only; scene pixels are VMAS renders)
# ---------------------------------------------------------------------------

INK = (30, 30, 30)
MUTED = (95, 95, 95)
BORDER = (170, 170, 170)
ACCENT = (200, 40, 40)
BACKGROUND = (255, 255, 255)

_FONT_DIRS = ["/usr/share/fonts/truetype/dejavu", "/usr/share/fonts"]


def _font(name: str, size: int) -> ImageFont.FreeTypeFont:
    for directory in _FONT_DIRS:
        path = os.path.join(directory, name)
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


TITLE_FONT = _font("DejaVuSans-Bold.ttf", 17)
HEADER_FONT = _font("DejaVuSans.ttf", 13)
LABEL_FONT = _font("DejaVuSans-Bold.ttf", 13)
KWARG_FONT = _font("DejaVuSansMono.ttf", 11)
FOOTER_FONT = _font("DejaVuSans.ttf", 12)
SMALL_FONT = _font("DejaVuSans.ttf", 11)


@dataclass
class Panel:
    image: Image.Image
    label: Tuple[str, ...] = ()
    border: Tuple[int, int, int] = BORDER
    border_width: int = 1
    below: Optional[Image.Image] = None  # synced read-out under the render


def compose(
    title: str,
    header_right: str,
    panels: Sequence[Panel],
    cols: int,
    footer: Optional[str] = None,
    header_color: Tuple[int, int, int] = MUTED,
) -> Image.Image:
    """Lay panels out in a grid under a title bar, labels above each panel."""
    margin, gap = 10, 8
    title_h = 30
    label_lines = max((len(p.label) for p in panels), default=0)
    label_h = 4 + label_lines * 16 if label_lines else 0
    footer_h = 24 if footer else 0
    rows = math.ceil(len(panels) / cols)
    col_w = [0] * cols
    row_h = [0] * rows
    for i, panel in enumerate(panels):
        col_w[i % cols] = max(col_w[i % cols], panel.image.width)
        below_h = panel.below.height + 4 if panel.below is not None else 0
        row_h[i // cols] = max(row_h[i // cols], panel.image.height + below_h)
    width = margin * 2 + sum(col_w) + gap * (cols - 1)
    height = (
        margin
        + title_h
        + rows * label_h
        + sum(row_h)
        + gap * (rows - 1)
        + footer_h
        + margin
    )
    canvas = Image.new("RGB", (width, height), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    assert (
        draw.textlength(title, font=TITLE_FONT)
        + 12
        + draw.textlength(header_right, font=HEADER_FONT)
        <= width - 2 * margin
    ), (title, header_right)
    assert (
        footer is None
        or draw.textlength(footer, font=FOOTER_FONT) <= width - 2 * margin
    ), footer
    draw.text((margin, margin), title, font=TITLE_FONT, fill=INK)
    if header_right:
        text_w = draw.textlength(header_right, font=HEADER_FONT)
        draw.text(
            (width - margin - text_w, margin + 3),
            header_right,
            font=HEADER_FONT,
            fill=header_color,
        )
    y = margin + title_h
    for row in range(rows):
        x = margin
        for col in range(cols):
            i = row * cols + col
            if i >= len(panels):
                break
            panel = panels[i]
            for j, line in enumerate(panel.label):
                font = LABEL_FONT if j == 0 else KWARG_FONT
                fill = INK if j == 0 else MUTED
                draw.text((x + 2, y + 2 + j * 16), line, font=font, fill=fill)
            img_y = y + label_h
            canvas.paste(panel.image, (x, img_y))
            draw.rectangle(
                [x, img_y, x + panel.image.width - 1, img_y + panel.image.height - 1],
                outline=panel.border,
                width=panel.border_width,
            )
            if panel.below is not None:
                canvas.paste(panel.below, (x, img_y + panel.image.height + 4))
            x += col_w[col] + gap
        y += label_h + row_h[row] + gap
    if footer:
        draw.text((margin, height - margin - 16), footer, font=FOOTER_FONT, fill=MUTED)
    return canvas


def save_gif(frames: List[Image.Image], path: Path, duration_ms: int) -> int:
    """Save as a looping GIF, quantized to keep tutorial pages light."""
    quantized = [
        frame.quantize(colors=128, method=Image.MEDIANCUT, dither=Image.NONE)
        for frame in frames
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    quantized[0].save(
        path,
        save_all=True,
        append_images=quantized[1:],
        loop=0,
        duration=duration_ms,
        optimize=True,
    )
    return path.stat().st_size


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------

_warmed_up = set()


def configure(env, size: Tuple[int, int], half_height: float):
    """Fix the viewer size/framing before the first render of an env.

    ``half_height`` is the desired half-height of the view in world
    units.  Environment.render scales its camera range by
    ``max(fit / range, viewer_zoom)``, so the effective half-height is
    at least ``viewer_zoom**2`` (times the aspect correction for
    portrait viewers); setting ``viewer_zoom`` to the square root
    below makes the effective half-height exactly ``half_height`` as
    long as every agent stays inside it -- which the staged scenes
    guarantee, keeping framing identical across panels and frames.
    """
    env.scenario.viewer_size = size
    aspect = size[0] / size[1]
    env.scenario.viewer_zoom = math.sqrt(half_height * min(1.0, aspect))
    return env


def render(env, env_index: int = 0) -> Image.Image:
    """One real ``rgb_array`` render; the first per env is blank, discard it."""
    if id(env) not in _warmed_up:
        env.render(mode="rgb_array", env_index=env_index)
        _warmed_up.add(id(env))
    frame = env.render(mode="rgb_array", env_index=env_index)
    image = Image.fromarray(frame)
    assert len(image.getcolors(maxcolors=1 << 20) or []) > 5, "blank render"
    return image


def cam_range(size: Tuple[int, int], half_height: float) -> Tuple[float, float]:
    """World half-extents (x, y) of a view with the given half-height."""
    return half_height * size[0] / size[1], half_height


def world_to_pixel(x, y, size, zoom) -> Tuple[float, float]:
    cam_x, cam_y = cam_range(size, zoom)
    return (x / cam_x + 1) / 2 * size[0], (1 - y / cam_y) / 2 * size[1]


def draw_trail(image, points, size, zoom, color=(150, 150, 150)):
    draw = ImageDraw.Draw(image)
    for x, y in points[::2]:
        px, py = world_to_pixel(x, y, size, zoom)
        draw.ellipse([px - 2, py - 2, px + 2, py + 2], fill=color)


def draw_heading_tick(image, pos, rot, size, zoom, length=0.17):
    draw = ImageDraw.Draw(image)
    x0, y0 = world_to_pixel(pos[0], pos[1], size, zoom)
    x1, y1 = world_to_pixel(
        pos[0] + length * math.cos(rot), pos[1] + length * math.sin(rot), size, zoom
    )
    draw.line([x0, y0, x1, y1], fill=(20, 20, 20), width=3)


def draw_chip(image, xy, text, anchor="la"):
    draw = ImageDraw.Draw(image)
    bbox = draw.textbbox((0, 0), text, font=SMALL_FONT)
    w, h = bbox[2] - bbox[0] + 8, bbox[3] - bbox[1] + 6
    x, y = xy
    if anchor == "ma":
        x -= w / 2
    draw.rounded_rectangle(
        [x, y, x + w, y + h], radius=4, fill=(255, 255, 255), outline=BORDER
    )
    draw.text((x + 4, y + 3), text, font=SMALL_FONT, fill=INK)


def pos_of(entity, env_index=0) -> Tuple[float, float]:
    pos = entity.state.pos[env_index]
    return pos[0].item(), pos[1].item()


def set_pos(entity, x, y):
    entity.set_pos(torch.tensor([[x, y]], dtype=torch.float32), batch_index=None)


def zero_vel(entity):
    entity.set_vel(torch.zeros(1, 2), batch_index=None)


def declutter(env):
    """Turn off grid/lidar/action-line rendering (not the physics/sensors).

    Navigation and flocking render 12 lidar rays and a force line per
    agent, which hides the agents themselves at tutorial-GIF scale.
    """
    env.scenario.plot_grid = False
    for agent in env.world.agents:
        agent._render_action = False
        for sensor in agent.sensors:
            sensor.set_render(False)


# ---------------------------------------------------------------------------
# Minimal scenarios (one per simulator concept; kwargs are the panel labels)
# ---------------------------------------------------------------------------


class JointScenario(BaseScenario):
    """Box agents joined by Joint(s); a grey ball is dropped on the rod.

    Boxes are collidable (the default): the ball bounces off boxes in
    every panel and only the rod collision differs.  The collidable
    rod keeps a slim ``width=0.02``; ``substeps=20`` and a gentle ball
    velocity keep the collision from tunnelling through it.
    """

    def __init__(self, kind: str):
        super().__init__()
        self.kind = kind

    def make_world(self, batch_dim, device, **kwargs):
        world = World(batch_dim, device, substeps=20)
        n_boxes = 4 if self.kind == "chain" else 2
        colors = [Color.BLUE, Color.ORANGE, Color.GREEN, Color.RED]
        for i in range(n_boxes):
            world.add_agent(
                Agent(
                    name=f"box_{i}",
                    shape=Box(length=0.22, width=0.12),
                    color=colors[i],
                    alpha=1.0,
                )
            )
        self.ball = Landmark(
            name="ball",
            movable=True,
            shape=Sphere(radius=0.045),
            color=Color.GRAY,
            drag=0.0,
        )
        world.add_landmark(self.ball)
        a, b = world.agents[0], world.agents[1]
        if self.kind == "hinge":
            joint = Joint(a, b, dist=0.5, rotate_a=True, rotate_b=True)
            world.add_joint(joint)
        elif self.kind == "weld":
            joint = Joint(
                a,
                b,
                dist=0.5,
                rotate_a=False,
                rotate_b=False,
                fixed_rotation_a=0.0,
                fixed_rotation_b=0.0,
            )
            world.add_joint(joint)
        elif self.kind == "pin":
            joint = Joint(
                a,
                b,
                anchor_a=(1, 0),
                anchor_b=(-1, 0),
                dist=0.0,
                rotate_a=True,
                rotate_b=True,
            )
            world.add_joint(joint)
        elif self.kind == "collidable":
            joint = Joint(
                a,
                b,
                dist=0.5,
                rotate_a=True,
                rotate_b=True,
                collidable=True,
                width=0.02,
            )
            world.add_joint(joint)
        elif self.kind == "chain":
            # waterfall-style: consecutive boxes linked edge to edge
            for i in range(n_boxes - 1):
                world.add_joint(
                    Joint(
                        world.agents[i],
                        world.agents[i + 1],
                        anchor_a=(1, 0),
                        anchor_b=(-1, 0),
                        dist=0.12,
                        rotate_a=True,
                        rotate_b=True,
                        collidable=True,
                        width=0.0,
                    )
                )
        elif self.kind == "mass":
            joint = Joint(a, b, dist=0.5, rotate_a=True, rotate_b=True)
            world.add_joint(joint)
            mass = Landmark(
                name="mass",
                movable=True,
                shape=Sphere(radius=0.07),
                color=Color.BLACK,
                mass=3.0,
            )
            world.add_landmark(mass)
            # attach the mass to the rod landmark, off-centre
            world.add_joint(
                Joint(
                    mass,
                    joint.landmark,
                    anchor_a=(0, 0),
                    anchor_b=(0, 0),
                    dist=0.0,
                    rotate_a=True,
                    rotate_b=True,
                )
            )
        else:
            raise ValueError(self.kind)
        return world

    def reset_world_at(self, env_index=None):
        rows = self.world.batch_dim if env_index is None else 1
        if self.kind == "chain":
            xs = (-0.51, -0.17, 0.17, 0.51)
        elif self.kind == "pin":
            xs = (-0.11, 0.11)  # edge anchors coincide
        else:
            xs = (-0.25, 0.25)  # centres exactly `dist` apart
        for agent, x in zip(self.world.agents, xs):
            agent.set_pos(
                torch.tensor([[x, 0.0]]).expand(rows, 2), batch_index=env_index
            )
            agent.set_rot(torch.zeros(rows, 1), batch_index=env_index)
            agent.set_vel(torch.zeros(rows, 2), batch_index=env_index)
        for landmark in self.world.landmarks:
            if landmark.name == "mass":
                landmark.set_pos(
                    torch.tensor([[0.0, 0.0]]).expand(rows, 2),
                    batch_index=env_index,
                )
                landmark.set_vel(torch.zeros(rows, 2), batch_index=env_index)
        self.ball.set_pos(
            torch.tensor([[0.0, 0.42]]).expand(rows, 2), batch_index=env_index
        )
        self.ball.set_vel(
            torch.tensor([[0.0, -0.32]]).expand(rows, 2), batch_index=env_index
        )

    def observation(self, agent):
        return agent.state.pos

    def reward(self, agent):
        return torch.zeros(self.world.batch_dim)


class DynamicsScenario(BaseScenario):
    """One box agent; only its dynamics model differs between panels."""

    def __init__(self, kind: str):
        super().__init__()
        self.kind = kind

    def make_world(self, batch_dim, device, **kwargs):
        world = World(batch_dim, device, substeps=10)
        dynamics = (
            Holonomic()
            if self.kind == "holonomic"
            else DiffDrive(world, integration="rk4")
        )
        world.add_agent(
            Agent(
                name="agent",
                shape=Box(length=0.2, width=0.11),
                color=Color.BLUE,
                alpha=1.0,
                dynamics=dynamics,
            )
        )
        return world

    def reset_world_at(self, env_index=None):
        rows = self.world.batch_dim if env_index is None else 1
        agent = self.world.agents[0]
        agent.set_pos(
            torch.tensor([[-0.55, -0.6]]).expand(rows, 2), batch_index=env_index
        )
        agent.set_rot(torch.zeros(rows, 1), batch_index=env_index)
        agent.set_vel(torch.zeros(rows, 2), batch_index=env_index)

    def observation(self, agent):
        return agent.state.pos

    def reward(self, agent):
        return torch.zeros(self.world.batch_dim)


class GravityScenario(BaseScenario):
    """Red/blue box agents above a floor; gravity comes from World or entity."""

    def __init__(self, mode: str):
        super().__init__()
        self.mode = mode  # "none" | "world" | "entity"

    def make_world(self, batch_dim, device, **kwargs):
        world_gravity = (0.0, -0.5) if self.mode == "world" else (0.0, 0.0)
        world = World(batch_dim, device, gravity=world_gravity, substeps=5)
        world.add_agent(
            Agent(
                name="red",
                shape=Box(length=0.17, width=0.11),
                color=Color.RED,
                alpha=1.0,
                gravity=(0.0, -0.5) if self.mode == "entity" else None,
            )
        )
        world.add_agent(
            Agent(
                name="blue",
                shape=Box(length=0.17, width=0.11),
                color=Color.BLUE,
                alpha=1.0,
            )
        )
        self.floor = Landmark(
            name="floor",
            movable=False,
            shape=Box(length=1.7, width=0.07),
            color=Color.BLACK,
        )
        world.add_landmark(self.floor)
        return world

    def reset_world_at(self, env_index=None):
        rows = self.world.batch_dim if env_index is None else 1
        for agent, x in zip(self.world.agents, (-0.32, 0.32)):
            agent.set_pos(
                torch.tensor([[x, 0.58]]).expand(rows, 2), batch_index=env_index
            )
            agent.set_vel(torch.zeros(rows, 2), batch_index=env_index)
            agent.set_rot(torch.zeros(rows, 1), batch_index=env_index)
        self.floor.set_pos(
            torch.tensor([[0.0, -0.68]]).expand(rows, 2), batch_index=env_index
        )

    def observation(self, agent):
        return agent.state.pos

    def reward(self, agent):
        return torch.zeros(self.world.batch_dim)


class SensorScenario(BaseScenario):
    """Stationary box agent with a lidar; a red obstacle orbits it."""

    def __init__(self, n_rays: int):
        super().__init__()
        self.n_rays = n_rays

    def make_world(self, batch_dim, device, **kwargs):
        world = World(batch_dim, device, substeps=5)
        world.add_agent(
            Agent(
                name="agent",
                shape=Box(length=0.2, width=0.12),
                color=Color.BLUE,
                alpha=1.0,
                sensors=[Lidar(world, n_rays=self.n_rays, max_range=0.65)],
            )
        )
        self.obstacle = Landmark(
            name="obstacle", movable=True, shape=Sphere(radius=0.09), color=Color.RED
        )
        world.add_landmark(self.obstacle)
        return world

    def reset_world_at(self, env_index=None):
        rows = self.world.batch_dim if env_index is None else 1
        agent = self.world.agents[0]
        agent.set_pos(torch.zeros(rows, 2), batch_index=env_index)
        agent.set_rot(torch.zeros(rows, 1), batch_index=env_index)
        agent.set_vel(torch.zeros(rows, 2), batch_index=env_index)
        self.obstacle.set_pos(
            torch.tensor([[0.45, 0.0]]).expand(rows, 2), batch_index=env_index
        )
        self.obstacle.set_vel(torch.zeros(rows, 2), batch_index=env_index)

    def observation(self, agent):
        return agent.sensors[0].measure()

    def reward(self, agent):
        return torch.zeros(self.world.batch_dim)


class CameraScenario(BaseScenario):
    """Box agent with a Camera1D, ringed by staged coloured landmarks."""

    TARGET_COLORS = [
        Color.RED,
        Color.ORANGE,
        Color.YELLOW,
        Color.GREEN,
        (0.2, 0.8, 0.8),
        Color.PURPLE,
        Color.PINK,
        (0.5, 0.3, 0.1),
    ]

    def make_world(self, batch_dim, device, **kwargs):
        world = World(batch_dim, device)
        self.agent = Agent(
            name="agent", shape=Box(length=0.2, width=0.12), color=Color.BLUE, alpha=1.0
        )
        world.add_agent(self.agent)
        self.camera = Camera1D(
            world,
            fov=2 * math.pi / 3,
            n_rays=31,
            max_range=1.0,
            entity_filter=lambda e: e.collides(self.agent),
            background_color=(0.85, 0.85, 0.85),
            alpha=0.55,
        )
        self.agent.add_sensor(self.camera)
        self.targets = []
        for i, color in enumerate(self.TARGET_COLORS):
            target = Landmark(
                name=f"target_{i}",
                movable=False,
                shape=Sphere(radius=0.09),
                color=color,
            )
            world.add_landmark(target)
            self.targets.append(target)
        return world

    def reset_world_at(self, env_index=None):
        rows = self.world.batch_dim if env_index is None else 1
        self.agent.set_pos(torch.zeros(rows, 2), batch_index=env_index)
        self.agent.set_vel(torch.zeros(rows, 2), batch_index=env_index)
        self.agent.set_rot(torch.zeros(rows, 1), batch_index=env_index)
        for i, target in enumerate(self.targets):
            angle = i * math.pi / 4  # one target every 45 degrees
            target.set_pos(
                torch.tensor([[0.62 * math.cos(angle), 0.62 * math.sin(angle)]]).expand(
                    rows, 2
                ),
                batch_index=env_index,
            )

    def observation(self, agent):
        return agent.state.pos

    def reward(self, agent):
        return torch.zeros(self.world.batch_dim)


class ControllerScenario(BaseScenario):
    """One box agent, wired like give_way: optional VelocityController.

    World/controller parameters mirror ``give_way`` (drag=0, dt=0.05,
    linear_friction=0.1, controller_params=[2, 6, 0.002], v_range=0.5,
    f_range=1.1) so the braking-vs-coasting contrast matches the tutorial.
    """

    def __init__(self, use_velocity_controller: bool):
        super().__init__()
        self.use_velocity_controller = use_velocity_controller

    def make_world(self, batch_dim, device, **kwargs):
        world = World(
            batch_dim, device, drag=0, dt=0.05, linear_friction=0.1, substeps=5
        )
        agent = Agent(
            name="agent",
            shape=Box(length=0.24, width=0.15),
            color=Color.BLUE,
            alpha=1.0,
            rotatable=False,
            linear_friction=0.1,
            u_range=0.5 if self.use_velocity_controller else 1.1,
            f_range=1.1,
            v_range=0.5,
        )
        if self.use_velocity_controller:
            agent.controller = VelocityController(
                agent, world, [2, 6, 0.002], "standard"
            )
        world.add_agent(agent)
        return world

    def reset_world_at(self, env_index=None):
        rows = self.world.batch_dim if env_index is None else 1
        agent = self.world.agents[0]
        agent.set_pos(
            torch.tensor([[-0.8, 0.0]]).expand(rows, 2), batch_index=env_index
        )
        agent.set_vel(torch.zeros(rows, 2), batch_index=env_index)
        agent.set_rot(torch.zeros(rows, 1), batch_index=env_index)
        if self.use_velocity_controller:
            agent.controller.reset(env_index)

    def observation(self, agent):
        return agent.state.pos

    def reward(self, agent):
        return torch.zeros(self.world.batch_dim)

    def process_action(self, agent):
        if self.use_velocity_controller:
            agent.controller.process_force()


# ---------------------------------------------------------------------------
# GIF builders.  Each returns (frames, duration_ms, one-line scene summary).
# ---------------------------------------------------------------------------

Builder = Callable[[], Tuple[List[Image.Image], int, str]]


def build_joints():
    kinds = [
        ("hinge", ("hinge", "dist=0.5", "rotate_a=True, rotate_b=True")),
        (
            "weld",
            (
                "weld",
                "dist=0.5, rotate_a=False, rotate_b=False",
                "fixed_rotation_a=0.0, fixed_rotation_b=0.0",
            ),
        ),
        (
            "pin",
            (
                "pin",
                "dist=0.0, anchor_a=(1, 0), anchor_b=(-1, 0)",
                "rotate_a=True, rotate_b=True",
            ),
        ),
        (
            "collidable",
            ("collidable rod", "dist=0.5, collidable=True", "width=0.02"),
        ),
        (
            "chain",
            (
                "chain of joints",
                "anchors=(1, 0)/(-1, 0), dist=0.12",
                "collidable=True, width=0.0 (waterfall)",
            ),
        ),
        (
            "mass",
            (
                "rod + attached mass",
                "Joint(mass, joint.landmark)",
                "anchor_b=(0, 0), dist=0.0, mass=3.0",
            ),
        ),
    ]
    size, zoom = (275, 275), 0.72
    envs = []
    for kind, _ in kinds:
        env = configure(
            vmas.make_env(JointScenario(kind), num_envs=1, seed=0), size, zoom
        )
        env.reset(seed=0)
        envs.append(env)
    frames = []
    n_steps = 40
    for t in range(n_steps):
        # identical couple push in every panel, reversing twice so the
        # assembly rocks instead of spinning away
        sign = 1.0 if t < 15 else (-1.0 if t < 30 else 1.0)
        panels = []
        for (kind, label), env in zip(kinds, envs):
            image = render(env)
            if kind == "pin":  # mark the shared anchor point
                a, b = env.world.agents
                mid = (
                    (pos_of(a)[0] + pos_of(b)[0]) / 2,
                    (pos_of(a)[1] + pos_of(b)[1]) / 2,
                )
                px, py = world_to_pixel(mid[0], mid[1], size, zoom)
                draw = ImageDraw.Draw(image)
                draw.ellipse(
                    [px - 4, py - 4, px + 4, py + 4],
                    fill=(255, 255, 255),
                    outline=(20, 20, 20),
                    width=2,
                )
            panels.append(Panel(image, label))
        frames.append(
            compose(
                "Joints: six configurations",
                f"push: left=[0,{-0.45 * sign:+.2f}]  right=[0,{0.45 * sign:+.2f}]",
                panels,
                cols=3,
                footer="boxes collidable; ball passes through non-collidable "
                "rods, deflects off the collidable one",
            )
        )
        for (kind, _), env in zip(kinds, envs):
            if kind == "chain":
                actions = [
                    torch.tensor([[0.0, -0.45 * sign]]),
                    torch.zeros(1, 2),
                    torch.zeros(1, 2),
                    torch.tensor([[0.0, 0.45 * sign]]),
                ]
            else:
                actions = [
                    torch.tensor([[0.0, -0.45 * sign]]),
                    torch.tensor([[0.0, 0.45 * sign]]),
                ]
            env.step(actions)
    return (
        frames,
        110,
        (
            "hinge/weld/pin/collidable rod/chain/rod+mass under the same "
            "push; ball deflects only off collidable rod and boxes"
        ),
    )


def build_dynamics():
    panels_spec = [
        ("holonomic", ("Holonomic", "dynamics=Holonomic()")),
        ("diff_drive", ("DiffDrive", 'dynamics=DiffDrive(world, integration="rk4")')),
    ]
    size, zoom = (320, 320), 1.15
    envs, trails = [], [[], []]
    for kind, _ in panels_spec:
        env = configure(
            vmas.make_env(DynamicsScenario(kind), num_envs=1, seed=0), size, zoom
        )
        env.reset(seed=0)
        envs.append(env)
    # (action, repetitions): hold, phase 1, phase 2, hold
    schedule = [(None, 4), ((0.0, 1.0), 16), ((1.0, 0.0), 24), (None, 6)]
    frames = []
    for action, reps in schedule:
        for _ in range(reps):
            panels = []
            for i, ((_, label), env) in enumerate(zip(panels_spec, envs)):
                agent = env.world.agents[0]
                trails[i].append(pos_of(agent))
                image = render(env)
                draw_trail(image, trails[i], size, zoom)
                draw_heading_tick(
                    image, pos_of(agent), agent.state.rot[0, 0].item(), size, zoom
                )
                panels.append(Panel(image, label))
            header = (
                "action = [0, 1]"
                if action == (0.0, 1.0)
                else "action = [1, 0]"
                if action == (1.0, 0.0)
                else "same action, both panels"
            )
            frames.append(
                compose(
                    "Dynamics: same action, two motion models",
                    header,
                    panels,
                    cols=2,
                    footer="box axis + tick = heading. Holonomic: action=force. "
                    "DiffDrive: [forward, angular] vel",
                )
            )
            if action is not None:
                for env in envs:
                    env.step([torch.tensor([action], dtype=torch.float32)])
    return (
        frames,
        110,
        (
            "[0,1]: holonomic slides +y, diff-drive rotates on the "
            "spot; [1,0]: holonomic pushes +x, diff-drive drives "
            "along its new heading"
        ),
    )


def build_gravity():
    specs = [
        ("none", ("no gravity", "World(gravity=(0, 0))")),
        ("world", ("world gravity", "World(gravity=(0, -0.5))")),
        (
            "entity",
            (
                "per-entity gravity",
                "World(gravity=(0, 0))",
                "red Agent(gravity=(0, -0.5))",
            ),
        ),
    ]
    size, zoom = (245, 300), 0.95
    envs = []
    for mode, _ in specs:
        env = configure(
            vmas.make_env(GravityScenario(mode), num_envs=1, seed=0), size, zoom
        )
        env.reset(seed=0)
        envs.append(env)
    frames = []
    for _ in range(68):
        panels = [Panel(render(env), label) for (_, label), env in zip(specs, envs)]
        frames.append(
            compose(
                "Gravity: world vs per-entity",
                "zero actions",
                panels,
                cols=3,
                footer="identical drop in every panel; per-entity gravity is added "
                "on top of world gravity (here world gravity is zero)",
            )
        )
        for env in envs:
            env.step([torch.zeros(1, 2), torch.zeros(1, 2)])
    return (
        frames,
        90,
        ("both float / both fall to floor / only red falls, " "blue floats"),
    )


def _lidar_bars(measurements, max_range, width, height=64):
    """Bars of max_range - measure(): taller/redder = something closer."""
    image = Image.new("RGB", (width, height), BACKGROUND)
    draw = ImageDraw.Draw(image)
    n = len(measurements)
    bar_w = width / n
    for i, dist in enumerate(measurements):
        closeness = max(0.0, min(1.0, (max_range - dist) / max_range))
        bar_h = 4 + closeness * (height - 22)
        color = (200, 60, 40) if dist < max_range - 1e-6 else (190, 190, 190)
        x0 = i * bar_w + 1
        draw.rectangle(
            [x0, height - 14 - bar_h, x0 + bar_w - 2, height - 14], fill=color
        )
    draw.line([0, height - 14, width, height - 14], fill=BORDER)
    draw.text(
        (2, height - 12), "max_range - measure() per ray", font=SMALL_FONT, fill=MUTED
    )
    return image


def build_sensors():
    size, zoom = (320, 320), 0.8
    envs = []
    for n_rays in (12, 24):
        env = configure(
            vmas.make_env(SensorScenario(n_rays), num_envs=1, seed=0), size, zoom
        )
        env.reset(seed=0)
        envs.append(env)
    frames = []
    for t in range(60):  # one full orbit, seamless loop
        angle = 2 * math.pi * t / 60
        target = torch.tensor([[0.45 * math.cos(angle), 0.45 * math.sin(angle)]])
        panels = []
        for n_rays, env in zip((12, 24), envs):
            obstacle = env.scenario.obstacle
            # PD-drive the obstacle around the same circular path in both panels
            obstacle.set_vel((target - obstacle.state.pos) * 8, batch_index=None)
            env.step([torch.zeros(1, 2)])
            measurements = env.world.agents[0].sensors[0].measure()[0].tolist()
            image = render(env)
            draw_heading_tick(image, (0.0, 0.0), 0.0, size, zoom)
            panels.append(
                Panel(
                    image,
                    (
                        f"Lidar, {n_rays} rays",
                        f"Lidar(n_rays={n_rays}, max_range=0.65)",
                    ),
                    below=_lidar_bars(measurements, 0.65, size[0]),
                )
            )
        frames.append(
            compose(
                "Sensors: lidar rays and readings",
                "obstacle orbits the agent",
                panels,
                cols=2,
                footer="rays end at the measured distance; bars below are synced "
                "to the same measure() call (red = hit)",
            )
        )
    return (
        frames,
        100,
        (
            "12 vs 24 rays tracking the same orbiting obstacle; "
            "reading bars synced to rendered rays"
        ),
    )


def _camera_strip(colors, width, height=64):
    """The Camera1D output as a strip of RGB cells, centre ray marked."""
    image = Image.new("RGB", (width, height), BACKGROUND)
    draw = ImageDraw.Draw(image)
    n = len(colors)
    cell_w = width / n
    strip_h = height - 20
    for i, color in enumerate(colors):
        rgb = tuple(max(0, min(255, round(c * 255))) for c in color)
        draw.rectangle(
            [i * cell_w, 0, (i + 1) * cell_w - 1, strip_h],
            fill=rgb,
            outline=(255, 255, 255),
        )
    centre_x = (n // 2 + 0.5) * cell_w
    draw.polygon(
        [
            (centre_x - 5, strip_h + 2),
            (centre_x + 5, strip_h + 2),
            (centre_x, strip_h + 9),
        ],
        fill=INK,
    )
    draw.text((2, strip_h + 6), "ray 0 (agent's right)", font=SMALL_FONT, fill=MUTED)
    right = "ray 30 (agent's left)"
    draw.text(
        (width - draw.textlength(right, font=SMALL_FONT) - 2, strip_h + 6),
        right,
        font=SMALL_FONT,
        fill=MUTED,
    )
    return image


def build_camera():
    size, zoom = (400, 400), 0.85
    env = configure(vmas.make_env(CameraScenario(), num_envs=1, seed=0), size, zoom)
    env.reset(seed=0)
    frames = []
    for t in range(60):  # full 360-degree heading sweep, seamless loop
        heading = 2 * math.pi * t / 60
        env.world.agents[0].set_rot(torch.tensor([[heading]]), batch_index=None)
        colors = env.scenario.camera.measure()[0].tolist()
        image = render(env)
        draw_heading_tick(image, (0.0, 0.0), heading, size, zoom, length=0.2)
        panel = Panel(
            image,
            (
                "Camera1D heading sweep",
                "Camera1D(fov=2*pi/3, n_rays=31, max_range=1.0)",
                "coloured targets every 45 deg",
            ),
            below=_camera_strip(colors, size[0]),
        )
        frames.append(
            compose(
                "1D camera: colour rays",
                f"heading = {math.degrees(heading):.0f} deg",
                [panel],
                cols=1,
                footer="strip = synced measure(), centre cell = straight ahead",
            )
        )
        env.step([torch.zeros(1, 2)])
    return (
        frames,
        100,
        (
            "heading sweeps 360 deg past 8 staged coloured "
            "targets; 31-cell RGB strip synced below"
        ),
    )


def build_vectorization():
    size, zoom = (235, 235), 1.15
    env = configure(
        vmas.make_env("navigation", num_envs=6, seed=0, n_agents=2), size, zoom
    )
    declutter(env)
    env.reset(seed=0)
    reset_frame = 32
    frames = []
    for t in range(64):
        if t == reset_frame:
            env.reset_at(2)  # only env 2 respawns; the rest keep their state
        panels = []
        for i in range(6):
            highlighted = i == 2 and reset_frame <= t < reset_frame + 8
            label = (
                f"env {i}  steps={int(env.steps[i])}"
                + ("  <- reset_at(2)" if highlighted else ""),
            )
            panels.append(
                Panel(
                    render(env, env_index=i),
                    label,
                    border=ACCENT if i == 2 else BORDER,
                    border_width=3 if highlighted else 1,
                )
            )
        header = (
            "env.reset_at(2): only env 2 respawns"
            if t >= reset_frame
            else "one step advances all 6 envs"
        )
        frames.append(
            compose(
                "Vectorization: num_envs=6 in one batch",
                header,
                panels,
                cols=3,
                footer="navigation, hand PD to goals (lidar/action rendering "
                "off); env 2 restarts, others continue",
                header_color=ACCENT if reset_frame <= t < reset_frame + 8 else MUTED,
            )
        )
        # deterministic hand controller: PD toward each agent's goal,
        # computed for the whole batch at once (no per-env loop in VMAS)
        actions = [
            torch.clamp(
                2.0 * (agent.goal.state.pos - agent.state.pos) - 0.5 * agent.state.vel,
                -1,
                1,
            )
            for agent in env.agents
        ]
        env.step(actions)
    return (
        frames,
        100,
        (
            "6 navigation envs rendered per env_index; env 2 "
            "reset_at(2) mid-run, others continue (step counters)"
        ),
    )


def build_communication():
    size, zoom = (440, 390), 0.88
    env = configure(
        vmas.make_env("simple_speaker_listener", num_envs=1, seed=0), size, zoom
    )
    obs = env.reset(seed=0)
    speaker, listener = env.world.agents
    # stage a readable scene: speaker top-left, listener bottom-left,
    # red/green/blue landmarks on the right, green is the goal
    set_pos(speaker, -0.75, 0.6)
    set_pos(listener, -0.6, -0.55)
    zero_vel(listener)
    for landmark, (x, y) in zip(
        env.world.landmarks, [(0.65, 0.55), (0.65, -0.05), (0.65, -0.65)]
    ):
        set_pos(landmark, x, y)
    speaker.goal_b = env.world.landmarks[1]  # green
    listener.color = env.world.landmarks[1].color + torch.tensor([0.45, 0.45, 0.45])
    message = torch.tensor([[0.0, 1.0, 0.0]])  # one-hot for "green"
    speaker_action = torch.cat([torch.zeros(1, 2), message], dim=1)
    # priming step so the listener observation matches the staged scene
    obs, _, _, _ = env.step([speaker_action, torch.zeros(1, 2)])
    frames, trail = [], []
    for t in range(54):
        image = render(env)
        trail.append(pos_of(listener))
        draw_trail(image, trail, size, zoom)
        draw = ImageDraw.Draw(image)
        # dashed message link speaker -> listener
        sx, sy = world_to_pixel(*pos_of(speaker), size, zoom)
        lx, ly = world_to_pixel(*pos_of(listener), size, zoom)
        for s in range(0, 21, 2):
            f0, f1 = s / 21, (s + 1) / 21
            draw.line(
                [
                    sx + (lx - sx) * f0,
                    sy + (ly - sy) * f0,
                    sx + (lx - sx) * f1,
                    sy + (ly - sy) * f1,
                ],
                fill=(120, 120, 120),
                width=2,
            )
        # ring the messaged (green) landmark
        gx, gy = world_to_pixel(0.65, -0.05, size, zoom)
        draw.ellipse([gx - 26, gy - 26, gx + 26, gy + 26], outline=ACCENT, width=3)
        draw_chip(image, (sx - 30, sy - 42), "speaker")
        draw_chip(image, (lx - 28, ly + 24), "listener")
        draw_chip(image, (gx - 62, gy - 48), "goal: green")
        panel = Panel(
            image,
            (
                "simple_speaker_listener, dim_c=3",
                "speaker action = [0, 0, 0, 1, 0]  (physical + msg)",
            ),
        )
        frames.append(
            compose(
                "Communication actions",
                "msg = [0, 1, 0] (green)",
                [panel],
                cols=1,
                footer="listener decodes msg, PD-drives to green; "
                "speaker cannot move",
            )
        )
        if 4 <= t < 50:
            # decode: message is the last dim_c obs entries, landmark
            # relative positions precede it -- exactly the tutorial layout
            listener_obs = obs[1][0]
            goal_index = int(listener_obs[-env.world.dim_c :].argmax())
            rel_goal = listener_obs[2:8].reshape(3, 2)[goal_index]
            action = torch.clamp(2.5 * rel_goal - listener_obs[:2], -1, 1)
            obs, _, _, _ = env.step([speaker_action, action.unsqueeze(0)])
    return (
        frames,
        110,
        (
            "speaker sends one-hot [0,1,0]; listener decodes it "
            "from its observation and drives to the green landmark"
        ),
    )


def _stage_flocking(env):
    """Deterministic flocking start: target + flock bottom, obstacles top."""
    starts = [(0.0, -0.75), (-0.18, -0.95), (0.18, -0.95), (-0.35, -0.8), (0.35, -0.8)]
    for agent, (x, y) in zip(env.world.agents, starts):
        set_pos(agent, x, y)
        zero_vel(agent)
    for obstacle, (x, y) in zip(
        env.scenario.obstacles, [(-0.8, 0.7), (0.8, 0.7), (0.0, 0.9)]
    ):
        set_pos(obstacle, x, y)


def build_scripted_agents():
    size, zoom = (275, 275), 1.25
    specs = [
        ("zero actions", "policy agents: actions = 0"),
        ("HeuristicPolicy", "HeuristicPolicy.compute_action(obs)"),
        ("hand PD to target", "actions = PD(scripted target pos)"),
    ]
    envs, trails = [], [[], [], []]
    for _ in specs:
        env = configure(
            vmas.make_env("flocking", num_envs=1, seed=0, n_agents=4, n_obstacles=3),
            size,
            zoom,
        )
        env.reset(seed=0)
        declutter(env)
        _stage_flocking(env)
        envs.append(env)
    heuristic = HeuristicPolicy(continuous_action=True)
    frames = []
    for _ in range(50):
        panels = []
        for i, (env, label) in enumerate(zip(envs, specs)):
            target = env.world.scripted_agents[0]
            trails[i].append(pos_of(target))
            image = render(env)
            draw_trail(image, trails[i], size, zoom, color=(90, 170, 90))
            panels.append(Panel(image, label))
        frames.append(
            compose(
                "Scripted agents: the green target flies itself",
                "target has action_script, no policy slot",
                panels,
                cols=3,
                footer="identical start, only policy actions differ (lidar "
                "rendering off). HeuristicPolicy circles the centre, "
                "it does not chase the target",
            )
        )
        for i, env in enumerate(envs):
            if i == 0:
                actions = [torch.zeros(1, 2) for _ in env.agents]
            elif i == 1:
                obs = [env.scenario.observation(agent) for agent in env.agents]
                actions = [
                    heuristic.compute_action(o, agent.u_range)
                    for o, agent in zip(obs, env.agents)
                ]
            else:
                target_pos = env.world.scripted_agents[0].state.pos
                actions = [
                    torch.clamp(
                        2.0 * (target_pos - agent.state.pos) - 0.8 * agent.state.vel,
                        -1,
                        1,
                    )
                    for agent in env.agents
                ]
            env.step(actions)
    return (
        frames,
        110,
        (
            "scripted target identical in all panels; zero vs "
            "HeuristicPolicy (circles centre) vs hand PD following "
            "the target"
        ),
    )


def _velocity_chart(series, upto, phase_end, width, height=150):
    """vx traces for both panels, drawn up to the current step."""
    image = Image.new("RGB", (width, height), BACKGROUND)
    draw = ImageDraw.Draw(image)
    left, right, top, bottom = 44, width - 12, 14, height - 28
    n_steps = len(series[0]) - 1
    v_min, v_max = -0.05, 0.55

    def xy(step, v):
        return (
            left + (right - left) * step / n_steps,
            bottom - (bottom - top) * (v - v_min) / (v_max - v_min),
        )

    # phase shading + axes
    phase_x, _ = xy(phase_end, 0)
    draw.rectangle([left, top, phase_x, bottom], fill=(242, 246, 252))
    draw.rectangle([left, top, right, bottom], outline=BORDER)
    for v, label in [(0.0, "0"), (0.4, "0.4 target"), (0.5, "0.5")]:
        _, y = xy(0, v)
        draw.line([left, y, right, y], fill=(220, 220, 220))
        draw.text((2, y - 6), label, font=SMALL_FONT, fill=MUTED)
    # dashed target during phase 1
    _, y_target = xy(0, 0.4)
    for x in range(left, int(phase_x), 8):
        draw.line([x, y_target, min(x + 4, phase_x), y_target], fill=INK, width=1)
    draw.text((left + 4, top + 2), "action [0.4, 0]", font=SMALL_FONT, fill=MUTED)
    draw.text((phase_x + 4, bottom - 16), "action [0, 0]", font=SMALL_FONT, fill=MUTED)
    colors = [(40, 90, 200), (210, 90, 30)]
    labels = ["with controller vx", "force only vx"]
    for values, color, label in zip(series, colors, labels):
        points = [xy(step, values[step]) for step in range(min(upto, n_steps) + 1)]
        if len(points) > 1:
            draw.line(points, fill=color, width=3)
        draw.ellipse(
            [
                points[-1][0] - 3,
                points[-1][1] - 3,
                points[-1][0] + 3,
                points[-1][1] + 3,
            ],
            fill=color,
        )
    lx = right - 150
    for j, (color, label) in enumerate(zip(colors, labels)):
        y = top + 4 + j * 16
        draw.line([lx, y + 5, lx + 18, y + 5], fill=color, width=3)
        draw.text((lx + 22, y), label, font=SMALL_FONT, fill=INK)
    draw.text((left, bottom + 6), "step", font=SMALL_FONT, fill=MUTED)
    draw.text(
        (right - 70, bottom + 6),
        f"step {min(upto, n_steps)}/{n_steps}",
        font=SMALL_FONT,
        fill=MUTED,
    )
    return image


def build_controllers():
    size, zoom = (360, 200), 0.62  # wide view: motion is along x
    specs = [
        (
            True,
            (
                "velocity controller",
                "use_velocity_controller=True",
                "VelocityController([2, 6, 0.002])",
            ),
        ),
        (
            False,
            (
                "force only",
                "use_velocity_controller=False",
                "action is a force, no controller",
            ),
        ),
    ]
    phase = 44  # steps of [0.4, 0], then 44 steps of [0, 0] (dt=0.05)
    # first pass without rendering: record vx every step for the chart,
    # and the positions for trails
    series, trails = [], []
    for use_controller, _ in specs:
        env = vmas.make_env(ControllerScenario(use_controller), num_envs=1, seed=0)
        env.reset(seed=0)
        agent = env.world.agents[0]
        vx, trail = [0.0], [pos_of(agent)]
        for t in range(2 * phase):
            action = torch.tensor([[0.4, 0.0]]) if t < phase else torch.zeros(1, 2)
            env.step([action])
            vx.append(agent.state.vel[0, 0].item())
            trail.append(pos_of(agent))
        series.append(vx)
        trails.append(trail)
    assert series[0][phase] > 0.35 and abs(series[0][-1]) < 0.01, series[0]
    assert series[1][phase] > 0.45 and series[1][-1] > 0.1, series[1]
    # second pass: render every second step (identical deterministic run)
    envs = []
    for use_controller, _ in specs:
        env = configure(
            vmas.make_env(ControllerScenario(use_controller), num_envs=1, seed=0),
            size,
            zoom,
        )
        env.reset(seed=0)
        envs.append(env)
    frames = []
    chart_width = size[0] * 2 + 8
    for step in list(range(0, 2 * phase + 1, 2)) + [2 * phase] * 4:
        panels = []
        for i, ((_, label), env) in enumerate(zip(specs, envs)):
            image = render(env)
            draw_trail(image, trails[i][: step + 1], size, zoom)
            draw_heading_tick(image, pos_of(env.world.agents[0]), 0.0, size, zoom)
            panels.append(Panel(image, label))
        header = (
            "action = [0.4, 0]" if step < phase else "action = [0, 0]  (brake vs coast)"
        )
        frame = compose(
            "Velocity controller: track, then brake",
            header,
            panels,
            cols=2,
            footer="give_way wiring (drag=0, dt=0.05, v_range=0.5); "
            "chart below is the synced vx trace",
        )
        chart = _velocity_chart(series, step, phase, chart_width)
        full = Image.new(
            "RGB", (frame.width, frame.height + chart.height + 4), BACKGROUND
        )
        full.paste(frame, (0, 0))
        full.paste(chart, ((frame.width - chart_width) // 2, frame.height + 4))
        frames.append(full)
        if step < 2 * phase:
            for env in envs:
                for _ in range(2):
                    action = (
                        torch.tensor([[0.4, 0.0]])
                        if env.steps[0] < phase
                        else torch.zeros(1, 2)
                    )
                    env.step([action])
    return (
        frames,
        125,
        (
            "controller tracks 0.4 then brakes to vx~0; force "
            "overshoots to the 0.5 cap and coasts (vx chart synced)"
        ),
    )


def _pd_actions(env):
    """Hand PD toward each agent's goal (navigation panels)."""
    return [
        torch.clamp(
            2.0 * (agent.goal.state.pos - agent.state.pos) - 0.5 * agent.state.vel,
            -1,
            1,
        )
        for agent in env.agents
    ]


def build_seeding():
    size, zoom = (275, 275), 1.15
    specs = [
        (42, ("reset(seed=42)", "first env")),
        (42, ("reset(seed=42)", "second env: identical")),
        (43, ("reset(seed=43)", "different seed, different start")),
    ]
    envs, starts = [], []
    for seed, _ in specs:
        env = configure(
            vmas.make_env("navigation", num_envs=1, seed=0, n_agents=2), size, zoom
        )
        declutter(env)
        obs = env.reset(seed=seed)
        starts.append([o.clone() for o in obs])
        envs.append(env)
    assert all(torch.equal(a, b) for a, b in zip(starts[0], starts[1]))
    assert not all(torch.equal(a, b) for a, b in zip(starts[0], starts[2]))
    frames = []
    for _ in range(48):
        panels = [Panel(render(env), label) for env, (_, label) in zip(envs, specs)]
        frames.append(
            compose(
                "Seeding: same seed, same reset",
                "same PD actions in every panel",
                panels,
                cols=3,
                footer="panels 1-2 stay in lockstep; seed 43 starts elsewhere",
            )
        )
        for env in envs:
            env.step(_pd_actions(env))
    return (
        frames,
        100,
        "reset(seed=42) twice identical and in lockstep; seed=43 differs",
    )


def build_spaces():
    size, zoom = (275, 275), 1.15
    specs = [
        ({}, ("continuous (default)", "action: (num_envs, 2) floats")),
        (
            {"continuous_actions": False},
            ("discrete", "continuous_actions=False"),
        ),
        (
            {"continuous_actions": False, "multidiscrete_actions": True},
            ("multi-discrete", "multidiscrete_actions=True"),
        ),
    ]
    envs = []
    for kwargs, _ in specs:
        env = configure(
            vmas.make_env("navigation", num_envs=1, seed=0, n_agents=2, **kwargs),
            size,
            zoom,
        )
        declutter(env)
        env.reset(seed=0)
        envs.append(env)
    frames = []
    for _ in range(56):
        panels = [Panel(render(env), label) for env, (_, label) in zip(envs, specs)]
        frames.append(
            compose(
                "Action spaces: same task, three interfaces",
                "identical start, same PD intent",
                panels,
                cols=3,
                footer="discrete modes quantize each PD dimension to {-1, 0, +1}",
            )
        )
        for i, env in enumerate(envs):
            pd = _pd_actions(env)
            if i == 0:
                actions = pd
            else:
                # n=3 symbols: 0 = stay, 1 = -u_range, 2 = +u_range
                symbols = [
                    torch.where(a > 0.25, 2, torch.where(a < -0.25, 1, 0)) for a in pd
                ]
                if i == 1:  # flat index over the two dimensions
                    actions = [s[:, 0] * 3 + s[:, 1] for s in symbols]
                else:
                    actions = symbols
            env.step(actions)
    return (
        frames,
        100,
        "continuous vs discrete vs multi-discrete PD to goals, same start",
    )


def build_differentiability():
    size, zoom = (235, 235), 1.15
    # Optimise a constant force exactly as the tutorial does, keeping
    # the force at a few iterations to replay as panels.
    env = vmas.make_env("navigation", num_envs=1, seed=0, n_agents=1, grad_enabled=True)
    force = torch.zeros(1, 2, requires_grad=True)
    optimizer = torch.optim.Adam([force], lr=0.1)
    keep = [0, 2, 5, 10, 20, 59]
    forces, losses = {}, {}
    for iteration in range(60):
        if iteration in keep:
            forces[iteration] = torch.tanh(force).detach().clone()
        env.reset(seed=0)
        for _ in range(50):
            obs, _, _, _ = env.step([torch.tanh(force)])
        loss = (obs[0][:, 4:6] ** 2).sum()
        if iteration in keep:
            losses[iteration] = loss.item()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert losses[59] < 0.05 and losses[59] < losses[0]
    envs = []
    for iteration in keep:
        panel_env = configure(
            vmas.make_env("navigation", num_envs=1, seed=0, n_agents=1), size, zoom
        )
        declutter(panel_env)
        panel_env.reset(seed=0)
        envs.append(panel_env)
    frames, trails = [], [[] for _ in keep]
    for _ in range(50):
        panels = []
        for i, (iteration, panel_env) in enumerate(zip(keep, envs)):
            trails[i].append(pos_of(panel_env.world.agents[0]))
            image = render(panel_env)
            draw_trail(image, trails[i], size, zoom)
            panels.append(
                Panel(
                    image,
                    (
                        f"iteration {iteration}",
                        f"squared goal distance {losses[iteration]:.3f}",
                    ),
                )
            )
        frames.append(
            compose(
                "Differentiability: gradient descent on a force",
                "grad_enabled=True, 50 steps",
                panels,
                cols=3,
                footer="agent (light) drives to goal (dark); only the force changes",
            )
        )
        for iteration, panel_env in zip(keep, envs):
            panel_env.step([forces[iteration]])
    return (
        frames,
        100,
        "constant force optimised by backprop; panels replay iterations "
        "0/2/5/10/20/59 reaching the goal",
    )


# ---------------------------------------------------------------------------
# Registry / entry point
# ---------------------------------------------------------------------------

GIF_BUILDERS: dict = {
    "joints": ("simulator/joints.gif", build_joints),
    "dynamics": ("simulator/dynamics.gif", build_dynamics),
    "gravity": ("simulator/gravity.gif", build_gravity),
    "sensors": ("simulator/sensors.gif", build_sensors),
    "camera": ("simulator/camera.gif", build_camera),
    "controllers": ("simulator/controllers.gif", build_controllers),
    "vectorization": ("environment/vectorization.gif", build_vectorization),
    "communication": ("environment/communication.gif", build_communication),
    "scripted_agents": ("scenario/scripted_agents.gif", build_scripted_agents),
    "seeding": ("environment/seeding.gif", build_seeding),
    "spaces": ("environment/spaces.gif", build_spaces),
    "differentiability": (
        "environment/differentiability.gif",
        build_differentiability,
    ),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="*", help="GIF names to build (default: all)")
    parser.add_argument("--list", action="store_true", help="list GIF names and exit")
    args = parser.parse_args()
    if args.list:
        for name, (rel_path, _) in GIF_BUILDERS.items():
            print(f"{name:16s} tutorials/{rel_path}")
        return
    unknown = [n for n in args.names if n not in GIF_BUILDERS]
    if unknown:
        parser.error(f"unknown GIF name(s): {unknown}; see --list")
    for name in args.names or list(GIF_BUILDERS):
        rel_path, builder = GIF_BUILDERS[name]
        torch.manual_seed(0)
        frames, duration_ms, summary = builder()
        path = TUTORIALS_DIR / rel_path
        size_bytes = save_gif(frames, path, duration_ms)
        print(
            f"{rel_path}: {len(frames)} frames, "
            f"{frames[0].width}x{frames[0].height}, "
            f"{duration_ms} ms/frame ({len(frames) * duration_ms / 1000:.1f}s), "
            f"{size_bytes / 1024:.0f} KiB -- {summary}",
            flush=True,
        )


if __name__ == "__main__":
    main()
