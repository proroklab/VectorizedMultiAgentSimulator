#  Copyright (c) ProrokLab.
#
#  This source code is licensed under the license found in the
#  LICENSE file in the root directory of this source tree.

from __future__ import annotations

import typing
from abc import ABC, abstractmethod
from typing import Callable, List, Tuple, Union

import torch

import vmas.simulator.core
from vmas.simulator.utils import Color

if typing.TYPE_CHECKING:
    from vmas.simulator.rendering import Geom


class Sensor(ABC):
    def __init__(self, world: vmas.simulator.core.World):
        super().__init__()
        self._world = world
        self._agent: Union[vmas.simulator.core.Agent, None] = None

    @property
    def agent(self) -> Union[vmas.simulator.core.Agent, None]:
        return self._agent

    @agent.setter
    def agent(self, agent: vmas.simulator.core.Agent):
        self._agent = agent

    @abstractmethod
    def measure(self):
        raise NotImplementedError

    @abstractmethod
    def render(self, env_index: int = 0) -> "List[Geom]":
        raise NotImplementedError

    def to(self, device: torch.device):
        raise NotImplementedError


class Lidar(Sensor):
    def __init__(
        self,
        world: vmas.simulator.core.World,
        angle_start: float = 0.0,
        angle_end: float = 2 * torch.pi,
        n_rays: int = 8,
        max_range: float = 1.0,
        entity_filter: Callable[[vmas.simulator.core.Entity], bool] = lambda _: True,
        include_non_collidable: bool = False,
        render_color: Union[Color, Tuple[float, float, float]] = Color.GRAY,
        alpha: float = 1.0,
        render: bool = True,
    ):
        super().__init__(world)
        if (angle_start - angle_end) % (torch.pi * 2) < 1e-5:
            angles = torch.linspace(
                angle_start, angle_end, n_rays + 1, device=self._world.device
            )[:n_rays]
        else:
            angles = torch.linspace(
                angle_start, angle_end, n_rays, device=self._world.device
            )

        self._angles = angles.repeat(self._world.batch_dim, 1)
        self._max_range = max_range
        self._last_measurement = None
        self._render = render
        self._entity_filter = entity_filter
        self._include_non_collidable = include_non_collidable
        self._render_color = render_color
        self._alpha = alpha

    def to(self, device: torch.device):
        self._angles = self._angles.to(device)

    @property
    def entity_filter(self):
        return self._entity_filter

    @entity_filter.setter
    def entity_filter(
        self, entity_filter: Callable[[vmas.simulator.core.Entity], bool]
    ):
        self._entity_filter = entity_filter

    @property
    def render_color(self):
        if isinstance(self._render_color, Color):
            return self._render_color.value
        return self._render_color

    @property
    def alpha(self):
        return self._alpha

    def measure(self, vectorized: bool = True):
        if not vectorized:
            dists = []
            for angle in self._angles.unbind(1):
                dists.append(
                    self._world.cast_ray(
                        self.agent,
                        angle + self.agent.state.rot.squeeze(-1),
                        max_range=self._max_range,
                        entity_filter=self.entity_filter,
                        include_non_collidable=self._include_non_collidable,
                    )
                )
            measurement = torch.stack(dists, dim=1)

        else:
            measurement = self._world.cast_rays(
                self.agent,
                self._angles + self.agent.state.rot,
                max_range=self._max_range,
                entity_filter=self.entity_filter,
                include_non_collidable=self._include_non_collidable,
            )
        self._last_measurement = measurement
        return measurement

    def set_render(self, render: bool):
        self._render = render

    def render(self, env_index: int = 0) -> "List[Geom]":
        if not self._render:
            return []
        from vmas.simulator import rendering

        geoms: List[rendering.Geom] = []
        if self._last_measurement is not None:
            for angle, dist in zip(
                self._angles.unbind(1), self._last_measurement.unbind(1)
            ):
                angle = angle[env_index] + self.agent.state.rot.squeeze(-1)[env_index]
                ray = rendering.Line(
                    (0, 0),
                    (dist[env_index], 0),
                    width=0.05,
                )
                xform = rendering.Transform()
                xform.set_translation(*self.agent.state.pos[env_index])
                xform.set_rotation(angle)
                ray.add_attr(xform)
                ray.set_color(r=0, g=0, b=0, alpha=self.alpha)

                ray_circ = rendering.make_circle(0.01)
                ray_circ.set_color(*self.render_color, alpha=self.alpha)
                xform = rendering.Transform()
                rot = torch.stack([torch.cos(angle), torch.sin(angle)], dim=-1)
                pos_circ = (
                    self.agent.state.pos[env_index] + rot * dist.unsqueeze(1)[env_index]
                )
                xform.set_translation(*pos_circ)
                ray_circ.add_attr(xform)

                geoms.append(ray)
                geoms.append(ray_circ)
        return geoms


class Camera1D(Sensor):
    """A 1D camera: a row of rays that see the color of the first entity they hit.

    The ``n_rays`` rays are spread evenly over ``fov`` and centered on the agent's heading,
    so with an odd ``n_rays`` the middle ray points where the agent is facing.
    Rays are ordered counter-clockwise, like the :class:`Lidar`'s, so the first ray is on the agent's right.
    Like the :class:`Lidar`, the camera only sees entities that collide with the agent, unless
    ``include_non_collidable`` is set (e.g. to see goals).

    Args:
        world (World): the world the sensor is in
        fov (float): the field of view, in radians
        n_rays (int): the number of rays (pixels)
        max_range (float): rays that hit nothing within this distance see ``background_color``
        entity_filter (Callable[[Entity], bool]): only entities for which this returns ``True`` are seen
        include_non_collidable (bool): if ``True``, also see entities that do not collide with the agent
        background_color (Union[Color, Tuple[float, float, float]]): the color seen by rays that hit nothing
        return_distance (bool): if ``True``, :meth:`measure` also returns the distance traveled by each ray
        alpha (float): the alpha of the rendered rays
        render (bool): whether to render the rays

    """

    def __init__(
        self,
        world: vmas.simulator.core.World,
        fov: float = torch.pi / 2,
        n_rays: int = 15,
        max_range: float = 1.0,
        entity_filter: Callable[[vmas.simulator.core.Entity], bool] = lambda _: True,
        include_non_collidable: bool = False,
        background_color: Union[Color, Tuple[float, float, float]] = (1.0, 1.0, 1.0),
        return_distance: bool = False,
        alpha: float = 1.0,
        render: bool = True,
    ):
        super().__init__(world)
        # The center of each of n_rays equal slices of the field of view
        angles = fov * (
            (torch.arange(n_rays, device=self._world.device) + 0.5) / n_rays - 0.5
        )
        self._angles = angles.repeat(self._world.batch_dim, 1)
        self._max_range = max_range
        self._entity_filter = entity_filter
        self._include_non_collidable = include_non_collidable
        self._background_color = background_color
        self._return_distance = return_distance
        self._alpha = alpha
        self._render = render
        self._last_colors = None
        self._last_dists = None

    def to(self, device: torch.device):
        self._angles = self._angles.to(device)

    @property
    def entity_filter(self):
        return self._entity_filter

    @entity_filter.setter
    def entity_filter(
        self, entity_filter: Callable[[vmas.simulator.core.Entity], bool]
    ):
        self._entity_filter = entity_filter

    @property
    def background_color(self):
        if isinstance(self._background_color, Color):
            return self._background_color.value
        return self._background_color

    @property
    def alpha(self):
        return self._alpha

    def measure(self):
        """Returns the color seen by each ray, of shape ``(batch_dim, n_rays, 3)``.

        If ``return_distance``, the distance traveled by each ray is appended,
        giving shape ``(batch_dim, n_rays, 4)``.
        """
        dists, entity_index = self._world.cast_rays(
            self.agent,
            self._angles + self.agent.state.rot,
            max_range=self._max_range,
            entity_filter=self.entity_filter,
            include_non_collidable=self._include_non_collidable,
            return_entity_index=True,
        )
        entities = self._world.entities
        pos = self.agent.state.pos
        # Colors of all entities, then the background, of shape (batch_dim, n_entities + 1, 3)
        palette = torch.stack(
            [
                torch.as_tensor(color, dtype=pos.dtype, device=pos.device).expand(
                    self._world.batch_dim, 3
                )
                for color in [e.color for e in entities] + [self.background_color]
            ],
            dim=1,
        )
        entity_index = torch.where(
            entity_index < 0, len(entities), entity_index
        ).unsqueeze(-1)
        colors = torch.gather(palette, 1, entity_index.expand(-1, -1, 3))

        self._last_colors = colors
        self._last_dists = dists
        if self._return_distance:
            return torch.cat([colors, dists.unsqueeze(-1)], dim=-1)
        return colors

    def set_render(self, render: bool):
        self._render = render

    def render(self, env_index: int = 0) -> "List[Geom]":
        if not self._render or self._last_colors is None:
            return []
        from vmas.simulator import rendering

        geoms: List[rendering.Geom] = []
        for angle, dist, color in zip(
            self._angles.unbind(1),
            self._last_dists.unbind(1),
            self._last_colors.unbind(1),
        ):
            if dist[env_index] >= self._max_range:
                # Rays that hit nothing see the background
                continue
            ray = rendering.Line((0, 0), (dist[env_index], 0), width=2)
            xform = rendering.Transform()
            xform.set_translation(*self.agent.state.pos[env_index])
            xform.set_rotation(
                angle[env_index] + self.agent.state.rot.squeeze(-1)[env_index]
            )
            ray.add_attr(xform)
            ray.set_color(*color[env_index], alpha=self.alpha)
            geoms.append(ray)
        return geoms
