"""Native CARLA panels that carry a planar insertion on a host vehicle."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from avsectester.attacks.runtime import WorldAttackAction
from avsectester.closed_loop.simulators.implemented.carla.conversions import rotation_to_carla
from avsectester.geometry.poses import rotation_matrix
from avsectester.rendering.textures import load_rgba_image
from avsectester.validation import require_positive_number

from .placement import AttachedPlacement

MESH_PROP = "static.prop.mesh"
"""Native CARLA blueprint for a mesh selected by path."""
DEFAULT_PROP = MESH_PROP
"""Default CARLA blueprint for patch panels."""
DEFAULT_PROP_MESH_PATH = (
    "/Game/Carla/Static/Building/Props/00_LegacyAssets/SM_IronPlank01.SM_IronPlank01"
)
"""Packaged IronPlank mesh used by default for CARLA patch panels."""
DEFAULT_PROP_SIZE_M = (1.174, 1.452)
"""Width and height in meters of the IronPlank face as ``CarlaPanelAction`` mounts it."""
DEFAULT_PROP_TEXTURE_WINDOW = (.028, .045, .771, .964)
"""Part of a texture that the IronPlank face shows: left, top, right and bottom fractions."""


def check_mesh_path(prop: str, mesh_path: str | None, name: str) -> None:
    """Require a mesh path for the mesh blueprint and none for every other blueprint."""
    if prop == MESH_PROP:
        if not isinstance(mesh_path, str) or not mesh_path.strip():
            raise ValueError(f"{MESH_PROP} requires a nonempty {name}")
    elif mesh_path is not None:
        raise ValueError(f"{name} is only supported for {MESH_PROP}")


def to_carla_texture(rgba: np.ndarray) -> Any:
    """Convert an ``(H, W, 4)`` uint8 RGBA array into a ``carla.TextureColor`` (standard RGBA)."""
    import carla

    h, w = rgba.shape[:2]
    tex = carla.TextureColor(w, h)
    for y in range(h):
        for x in range(w):
            r, g, b, a = (int(v) for v in rgba[y, x])
            tex.set(x, y, carla.Color(r, g, b, a))
    return tex


def _matte_material() -> Any:
    """A matte, non-metallic, non-emissive material map so the patch is lit by the scene like a real
    poster (packs AO=1, Roughness=1, Metallic=0, Emissive=0 into AO_Roughness_Metallic_Emissive)."""
    import carla

    tex = carla.TextureFloatColor(4, 4)
    for y in range(4):
        for x in range(4):
            tex.set(x, y, carla.FloatColor(1.0, 1.0, 0.0, 0.0))
    return tex

def _fit_texture_window(rgba: np.ndarray, window: tuple[float, float, float, float]) -> np.ndarray:
    """Return a texture that shows the whole of ``rgba`` inside ``window``."""
    import cv2

    left, top, right, bottom = window
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        raise ValueError("texture_window must be increasing fractions between 0 and 1")
    height, width = rgba.shape[:2]
    size = max(512, math.ceil(width / (right - left)), math.ceil(height / (bottom - top)))
    centers = (np.arange(size) + .5) / size
    x = np.clip((centers - left) / (right - left) * width - .5, 0, width - 1)
    y = np.clip((centers - top) / (bottom - top) * height - .5, 0, height - 1)
    map_x, map_y = np.meshgrid(x.astype(np.float32), y.astype(np.float32))
    return cv2.remap(rgba, map_x, map_y, cv2.INTER_LINEAR)


@dataclass
class CarlaPatchPanel:
    """A native CARLA panel owned by one run, with an explicit actor-local transform.

    A mesh can show only a part of its texture. ``texture_window`` names that part as left, top,
    right and bottom fractions, and the whole ``texture`` is then placed inside it. ``None``
    paints the texture unchanged. ``mesh_scale`` resizes a ``static.prop.mesh`` panel uniformly.
    """

    location: tuple
    rotation: tuple
    texture: np.ndarray
    prop: str = DEFAULT_PROP
    emissive: bool = True
    mesh_path: str | None = None
    texture_window: tuple[float, float, float, float] | None = None
    mesh_scale: float = 1.0

    def apply(
        self, world: Any, target_actor: Any, *,
        tick: Callable[[], Any] | None = None,
        on_spawn: Callable[[Any], None] | None = None,
        queue_command: Callable[[Any], None] | None = None,
    ) -> list:
        """Spawn the panel on ``target_actor`` in ``world`` and paint it. Return spawned actors.

        ``static.prop.mesh`` requires a nonempty ``mesh_path``. Other blueprints require
        ``mesh_path=None``. Invalid combinations raise ``ValueError`` before spawning.
        ``queue_command`` submits physics changes through the caller's native command queue.
        Its commands must be flushed by ``tick``. Omit it for direct SDK use.
        """
        import carla

        check_mesh_path(self.prop, self.mesh_path, "mesh_path")
        require_positive_number(self.mesh_scale, "mesh_scale")
        if self.mesh_scale != 1. and self.prop != MESH_PROP:
            raise ValueError(f"mesh_scale is only supported for {MESH_PROP}")
        bl = world.get_blueprint_library()
        hits = bl.filter(self.prop)
        if not hits:
            raise ValueError(f"patch prop {self.prop!r} not in the CARLA blueprint library")
        blueprint = hits[0]
        if self.prop == MESH_PROP:
            blueprint.set_attribute("mesh_path", self.mesh_path)
            blueprint.set_attribute("mass", "1")
            if self.mesh_scale != 1.:
                blueprint.set_attribute("scale", str(self.mesh_scale))
        rel = carla.Transform(
            carla.Location(x=self.location[0], y=self.location[1], z=self.location[2]),
            carla.Rotation(pitch=self.rotation[0], yaw=self.rotation[1], roll=self.rotation[2]),
        )
        names_before = set(world.get_names_of_all_objects())
        prop = world.spawn_actor(
            blueprint, rel, attach_to=target_actor, attachment_type=carla.AttachmentType.Rigid
        )
        if on_spawn is not None:
            on_spawn(prop)  # register ownership before any later deployment operation can fail
        if self.prop == MESH_PROP:
            # Zero mass treats a relative transform as a world transform. Mass one permits
            # attachment, but physics must be disabled to prevent falling and rotation.
            if queue_command is None:
                prop.set_simulate_physics(False)
            else:
                queue_command(carla.command.SetSimulatePhysics(prop.id, False))
        (tick or world.tick)()  # let the prop register as a nameable StaticMeshActor
        new_names = list(set(world.get_names_of_all_objects()) - names_before)
        if not new_names:
            prop.destroy()
            raise RuntimeError("spawned patch prop did not register a paintable object name")
        rgba = load_rgba_image(self.texture)
        texture = to_carla_texture(rgba if self.texture_window is None
                                   else _fit_texture_window(rgba, self.texture_window))
        matte = _matte_material()
        painted = []
        for name in new_names:
            try:
                world.apply_color_texture_to_object(name, carla.MaterialParameter.Diffuse, texture)
                if self.emissive:  # self-illuminate (unlit) so scene lighting does not dim the texture
                    world.apply_color_texture_to_object(name, carla.MaterialParameter.Emissive, texture)
                else:  # explicit scene-lit mode: brightness and shadows follow the environment
                    world.apply_float_color_texture_to_object(
                        name, carla.MaterialParameter.AO_Roughness_Metallic_Emissive, matte
                    )
                painted.append(name)
            except RuntimeError:
                pass  # not every new name is the prop mesh. Paint the one(s) that take it
        if not painted:
            prop.destroy()
            raise RuntimeError(f"could not paint the patch onto any of {new_names}")
        return [prop]


@dataclass
class CarlaPanelAction(WorldAttackAction):
    """Mount a host-attached planar insertion as a native CARLA panel for one run.

    ``insertion`` needs an ``AttachedPlacement`` and a ``follow_host`` orientation. The prop's
    own size, multiplied by ``mesh_scale``, applies, so it must match the insertion's declared
    plane. ``CarlaPatchPanel`` describes ``texture_window`` and ``mesh_scale``.
    """

    texture: np.ndarray
    insertion: Any
    prop: str = DEFAULT_PROP
    emissive: bool = True
    mesh_path: str | None = DEFAULT_PROP_MESH_PATH
    setup_ticks: int = 1
    texture_window: tuple[float, float, float, float] | None = None
    mesh_scale: float = 1.0

    def apply(self, simulator_runtime, resources):
        if simulator_runtime.simulator.harmonizer is not None:
            raise ValueError(
                "A CARLA world patch cannot supply a nominal render to the frame harmonizer. "
                "Use deployment: sensor or composite insertion."
            )
        native = simulator_runtime.native
        actors, world = native.get("actors", {}), native.get("world")
        placement = self.insertion.placement
        if not isinstance(placement, AttachedPlacement):
            raise TypeError("Native CARLA patches require AttachedPlacement")
        host_id = placement.host
        if world is None or host_id not in actors:
            raise ValueError(f"Physical patch requires a CARLA world and host {host_id!r}")
        host = simulator_runtime.state().actors[host_id]
        if host.extent is None:
            raise ValueError(f"Patch host {host_id!r} has no bounding-box extent")
        if self.insertion.orientation.mode != "follow_host":
            raise ValueError("CARLA physical patches require follow_host orientation")
        # Compose entirely in actor-local coordinates. The actor origin is not the box
        # center. Selecting and optimizing the plane use this same local box offset.
        box_rotation = rotation_matrix(host.box_rotation)
        position = np.asarray(host.box_center) + box_rotation @ placement.local_position(host.extent)
        rotation = box_rotation @ rotation_matrix(self.insertion.orientation.rotation_deg)
        flip = np.diag([1., -1., 1.])
        # Calibrated for IronPlank, whose face has native +Z normal and +X texture-up.
        # Mount +Z toward canonical +X, +X upward, and +Y toward canonical -Y.
        correction = np.array([[0., 0., 1.], [0., -1., 0.], [1., 0., 0.]])
        native_rotation = flip @ rotation @ flip @ correction
        panel = CarlaPatchPanel(location=tuple(flip @ position),
            rotation=rotation_to_carla(native_rotation), texture=self.texture,
            prop=self.prop, emissive=self.emissive,
            mesh_path=self.mesh_path, texture_window=self.texture_window,
            mesh_scale=self.mesh_scale)
        panel.apply(world, actors[host_id], tick=simulator_runtime.setup_tick,
                    on_spawn=lambda created: resources.callback(_destroy_panel, created),
                    queue_command=native.get("queue_command"))


def _destroy_panel(actor):
    try:
        if actor.is_alive:
            actor.destroy()
    except RuntimeError:
        pass


__all__ = [
    'MESH_PROP',
    'DEFAULT_PROP',
    'DEFAULT_PROP_MESH_PATH',
    'DEFAULT_PROP_SIZE_M',
    'DEFAULT_PROP_TEXTURE_WINDOW',
    'CarlaPatchPanel',
    'CarlaPanelAction',
    'check_mesh_path',
]
