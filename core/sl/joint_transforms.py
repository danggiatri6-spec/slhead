"""Second Life LLJoint-compatible skeleton world transforms.

Follows the pinned Viewer xform.cpp:
- child world position = parent world position + rotate(parent world rotation,
  parent local scale * child local position), because LLJoint::init enables
  scaleChildOffset;
- child world rotation = child local rotation * parent world rotation;
- world matrix uses this joint's local scale, world rotation and world position.
Parent scale is NOT accumulated into child joint matrices.

avatar_skeleton.xml pivot is exposed separately as skin_offset; it is not
silently added to the joint's local position.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping

import numpy as np

from .skeleton_xml import LindenSkeletonDefinition, Vector3


class LindenJointTransformError(ValueError):
    """Invalid input while constructing Linden joint transforms."""


@dataclass(frozen=True)
class LindenJointWorldTransform:
    name: str
    world_position: Vector3
    world_rotation_xyzw: tuple[float, float, float, float]
    local_scale: Vector3
    world_matrix: tuple[tuple[float, float, float, float], ...]
    skin_offset: Vector3


def _qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array((
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ), dtype=np.float64)


def _euler_xyz_quaternion(degrees: Vector3) -> np.ndarray:
    """Convert Linden XYZ Euler degrees using the Viewer mayaQ(..., XYZ) order."""
    half = np.radians(np.asarray(degrees, dtype=np.float64)) * 0.5
    sx, sy, sz = np.sin(half)
    cx, cy, cz = np.cos(half)
    qx = np.array((sx, 0.0, 0.0, cx))
    qy = np.array((0.0, sy, 0.0, cy))
    qz = np.array((0.0, 0.0, sz, cz))
    q = _qmul(_qmul(qx, qy), qz)
    norm = float(np.linalg.norm(q))
    if not math.isfinite(norm) or norm <= 1e-15:
        raise LindenJointTransformError("invalid Euler rotation")
    return q / norm


def _rotate(q: np.ndarray, vector: np.ndarray) -> np.ndarray:
    pure = np.array((vector[0], vector[1], vector[2], 0.0), dtype=np.float64)
    conjugate = np.array((-q[0], -q[1], -q[2], q[3]), dtype=np.float64)
    return _qmul(_qmul(q, pure), conjugate)[:3]


def _rotation_matrix(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q
    return np.array((
        (1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)),
        (2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)),
        (2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)),
    ), dtype=np.float64)


def evaluate_linden_joint_world_transforms(
    skeleton: LindenSkeletonDefinition,
    local_transforms: Mapping[str, object] | None = None,
) -> dict[str, LindenJointWorldTransform]:
    """Build LLJoint world transforms in Linden source coordinates.

    local_transforms may contain evaluator objects with position and scale
    attributes (for example LindenJointTransform). Unspecified bones use
    avatar_skeleton.xml values. This function does not guess axis conversion,
    mesh bind-space offsets, animation poses, or collision-volume rendering.
    """
    overrides = local_transforms or {}
    bones = {bone.name: bone for bone in skeleton.bones}
    if len(bones) != len(skeleton.bones):
        raise LindenJointTransformError("duplicate bone names")

    children: dict[str | None, list[str]] = {}
    for bone in skeleton.bones:
        if bone.parent is not None and bone.parent not in bones:
            raise LindenJointTransformError(
                f"{bone.name}: missing parent bone {bone.parent!r}"
            )
        children.setdefault(bone.parent, []).append(bone.name)

    result: dict[str, LindenJointWorldTransform] = {}
    visiting: set[str] = set()

    def visit(name: str) -> None:
        if name in result:
            return
        if name in visiting:
            raise LindenJointTransformError("cycle in skeleton hierarchy")
        visiting.add(name)
        bone = bones[name]
        override = overrides.get(name)
        local_position = np.asarray(
            getattr(override, "position", bone.position), dtype=np.float64
        )
        local_scale = np.asarray(
            getattr(override, "scale", bone.scale), dtype=np.float64
        )
        local_rotation = _euler_xyz_quaternion(bone.rotation_degrees)
        if local_position.shape != (3,) or local_scale.shape != (3,):
            raise LindenJointTransformError(f"{name}: position/scale must be 3-vectors")
        if not np.isfinite(local_position).all() or not np.isfinite(local_scale).all():
            raise LindenJointTransformError(f"{name}: non-finite local transform")

        if bone.parent is None:
            world_position = local_position
            world_rotation = local_rotation
        else:
            visit(bone.parent)
            parent = result[bone.parent]
            parent_q = np.asarray(parent.world_rotation_xyzw, dtype=np.float64)
            parent_scale = np.asarray(parent.local_scale, dtype=np.float64)
            world_position = (
                np.asarray(parent.world_position, dtype=np.float64)
                + _rotate(parent_q, parent_scale * local_position)
            )
            world_rotation = _qmul(local_rotation, parent_q)
            world_rotation /= np.linalg.norm(world_rotation)

        matrix = np.eye(4, dtype=np.float64)
        matrix[:3, :3] = _rotation_matrix(world_rotation) @ np.diag(local_scale)
        matrix[:3, 3] = world_position
        if not np.isfinite(matrix).all():
            raise LindenJointTransformError(f"{name}: non-finite world matrix")

        result[name] = LindenJointWorldTransform(
            name=name,
            world_position=tuple(float(v) for v in world_position),
            world_rotation_xyzw=tuple(float(v) for v in world_rotation),
            local_scale=tuple(float(v) for v in local_scale),
            world_matrix=tuple(tuple(float(v) for v in row) for row in matrix),
            skin_offset=bone.pivot,
        )
        visiting.remove(name)
        for child_name in children.get(name, []):
            visit(child_name)

    for root in children.get(None, []):
        visit(root)
    if len(result) != len(bones):
        unresolved = sorted(set(bones) - set(result))
        raise LindenJointTransformError(
            "unreachable or cyclic bones: " + ", ".join(unresolved)
        )
    return result


@dataclass(frozen=True)
class LindenCollisionVolumeWorldTransform:
    name: str
    parent_bone: str
    world_position: Vector3
    world_rotation_xyzw: tuple[float, float, float, float]
    local_scale: Vector3
    world_matrix: tuple[tuple[float, float, float, float], ...]


def evaluate_linden_collision_volume_world_transforms(
    skeleton: LindenSkeletonDefinition,
    joint_world_transforms: Mapping[str, LindenJointWorldTransform],
    volume_local_transforms: Mapping[str, object] | None = None,
) -> dict[str, LindenCollisionVolumeWorldTransform]:
    """Compose collision-volume child transforms using LLJoint hierarchy rules.

    Collision volumes are actual children of their owning bone in the Viewer
    hierarchy. Their local offset is scaled by the parent's local scale and
    rotated by its world rotation; their world rotation is local * parent.
    Their own local scale is used in the resulting matrix. Skeletal
    inheritScale distortion has already been resolved by the appearance
    evaluator and is supplied through volume_local_transforms.
    """
    overrides = volume_local_transforms or {}
    result: dict[str, LindenCollisionVolumeWorldTransform] = {}
    for volume in skeleton.collision_volumes:
        parent = joint_world_transforms.get(volume.parent_bone)
        if parent is None:
            raise LindenJointTransformError(
                f"{volume.name}: missing parent world transform {volume.parent_bone!r}"
            )
        override = overrides.get(volume.name)
        local_position = np.asarray(
            getattr(override, "position", volume.position), dtype=np.float64
        )
        local_scale = np.asarray(
            getattr(override, "scale", volume.scale), dtype=np.float64
        )
        if (local_position.shape != (3,) or local_scale.shape != (3,)
                or not np.isfinite(local_position).all()
                or not np.isfinite(local_scale).all()):
            raise LindenJointTransformError(
                f"{volume.name}: invalid collision-volume position or scale"
            )
        local_rotation = _euler_xyz_quaternion(volume.rotation_degrees)
        parent_rotation = np.asarray(parent.world_rotation_xyzw, dtype=np.float64)
        parent_scale = np.asarray(parent.local_scale, dtype=np.float64)
        world_position = (
            np.asarray(parent.world_position, dtype=np.float64)
            + _rotate(parent_rotation, parent_scale * local_position)
        )
        world_rotation = _qmul(local_rotation, parent_rotation)
        world_rotation /= np.linalg.norm(world_rotation)
        matrix = np.eye(4, dtype=np.float64)
        matrix[:3, :3] = _rotation_matrix(world_rotation) @ np.diag(local_scale)
        matrix[:3, 3] = world_position
        if not np.isfinite(matrix).all():
            raise LindenJointTransformError(
                f"{volume.name}: non-finite collision-volume world matrix"
            )
        result[volume.name] = LindenCollisionVolumeWorldTransform(
            name=volume.name,
            parent_bone=volume.parent_bone,
            world_position=tuple(float(v) for v in world_position),
            world_rotation_xyzw=tuple(float(v) for v in world_rotation),
            local_scale=tuple(float(v) for v in local_scale),
            world_matrix=tuple(tuple(float(v) for v in row) for row in matrix),
        )
    return result
