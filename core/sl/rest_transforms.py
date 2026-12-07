"""Linden avatar rest-pose transforms.

The Viewer initializes avatar joints from avatar_skeleton.xml using pos, rot
(Maya XYZ Euler degrees), and scale. Collision volumes are child joints of
their owning bone and use the same transform fields. This module exposes those
rest transforms and their inverses without guessing Blender bone axes.

Important: a joint's XML pivot is installed separately as the skin offset
(LLJoint::setSkinOffset); it is NOT substituted for the joint's local position.
The COLLADA exporter must still validate its bind-shape/pivot convention against
a Viewer-produced reference asset before claiming upload compatibility.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

from .skeleton_xml import LindenSkeletonDefinition

Matrix4 = tuple[tuple[float, float, float, float], ...]


def _identity() -> Matrix4:
    return ((1.0, 0.0, 0.0, 0.0),
            (0.0, 1.0, 0.0, 0.0),
            (0.0, 0.0, 1.0, 0.0),
            (0.0, 0.0, 0.0, 1.0))


def multiply(a: Matrix4, b: Matrix4) -> Matrix4:
    return tuple(tuple(sum(a[r][k] * b[k][c] for k in range(4))
                       for c in range(4)) for r in range(4))


def inverse(matrix: Matrix4) -> Matrix4:
    """Invert a 4x4 matrix with pivoted Gauss-Jordan elimination."""
    rows = [list(matrix[r]) + [1.0 if r == c else 0.0 for c in range(4)]
            for r in range(4)]
    for col in range(4):
        pivot = max(range(col, 4), key=lambda row: abs(rows[row][col]))
        if abs(rows[pivot][col]) < 1e-12:
            raise ValueError("Cannot invert singular joint transform")
        rows[col], rows[pivot] = rows[pivot], rows[col]
        divisor = rows[col][col]
        rows[col] = [value / divisor for value in rows[col]]
        for row in range(4):
            if row == col:
                continue
            factor = rows[row][col]
            rows[row] = [rows[row][i] - factor * rows[col][i] for i in range(8)]
    return tuple(tuple(rows[r][c] for c in range(4, 8)) for r in range(4))


def local_transform(position: Iterable[float], rotation_degrees: Iterable[float],
                    scale: Iterable[float]) -> Matrix4:
    """Build T * Rx * Ry * Rz * S from Viewer mayaQ(..., LLQuaternion::XYZ)."""
    x, y, z = (math.radians(float(v)) for v in rotation_degrees)
    sx, sy, sz = (float(v) for v in scale)
    px, py, pz = (float(v) for v in position)
    if not all(math.isfinite(v) for v in (x, y, z, sx, sy, sz, px, py, pz)):
        raise ValueError("Joint transform contains NaN or infinity")
    if min(abs(sx), abs(sy), abs(sz)) < 1e-12:
        raise ValueError("Joint scale must be non-zero")
    cx, cy, cz = math.cos(x), math.cos(y), math.cos(z)
    nx, ny, nz = math.sin(x), math.sin(y), math.sin(z)
    rx: Matrix4 = ((1,0,0,0),(0,cx,-nx,0),(0,nx,cx,0),(0,0,0,1))
    ry: Matrix4 = ((cy,0,ny,0),(0,1,0,0),(-ny,0,cy,0),(0,0,0,1))
    rz: Matrix4 = ((cz,-nz,0,0),(nz,cz,0,0),(0,0,1,0),(0,0,0,1))
    scale_m: Matrix4 = ((sx,0,0,0),(0,sy,0,0),(0,0,sz,0),(0,0,0,1))
    translate: Matrix4 = ((1,0,0,px),(0,1,0,py),(0,0,1,pz),(0,0,0,1))
    return multiply(multiply(multiply(multiply(translate, rx), ry), rz), scale_m)


@dataclass(frozen=True)
class RestTransformSet:
    bone_world: dict[str, Matrix4]
    bone_inverse: dict[str, Matrix4]
    collision_world: dict[str, Matrix4]
    collision_inverse: dict[str, Matrix4]
    bone_skin_offsets: dict[str, tuple[float, float, float]]
    bone_total_skin_offsets: dict[str, tuple[float, float, float]]


def build_rest_transforms(definition: LindenSkeletonDefinition) -> RestTransformSet:
    """Resolve every bone and collision volume into avatar-root space."""
    errors = definition.validate()
    if errors:
        raise ValueError("Invalid Linden skeleton: " + "; ".join(errors))
    bones = {bone.name: bone for bone in definition.bones}
    world: dict[str, Matrix4] = {}

    def resolve(name: str) -> Matrix4:
        if name in world:
            return world[name]
        bone = bones[name]
        parent_world = resolve(bone.parent) if bone.parent else _identity()
        world[name] = multiply(parent_world, local_transform(
            bone.position, bone.rotation_degrees, bone.scale))
        return world[name]

    for bone in definition.bones:
        resolve(bone.name)

    # LLJoint stores each XML pivot as a skin offset, separately from its
    # local position. totalSkinOffset() accumulates only support="base"
    # offsets on the path from the joint to the root; extended joints do not
    # contribute their own pivot.
    skin_offsets = {bone.name: tuple(float(v) for v in bone.pivot)
                    for bone in definition.bones}
    total_skin_offsets: dict[str, tuple[float, float, float]] = {}

    def resolve_skin_offset(name: str) -> tuple[float, float, float]:
        if name in total_skin_offsets:
            return total_skin_offsets[name]
        bone = bones[name]
        parent_offset = resolve_skin_offset(bone.parent) if bone.parent else (0.0, 0.0, 0.0)
        own_offset = skin_offsets[name] if bone.support == "base" else (0.0, 0.0, 0.0)
        total_skin_offsets[name] = tuple(parent_offset[i] + own_offset[i] for i in range(3))
        return total_skin_offsets[name]

    for bone in definition.bones:
        resolve_skin_offset(bone.name)

    collision_world: dict[str, Matrix4] = {}
    for volume in definition.collision_volumes:
        collision_world[volume.name] = multiply(
            world[volume.parent_bone],
            local_transform(volume.position, volume.rotation_degrees, volume.scale))
    return RestTransformSet(
        bone_world=world,
        bone_inverse={name: inverse(matrix) for name, matrix in world.items()},
        collision_world=collision_world,
        collision_inverse={name: inverse(matrix) for name, matrix in collision_world.items()},
        bone_skin_offsets=skin_offsets,
        bone_total_skin_offsets=total_skin_offsets,
    )


def collada_matrix_values(matrix: Matrix4) -> tuple[float, ...]:
    """Serialize a row-indexed matrix as COLLADA's column-major 16-value form."""
    return tuple(float(matrix[row][column])
                 for column in range(4) for row in range(4))
