"""Build COLLADA bind matrices using the Linden Viewer joint evaluator.

Matrices are generated in Linden avatar source coordinates. The Viewer joint
world transforms, support="base" pivot accumulation, and render-palette offset
convention are applied. Axis conversion and final COLLADA/Viewer differential
validation remain separate requirements.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core.sl.joint_transforms import evaluate_linden_joint_world_transforms
from core.sl.skeleton_xml import LindenSkeletonDefinition


@dataclass(frozen=True)
class ColladaBindJoint:
    name: str
    parent: str | None
    bind_transform: tuple[float, ...]
    inverse_bind_matrix: tuple[float, ...]


@dataclass(frozen=True)
class ColladaBindPose:
    joints: tuple[ColladaBindJoint, ...]
    bind_shape_matrix: tuple[float, ...]
    coordinate_space: str = "linden-avatar-source-space"


def _column_major(matrix: np.ndarray) -> tuple[float, ...]:
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("Bind matrix must be a finite 4x4 matrix")
    return tuple(float(value) for value in matrix.T.reshape(-1))


def build_collada_bind_pose(
    definition: LindenSkeletonDefinition,
    joint_names: tuple[str, ...] | list[str] | None = None,
) -> ColladaBindPose:
    """Create ordered skin palette records with Viewer-adjusted bind matrices.

    Every XML bone remains in the visual-scene hierarchy. joint_names controls
    only the controller palette order. Each world matrix is adjusted by the
    accumulated base-skeleton skin offset before inversion.
    """
    errors = definition.validate()
    if errors:
        raise ValueError("Invalid Linden skeleton: " + "; ".join(errors))
    bones = {bone.name: bone for bone in definition.bones}
    ordered_names = tuple(joint_names) if joint_names is not None else definition.bone_names
    if not ordered_names:
        raise ValueError("COLLADA bind pose requires at least one joint")
    if len(set(ordered_names)) != len(ordered_names):
        raise ValueError("COLLADA joint palette contains duplicate names")
    missing = [name for name in ordered_names if name not in bones]
    if missing:
        raise ValueError("COLLADA joint palette contains unknown Linden bones: " + ", ".join(missing))

    evaluated = evaluate_linden_joint_world_transforms(definition)
    total_offsets: dict[str, np.ndarray] = {}

    def total_offset(name: str) -> np.ndarray:
        if name in total_offsets:
            return total_offsets[name]
        bone = bones[name]
        parent = total_offset(bone.parent) if bone.parent else np.zeros(3, dtype=np.float64)
        own = np.asarray(bone.pivot, dtype=np.float64) if bone.support == "base" else np.zeros(3)
        total_offsets[name] = parent + own
        return total_offsets[name]

    adjusted_world: dict[str, np.ndarray] = {}
    for bone in definition.bones:
        world = np.asarray(evaluated[bone.name].world_matrix, dtype=np.float64)
        offset = np.eye(4, dtype=np.float64)
        offset[:3, 3] = -total_offset(bone.name)
        adjusted_world[bone.name] = world @ offset

    records = []
    for name in ordered_names:
        bone = bones[name]
        world = adjusted_world[name]
        try:
            inverse_bind = np.linalg.inv(world)
            local_bind = (
                np.linalg.inv(adjusted_world[bone.parent]) @ world
                if bone.parent is not None else world
            )
        except np.linalg.LinAlgError as exc:
            raise ValueError(f"Cannot invert bind transform for joint {name!r}") from exc
        records.append(ColladaBindJoint(
            name=name,
            parent=bone.parent,
            bind_transform=_column_major(local_bind),
            inverse_bind_matrix=_column_major(inverse_bind),
        ))

    return ColladaBindPose(
        joints=tuple(records),
        bind_shape_matrix=_column_major(np.eye(4, dtype=np.float64)),
    )
