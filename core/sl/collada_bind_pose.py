"""Build a COLLADA bind-pose palette from the native Linden skeleton.

This is a source-space baseline, not yet a claim of Second Life Viewer upload
compatibility. Viewer skin-offset/pivot and axis-conversion semantics must be
calibrated against an authoritative Viewer-produced asset before final export.
"""
from __future__ import annotations

from dataclasses import dataclass

from core.sl.rest_transforms import (
    Matrix4,
    build_rest_transforms,
    collada_matrix_values,
    local_transform,
)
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


def build_collada_bind_pose(
    definition: LindenSkeletonDefinition,
    joint_names: tuple[str, ...] | list[str] | None = None,
) -> ColladaBindPose:
    """Create ordered joint records with local bind and inverse world matrices.

    The visual-scene hierarchy retains all source skeleton joints, even when
    joint_names requests only the controller palette subset. Palette order
    follows joint_names exactly; hierarchy order follows the XML.
    """
    transforms = build_rest_transforms(definition)
    bones = {bone.name: bone for bone in definition.bones}
    ordered_names = tuple(joint_names) if joint_names is not None else definition.bone_names
    if not ordered_names:
        raise ValueError("COLLADA bind pose requires at least one joint")
    if len(set(ordered_names)) != len(ordered_names):
        raise ValueError("COLLADA joint palette contains duplicate names")
    missing = [name for name in ordered_names if name not in bones]
    if missing:
        raise ValueError("COLLADA joint palette contains unknown Linden bones: " + ", ".join(missing))

    records = []
    for name in ordered_names:
        bone = bones[name]
        local: Matrix4 = local_transform(
            bone.position, bone.rotation_degrees, bone.scale,
        )
        records.append(ColladaBindJoint(
            name=name,
            parent=bone.parent,
            bind_transform=collada_matrix_values(local),
            inverse_bind_matrix=collada_matrix_values(transforms.bone_inverse[name]),
        ))

    identity = (
        (1.0, 0.0, 0.0, 0.0),
        (0.0, 1.0, 0.0, 0.0),
        (0.0, 0.0, 1.0, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    )
    return ColladaBindPose(
        joints=tuple(records),
        bind_shape_matrix=collada_matrix_values(identity),
    )
