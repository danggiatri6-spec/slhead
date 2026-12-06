"""Evaluate Linden avatar_lad skeleton and collision-volume distortions.

This is a deterministic, base-pose evaluator of the Viewer parameter semantics.
It preserves Linden source coordinates and does not perform bind-matrix or
coordinate-system conversion.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping

from .avatar_lad_xml import LindenAvatarDefinition
from .skeleton_xml import LindenSkeletonDefinition, Vector3


@dataclass(frozen=True)
class LindenJointTransform:
    name: str
    scale: Vector3
    position: Vector3


@dataclass(frozen=True)
class LindenCollisionVolumeTransform:
    name: str
    parent_bone: str
    scale: Vector3
    position: Vector3


@dataclass(frozen=True)
class LindenSkeletonEvaluation:
    joints: dict[str, LindenJointTransform]
    collision_volumes: dict[str, LindenCollisionVolumeTransform]

    def __getitem__(self, joint_name: str) -> LindenJointTransform:
        """Backward-compatible shorthand for accessing a joint result by name."""
        return self.joints[joint_name]


def _effective_weight(parameter, values: Mapping[int | str, float], sex: str) -> float:
    raw = values.get(parameter.parameter_id, values.get(parameter.name, parameter.default))
    weight = float(raw)
    if not math.isfinite(weight):
        raise ValueError(f"Parameter {parameter.name!r} is not finite")
    weight = min(parameter.maximum, max(parameter.minimum, weight))
    if parameter.sex not in ("both", sex):
        weight = parameter.default
    return weight


def evaluate_linden_skeleton_parameters(
    definition: LindenAvatarDefinition,
    skeleton: LindenSkeletonDefinition,
    values: Mapping[int | str, float],
    *,
    sex: str = "both",
    mesh_file: str | None = None,
) -> LindenSkeletonEvaluation:
    """Evaluate direct skeleton and volume-morph contributions from base pose.

    For skeleton parameters, bone scale/offset vectors are multiplied by the
    effective parameter weight. A collision volume inherits its immediate
    parent bone's scale deformation, matching LLAvatarJointCollisionVolume's
    inheritScale() behavior. For mesh morph parameters, param_morph volume
    entries independently add scale/position deltas to named collision volumes.

    Driver parameters must be evaluated first; pass their resolved target
    parameter values in the same mapping. This function intentionally computes
    an absolute result from the immutable XML base pose, avoiding accumulated
    floating-point drift from repeated UI slider updates.
    """
    bones = {bone.name: bone for bone in skeleton.bones}
    volumes = {volume.name: volume for volume in skeleton.collision_volumes}
    joint_scale_delta: dict[str, list[float]] = {}
    joint_offset_delta: dict[str, list[float]] = {}
    volume_scale_delta: dict[str, list[float]] = {}
    volume_offset_delta: dict[str, list[float]] = {}

    for parameter in definition.parameters:
        weight = _effective_weight(parameter, values, sex)
        if parameter.kind == "skeleton":
            for delta in parameter.skeleton_bone_deltas:
                if delta.name not in bones:
                    raise ValueError(
                        f"Skeleton parameter {parameter.name!r} references missing bone {delta.name!r}"
                    )
                target = joint_scale_delta.setdefault(delta.name, [0.0, 0.0, 0.0])
                for axis in range(3):
                    target[axis] += delta.scale[axis] * weight
                if delta.offset is not None:
                    target_pos = joint_offset_delta.setdefault(delta.name, [0.0, 0.0, 0.0])
                    for axis in range(3):
                        target_pos[axis] += delta.offset[axis] * weight
        elif parameter.kind == "morph":
            if mesh_file is not None and parameter.mesh_file != mesh_file:
                continue
            for volume_name, scale, position in parameter.volume_morphs:
                if volume_name not in volumes:
                    continue
                if scale is not None:
                    target = volume_scale_delta.setdefault(volume_name, [0.0, 0.0, 0.0])
                    for axis in range(3):
                        target[axis] += scale[axis] * weight
                if position is not None:
                    target_pos = volume_offset_delta.setdefault(volume_name, [0.0, 0.0, 0.0])
                    for axis in range(3):
                        target_pos[axis] += position[axis] * weight

    joints: dict[str, LindenJointTransform] = {}
    for name, bone in bones.items():
        scale = tuple(bone.scale[i] + joint_scale_delta.get(name, [0.0] * 3)[i]
                      for i in range(3))
        position = tuple(bone.position[i] + joint_offset_delta.get(name, [0.0] * 3)[i]
                         for i in range(3))
        joints[name] = LindenJointTransform(name, scale, position)  # type: ignore[arg-type]

    collision_transforms: dict[str, LindenCollisionVolumeTransform] = {}
    for name, volume in volumes.items():
        inherited = [0.0, 0.0, 0.0]
        # Only the immediate parent is consulted: Viewer inheritScale() is
        # false for ordinary joints and true for collision-volume joints.
        parent_delta = joint_scale_delta.get(volume.parent_bone)
        if parent_delta is not None:
            inherited = [volume.scale[i] * parent_delta[i] for i in range(3)]
        scale = tuple(volume.scale[i] + inherited[i] +
                      volume_scale_delta.get(name, [0.0] * 3)[i] for i in range(3))
        position = tuple(volume.position[i] +
                         volume_offset_delta.get(name, [0.0] * 3)[i] for i in range(3))
        collision_transforms[name] = LindenCollisionVolumeTransform(
            name, volume.parent_bone, scale, position  # type: ignore[arg-type]
        )

    return LindenSkeletonEvaluation(joints, collision_transforms)
