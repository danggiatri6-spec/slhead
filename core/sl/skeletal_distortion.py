"""Evaluate Linden avatar_lad param_skeleton bone distortions.

The evaluator follows LLPolySkeletalDistortion's additive scale/position
updates while keeping the source coordinate frame. It returns local transforms;
it does not invent matrix or axis conversions.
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


def evaluate_linden_skeleton_parameters(
    definition: LindenAvatarDefinition,
    skeleton: LindenSkeletonDefinition,
    values: Mapping[int | str, float],
    *,
    sex: str = "both",
) -> dict[str, LindenJointTransform]:
    """Return skeleton-local scale/position after all direct skeleton params.

    Values may be keyed by parameter ID or name. Missing values use XML
    defaults; supplied values are clamped. Driver parameters should be
    evaluated first and their resulting target values merged into values.
    A parameter's sex filter is respected. Bone scale/offset vectors are
    multiplied by the effective parameter weight exactly as Viewer data
    specifies. Base transforms come from avatar_skeleton.xml.
    """
    bones = {bone.name: bone for bone in skeleton.bones}
    scale_delta: dict[str, list[float]] = {}
    offset_delta: dict[str, list[float]] = {}

    for parameter in definition.parameters:
        if parameter.kind != "skeleton" or not parameter.skeleton_bone_deltas:
            continue
        raw = values.get(parameter.parameter_id, values.get(parameter.name, parameter.default))
        weight = float(raw)
        if not math.isfinite(weight):
            raise ValueError(f"Skeleton parameter {parameter.name!r} is not finite")
        weight = min(parameter.maximum, max(parameter.minimum, weight))
        if parameter.sex not in ("both", sex):
            weight = parameter.default
        for delta in parameter.skeleton_bone_deltas:
            if delta.name not in bones:
                raise ValueError(
                    f"Skeleton parameter {parameter.name!r} references missing bone {delta.name!r}"
                )
            target_scale = scale_delta.setdefault(delta.name, [0.0, 0.0, 0.0])
            for axis in range(3):
                target_scale[axis] += delta.scale[axis] * weight
            if delta.offset is not None:
                target_offset = offset_delta.setdefault(delta.name, [0.0, 0.0, 0.0])
                for axis in range(3):
                    target_offset[axis] += delta.offset[axis] * weight

    result: dict[str, LindenJointTransform] = {}
    for name, bone in bones.items():
        scale = tuple(bone.scale[i] + scale_delta.get(name, [0.0] * 3)[i]
                      for i in range(3))
        position = tuple(bone.position[i] + offset_delta.get(name, [0.0] * 3)[i]
                          for i in range(3))
        result[name] = LindenJointTransform(name, scale, position)  # type: ignore[arg-type]
    return result
