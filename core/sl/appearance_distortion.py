"""Evaluate Linden skeletal and collision-volume appearance distortions.

XML scale/offset values are deltas multiplied by the effective parameter weight
and added to the current joint/collision-volume transform. They are not
multiplicative scale factors. Coordinate conversion and inherited child-joint
policy remain caller responsibilities because they depend on avatar runtime.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping

from .avatar_lad_xml import LindenAvatarDefinition, LindenVisualParameter, Vector3

_ZERO: Vector3 = (0.0, 0.0, 0.0)


def _add_scaled(a: Vector3, b: Vector3, weight: float) -> Vector3:
    return (a[0] + b[0] * weight, a[1] + b[1] * weight, a[2] + b[2] * weight)


def _finite_weight(value: float, parameter: LindenVisualParameter) -> float:
    weight = float(value)
    if not math.isfinite(weight):
        raise ValueError(f"Parameter {parameter.name!r} has a non-finite weight")
    return min(parameter.maximum, max(parameter.minimum, weight))


def _parameter_weight(parameter: LindenVisualParameter,
                      values: Mapping[int | str, float]) -> float:
    raw = values.get(parameter.parameter_id, values.get(parameter.name, parameter.default))
    return _finite_weight(raw, parameter)


@dataclass(frozen=True)
class LindenJointTransform:
    scale: Vector3
    position: Vector3


@dataclass(frozen=True)
class LindenCollisionVolumeTransform:
    scale: Vector3
    position: Vector3


def evaluate_linden_skeleton_distortions(
    definition: LindenAvatarDefinition,
    values: Mapping[int | str, float],
    *,
    base_scales: Mapping[str, Vector3] | None = None,
    base_positions: Mapping[str, Vector3] | None = None,
    sex: str = "both",
) -> dict[str, LindenJointTransform]:
    """Return absolute joint local transforms after additive SL distortions.

    Values may be keyed by parameter ID or name. Missing values use avatar_lad
    defaults. Unknown target bones are preserved by name for caller validation.
    """
    base_scales = base_scales or {}
    base_positions = base_positions or {}
    deltas: dict[str, tuple[Vector3, Vector3]] = {}
    for parameter in definition.parameters:
        if parameter.kind != "skeleton":
            continue
        if sex != "both" and parameter.sex not in ("both", sex):
            continue
        weight = _parameter_weight(parameter, values)
        for bone in parameter.skeleton_bone_deltas:
            old_scale, old_pos = deltas.get(bone.name, (_ZERO, _ZERO))
            deltas[bone.name] = (
                _add_scaled(old_scale, bone.scale, weight),
                _add_scaled(old_pos, bone.offset or _ZERO, weight),
            )

    result: dict[str, LindenJointTransform] = {}
    for name, (scale_delta, offset_delta) in deltas.items():
        result[name] = LindenJointTransform(
            _add_scaled(base_scales.get(name, (1.0, 1.0, 1.0)), scale_delta, 1.0),
            _add_scaled(base_positions.get(name, _ZERO), offset_delta, 1.0),
        )
    return result


def evaluate_linden_volume_morphs(
    definition: LindenAvatarDefinition,
    values: Mapping[int | str, float],
    *,
    base_scales: Mapping[str, Vector3] | None = None,
    base_positions: Mapping[str, Vector3] | None = None,
    mesh_file: str | None = None,
) -> dict[str, LindenCollisionVolumeTransform]:
    """Evaluate volume_morph scale/pos deltas against named collision volumes."""
    base_scales = base_scales or {}
    base_positions = base_positions or {}
    deltas: dict[str, tuple[Vector3, Vector3]] = {}
    for parameter in definition.parameters:
        if parameter.kind != "morph" or (mesh_file is not None and parameter.mesh_file != mesh_file):
            continue
        weight = _parameter_weight(parameter, values)
        for name, scale, position in parameter.volume_morphs:
            old_scale, old_pos = deltas.get(name, (_ZERO, _ZERO))
            deltas[name] = (
                _add_scaled(old_scale, scale or _ZERO, weight),
                _add_scaled(old_pos, position or _ZERO, weight),
            )
    return {
        name: LindenCollisionVolumeTransform(
            _add_scaled(base_scales.get(name, (1.0, 1.0, 1.0)), scale_delta, 1.0),
            _add_scaled(base_positions.get(name, _ZERO), pos_delta, 1.0),
        )
        for name, (scale_delta, pos_delta) in deltas.items()
    }


@dataclass(frozen=True)
class LindenAppearanceDistortions:
    effective_parameter_values: dict[int | str, float]
    joints: dict[str, LindenJointTransform]
    collision_volumes: dict[str, LindenCollisionVolumeTransform]


def resolve_linden_effective_parameter_values(
    definition: LindenAvatarDefinition,
    values: Mapping[int | str, float],
) -> dict[int | str, float]:
    """Resolve driver outputs into their target visual-parameter IDs and names."""
    from .driver import evaluate_linden_driver

    effective: dict[int | str, float] = dict(values)
    for driver in definition.parameters:
        if driver.kind != "driver":
            continue
        driver_value = _parameter_weight(driver, values)
        # Official avatar_lad drivers may reference optional parameters that
        # are not present in this loaded definition (for example wearable-only
        # targets). The Viewer can only drive parameters that were registered;
        # preserve strict validation in the public driver evaluator, but skip
        # unavailable targets while resolving the active definition.
        for driven in evaluate_linden_driver(
            definition, driver, driver_value, ignore_missing_targets=True,
        ):
            effective[driven.target.parameter_id] = driven.value
            effective[driven.target.name] = driven.value
    return effective


def evaluate_linden_appearance_distortions(
    definition: LindenAvatarDefinition,
    values: Mapping[int | str, float],
    *,
    base_joint_scales: Mapping[str, Vector3] | None = None,
    base_joint_positions: Mapping[str, Vector3] | None = None,
    base_volume_scales: Mapping[str, Vector3] | None = None,
    base_volume_positions: Mapping[str, Vector3] | None = None,
    mesh_file: str | None = None,
    sex: str = "both",
    skeleton=None,
) -> LindenAppearanceDistortions:
    """Evaluate driver, skeletal and collision-volume effects in one pass.

    When a parsed Linden skeleton is supplied, the authoritative evaluator
    applies Viewer parent/child and collision-volume inheritance semantics.
    Direct vertex morphs consume effective_parameter_values separately.
    """
    effective = resolve_linden_effective_parameter_values(definition, values)
    if skeleton is not None:
        from .skeletal_distortion import evaluate_linden_skeleton_parameters

        evaluated = evaluate_linden_skeleton_parameters(
            definition, skeleton, effective, sex=sex, mesh_file=mesh_file,
        )
        joints = {
            name: LindenJointTransform(item.scale, item.position)
            for name, item in evaluated.joints.items()
        }
        volumes = {
            name: LindenCollisionVolumeTransform(item.scale, item.position)
            for name, item in evaluated.collision_volumes.items()
        }
    else:
        joints = evaluate_linden_skeleton_distortions(
            definition, effective, base_scales=base_joint_scales,
            base_positions=base_joint_positions, sex=sex,
        )
        volumes = evaluate_linden_volume_morphs(
            definition, effective, base_scales=base_volume_scales,
            base_positions=base_volume_positions, mesh_file=mesh_file,
        )
    return LindenAppearanceDistortions(effective, joints, volumes)



def evaluate_linden_collision_volume_transforms(
    skeleton,
    definition: LindenAvatarDefinition,
    values: Mapping[int | str, float],
    *,
    mesh_file: str | None = None,
    sex: str = "both",
) -> dict[str, LindenCollisionVolumeTransform]:
    """Evaluate collision volumes with the Viewer inheritScale() rule.

    Viewer collision-volume joints inherit the component-wise skeletal scale
    deformation of their immediate parent bone. The inherited deformation is
    the collision volume's bind scale multiplied by the parent's XML scale
    deformation. Volume morph scale/position deltas are then added separately.
    """
    skeletal_scale_deltas: dict[str, Vector3] = {}
    for parameter in definition.parameters:
        if parameter.kind != "skeleton":
            continue
        if sex != "both" and parameter.sex not in ("both", sex):
            continue
        weight = _parameter_weight(parameter, values)
        for bone in parameter.skeleton_bone_deltas:
            previous = skeletal_scale_deltas.get(bone.name, _ZERO)
            skeletal_scale_deltas[bone.name] = _add_scaled(previous, bone.scale, weight)

    zero_vectors = {item.name: _ZERO for item in skeleton.collision_volumes}
    volume_morphs = evaluate_linden_volume_morphs(
        definition, values, mesh_file=mesh_file,
        base_scales=zero_vectors, base_positions=zero_vectors,
    )
    result: dict[str, LindenCollisionVolumeTransform] = {}
    for volume in skeleton.collision_volumes:
        parent_delta = skeletal_scale_deltas.get(volume.parent_bone, _ZERO)
        inherited_delta = (
            volume.scale[0] * parent_delta[0],
            volume.scale[1] * parent_delta[1],
            volume.scale[2] * parent_delta[2],
        )
        morph = volume_morphs.get(volume.name)
        morph_scale = morph.scale if morph else _ZERO
        morph_position = morph.position if morph else _ZERO
        result[volume.name] = LindenCollisionVolumeTransform(
            _add_scaled(_add_scaled(volume.scale, inherited_delta, 1.0), morph_scale, 1.0),
            _add_scaled(volume.position, morph_position, 1.0),
        )
    return result
