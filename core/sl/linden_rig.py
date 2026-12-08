"""Build a COLLADA-ready compact rig from native Linden skeleton data.

Only weighted joints and their complete ancestor chains are retained. Joint
order follows the source avatar_skeleton.xml depth-first order, and skin
influence indices are remapped without changing weights or vertex topology.
"""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

from core.asset.model import Joint, Skeleton, SkinWeights
from .collada_bind_pose import build_collada_bind_pose
from .skeleton_xml import LindenSkeletonDefinition


@dataclass(frozen=True)
class LindenRigAsset:
    skeleton: Skeleton
    skin: SkinWeights
    bind_shape_matrix: tuple[float, ...]


def build_linden_rig_asset(
    definition: LindenSkeletonDefinition,
    skin: SkinWeights,
    *,
    max_joints: int = 110,
) -> LindenRigAsset:
    """Return a compact Linden rig while preserving the original skin weights.

    Ancestors are included even when they have no direct vertex weights. This
    is required to preserve transform hierarchy for extended Bento joints.
    """
    errors = definition.validate()
    if errors:
        raise ValueError("Invalid Linden skeleton: " + "; ".join(errors))
    if max_joints < 1:
        raise ValueError("max_joints must be positive")
    if not skin.joint_names:
        raise ValueError("Skin palette is empty")
    if len(set(skin.joint_names)) != len(skin.joint_names):
        raise ValueError("Skin palette contains duplicate joint names")

    bones = {bone.name: bone for bone in definition.bones}
    missing = [name for name in skin.joint_names if name not in bones]
    if missing:
        raise ValueError("Skin joints missing from Linden skeleton: " + ", ".join(missing))

    required: set[str] = set()
    for name in skin.joint_names:
        current = bones[name]
        while True:
            required.add(current.name)
            if current.parent is None:
                break
            current = bones[current.parent]

    ordered_names = tuple(bone.name for bone in definition.bones if bone.name in required)
    if len(ordered_names) > max_joints:
        raise ValueError(
            f"Compact Linden rig needs {len(ordered_names)} joints including ancestors; "
            f"limit is {max_joints}"
        )
    bind_pose = build_collada_bind_pose(definition, ordered_names)
    joints = Skeleton([
        Joint(
            name=record.name,
            parent=record.parent,
            inverse_bind_matrix=record.inverse_bind_matrix,
            bind_transform=record.bind_transform,
        )
        for record in bind_pose.joints
    ])

    new_index_by_name = {name: index for index, name in enumerate(ordered_names)}
    old_to_new = {old_index: new_index_by_name[name]
                  for old_index, name in enumerate(skin.joint_names)}
    remapped_rows = []
    for vertex_index, influences in enumerate(skin.vertex_influences):
        row = []
        for old_index, weight in influences:
            if not isinstance(old_index, Integral) or old_index < 0 or old_index >= len(skin.joint_names):
                raise ValueError(f"Vertex {vertex_index} has an out-of-range joint index")
            row.append((old_to_new[old_index], float(weight)))
        remapped_rows.append(row)
    remapped_skin = SkinWeights(ordered_names, remapped_rows)
    validation_errors = remapped_skin.validate(len(remapped_rows))
    if validation_errors:
        raise ValueError("Invalid skin weights: " + "; ".join(validation_errors))
    return LindenRigAsset(joints, remapped_skin, bind_pose.bind_shape_matrix)
