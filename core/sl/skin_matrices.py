"""Linden avatar bind-pivot helpers for native LLM skin weights."""
from __future__ import annotations

from collections.abc import Mapping
import numpy as np

from .skeleton_xml import LindenSkeletonDefinition
from .joint_transforms import LindenJointWorldTransform


def build_linden_skinning_matrices(
    skeleton: LindenSkeletonDefinition,
    joint_world_transforms: Mapping[str, LindenJointWorldTransform],
    skin_joint_names: tuple[str, ...] | list[str],
) -> dict[str, tuple[float, ...]]:
    """Build Viewer-style pivot-adjusted skin matrices for LLM skin joints.

    Viewer LLAvatarJointMesh::totalSkinOffset sums pivot values only for
    SUPPORT_BASE joints along the ancestry. LLSkinJoint stores the negative
    cumulative pivot. The render path rotates that pivot by the current joint
    matrix and adds it to the matrix translation, equivalent to
    world_matrix @ translate(-total_skin_offset).

    Output matrices are flattened COLLADA column-major arrays. This helper
    handles the base-skeleton pivot convention; extended-skeleton render-pair
    insertion is a separate concern and must not be inferred from joint names.
    """
    bones = {bone.name: bone for bone in skeleton.bones}
    result: dict[str, tuple[float, ...]] = {}
    for name in skin_joint_names:
        bone = bones.get(name)
        if bone is None:
            raise ValueError(f"Skin joint {name!r} is missing from Linden skeleton")
        transform = joint_world_transforms.get(name)
        if transform is None:
            raise ValueError(f"Skin joint {name!r} has no evaluated world transform")

        total = np.zeros(3, dtype=np.float64)
        current = bone
        while current is not None:
            if current.support == "base":
                total += np.asarray(current.pivot, dtype=np.float64)
            current = bones.get(current.parent) if current.parent is not None else None

        world = np.asarray(transform.world_matrix, dtype=np.float64)
        if world.shape != (4, 4) or not np.isfinite(world).all():
            raise ValueError(f"Skin joint {name!r} has an invalid world matrix")
        pivot_translation = np.eye(4, dtype=np.float64)
        pivot_translation[:3, 3] = -total
        skin_matrix = world @ pivot_translation
        result[name] = tuple(float(v) for v in skin_matrix.T.reshape(-1))
    return result
