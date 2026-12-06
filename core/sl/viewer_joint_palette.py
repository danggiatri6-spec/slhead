"""Exact render-palette construction for Linden's legacy avatar joint mesh path.

The Viewer does not simply skin against the selected joint-name list. Its
LLAvatarJointMesh::setupJoint traversal inserts a base-skeleton ancestor before
a selected joint unless that ancestor is already the preceding render entry.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from .joint_transforms import LindenJointWorldTransform
from .skeleton_xml import LindenSkeletonDefinition


AVATAR_ROOT_JOINT = "__avatar_root__"


@dataclass(frozen=True)
class LindenViewerJointPaletteEntry:
    """One matrix slot in LLAvatarJointMesh::mJointRenderData."""

    joint_name: str
    skin_joint_name: str | None
    pivot_source_joint: str
    matrix_column_major: tuple[float, ...]


def _total_base_skin_offset(
    skeleton: LindenSkeletonDefinition,
    joint_name: str,
) -> np.ndarray:
    bones = {bone.name: bone for bone in skeleton.bones}
    total = np.zeros(3, dtype=np.float64)
    if joint_name == AVATAR_ROOT_JOINT:
        return total
    current = bones[joint_name]
    while True:
        if current.support == "base":
            total += np.asarray(current.pivot, dtype=np.float64)
        if current.parent is None:
            break
        current = bones[current.parent]
    return total


def _base_skeleton_ancestor(
    skeleton: LindenSkeletonDefinition,
    joint_name: str,
) -> str:
    """Mirror getBaseSkeletonAncestor() in llavatarjointmesh.cpp."""
    bones = {bone.name: bone for bone in skeleton.bones}
    current = bones[joint_name]
    if current.parent is None:
        if current.support == "base":
            # The Viewer avatar hierarchy has a synthetic root above the
            # skeleton XML root. It occupies a render-palette slot even though
            # it is not declared as a bone in avatar_skeleton.xml.
            return AVATAR_ROOT_JOINT
        raise ValueError(
            f"Weighted root joint {joint_name!r} has no base-skeleton ancestor"
        )
    ancestor = bones[current.parent]
    while ancestor.parent is not None and ancestor.support != "base":
        ancestor = bones[ancestor.parent]
    return ancestor.name


def build_linden_viewer_joint_palette(
    skeleton: LindenSkeletonDefinition,
    joint_world_transforms: Mapping[str, LindenJointWorldTransform],
    skin_joint_names: tuple[str, ...] | list[str],
) -> tuple[LindenViewerJointPaletteEntry, ...]:
    """Reproduce Viewer DFS render-entry insertion and pivot-adjusted matrices.

    skin_joint_names is treated as a membership set; render order follows the
    parsed skeleton's depth-first bone order, as in LLAvatarJointMesh::setupJoint.
    The output contains inserted non-weighted ancestors as well as weighted
    joints. It intentionally does not decode packed LLM weights or infer shader
    interpolation slots; those are a separate verified step.
    """
    requested = tuple(skin_joint_names)
    if len(set(requested)) != len(requested):
        raise ValueError("Skin joint names contain duplicates")
    bones = {bone.name: bone for bone in skeleton.bones}
    missing = set(requested) - set(bones)
    if missing:
        raise ValueError("Skin joints missing from Linden skeleton: " + ", ".join(sorted(missing)))
    selected = set(requested)

    render_plan: list[tuple[str, str | None, str]] = []
    for bone in skeleton.bones:
        if bone.name not in selected:
            continue
        ancestor = _base_skeleton_ancestor(skeleton, bone.name)
        if ancestor == bone.name:
            render_plan.append((bone.name, bone.name, bone.name))
        elif render_plan and render_plan[-1][0] == ancestor:
            render_plan.append((bone.name, bone.name, bone.name))
        else:
            render_plan.append((ancestor, None, ancestor))
            render_plan.append((bone.name, bone.name, bone.name))

    entries: list[LindenViewerJointPaletteEntry] = []
    for joint_name, skin_joint_name, pivot_source in render_plan:
        if joint_name == AVATAR_ROOT_JOINT:
            world = np.eye(4, dtype=np.float64)
        else:
            transform = joint_world_transforms.get(joint_name)
            if transform is None:
                raise ValueError(f"Palette joint {joint_name!r} has no evaluated world transform")
            world = np.asarray(transform.world_matrix, dtype=np.float64)
        if world.shape != (4, 4) or not np.isfinite(world).all():
            raise ValueError(f"Palette joint {joint_name!r} has an invalid world matrix")
        pivot = _total_base_skin_offset(skeleton, pivot_source)
        offset = np.eye(4, dtype=np.float64)
        offset[:3, 3] = -pivot
        matrix = world @ offset
        entries.append(LindenViewerJointPaletteEntry(
            joint_name=joint_name,
            skin_joint_name=skin_joint_name,
            pivot_source_joint=pivot_source,
            matrix_column_major=tuple(float(value) for value in matrix.T.reshape(-1)),
        ))
    return tuple(entries)
