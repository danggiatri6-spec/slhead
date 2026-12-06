"""Linden avatar skeleton helpers for native skin-weight decoding."""
from __future__ import annotations

from .skeleton_xml import LindenSkeletonDefinition


def build_linden_expanded_joint_pairs(
    skeleton: LindenSkeletonDefinition,
    skin_joint_names: tuple[str, ...] | list[str],
) -> tuple[tuple[str, str | None], ...]:
    """Build Linden's depth-first expanded parent/child weight slots.

    Every root-to-leaf path through the mesh's selected skeleton joints is
    emitted. Shared ancestors are repeated for each branch, matching the
    viewer's expanded list convention. Non-selected intermediary bones are
    skipped while finding the nearest selected ancestor.
    """
    supplied_order = tuple(skin_joint_names)
    selected = set(supplied_order)
    if len(selected) != len(supplied_order):
        raise ValueError("Skin joint names contain duplicates")
    bones = {bone.name: bone for bone in skeleton.bones}
    missing = selected - set(bones)
    if missing:
        raise ValueError("Skin joints missing from Linden skeleton: " + ", ".join(sorted(missing)))

    selected_order = tuple(bone.name for bone in skeleton.bones if bone.name in selected)
    children: dict[str, list[str]] = {name: [] for name in selected_order}
    roots: list[str] = []
    for name in selected_order:
        parent = bones[name].parent
        while parent is not None and parent not in selected:
            parent = bones[parent].parent
        if parent is None:
            roots.append(name)
        else:
            children[parent].append(name)

    pairs: list[tuple[str, str | None]] = []

    def visit(node: str, path: tuple[str, ...]) -> None:
        next_path = path + (node,)
        descendants = children[node]
        if descendants:
            for child in descendants:
                visit(child, next_path)
            return
        for index, current in enumerate(next_path):
            child = next_path[index + 1] if index + 1 < len(next_path) else None
            pairs.append((current, child))

    for root in roots:
        visit(root, ())
    if not pairs and selected_order:
        raise ValueError("Could not construct expanded Linden skin joint paths")
    return tuple(pairs)
