"""Linear-blend skinning for COLLADA-backed MeshAsset data.

All matrices are interpreted as COLLADA column-major 4x4 arrays. This module
does not infer SL joint axes or construct joint world matrices; callers provide
the evaluated world transforms explicitly.
"""
from __future__ import annotations

from collections.abc import Mapping
import numpy as np

from core.asset.model import MeshAsset


class SkinningError(ValueError):
    """Raised when a mesh cannot be safely skinned."""


def _matrix4(values, *, label: str) -> np.ndarray:
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.size != 16:
        raise SkinningError(f"{label} must contain exactly 16 values")
    matrix = matrix.reshape(4, 4).T
    if not np.all(np.isfinite(matrix)):
        raise SkinningError(f"{label} contains NaN or infinity")
    return matrix


def deform_skinned_positions(
    asset: MeshAsset,
    joint_world_matrices: Mapping[str, tuple[float, ...] | np.ndarray],
    *,
    positions: np.ndarray | None = None,
) -> np.ndarray:
    """Return linearly skinned positions without mutating the source asset.

    Applies COLLADA order: joint_world @ inverse_bind @ bind_shape @ position.
    The optional positions argument supports applying vertex Morphs before skinning.
    """
    if asset.skin is None:
        raise SkinningError("MeshAsset has no skin weights")
    source = asset.positions if positions is None else np.asarray(positions, dtype=np.float64)
    if source.shape != asset.positions.shape:
        raise SkinningError("Input positions must match the MeshAsset vertex array")
    if not np.all(np.isfinite(source)):
        raise SkinningError("Input positions contain NaN or infinity")

    errors = asset.skin.validate(len(source))
    if errors:
        raise SkinningError("Invalid skin weights: " + "; ".join(errors[:8]))

    joints = {joint.name: joint for joint in asset.skeleton.joints}
    bind_shape_values = (
        asset.bind_shape_matrix
        if asset.bind_shape_matrix is not None
        else tuple(np.eye(4, dtype=np.float64).T.reshape(-1))
    )
    bind_shape = _matrix4(bind_shape_values, label="bind shape matrix")
    matrices: dict[str, np.ndarray] = {}
    for name in asset.skin.joint_names:
        joint = joints.get(name)
        if joint is None or joint.inverse_bind_matrix is None:
            raise SkinningError(f"Missing inverse bind matrix for skin joint {name!r}")
        world = joint_world_matrices.get(name)
        if world is None:
            raise SkinningError(f"Missing current world matrix for skin joint {name!r}")
        inverse_bind = _matrix4(joint.inverse_bind_matrix, label=f"{name} inverse bind matrix")
        current_world = _matrix4(world, label=f"{name} world matrix")
        matrices[name] = current_world @ inverse_bind @ bind_shape

    homogeneous = np.concatenate([source, np.ones((len(source), 1))], axis=1)
    output = np.zeros((len(source), 3), dtype=np.float64)
    for vertex_index, influences in enumerate(asset.skin.vertex_influences):
        if not influences:
            output[vertex_index] = source[vertex_index]
            continue
        point = homogeneous[vertex_index]
        for joint_index, weight in influences:
            joint_name = asset.skin.joint_names[joint_index]
            transformed = matrices[joint_name] @ point
            output[vertex_index] += transformed[:3] * weight

    if not np.all(np.isfinite(output)):
        raise SkinningError("Skinning produced NaN or infinity")
    return output


def deform_with_skin_matrices(
    asset: MeshAsset,
    skin_matrices: Mapping[str, tuple[float, ...] | np.ndarray],
    *,
    positions: np.ndarray | None = None,
) -> np.ndarray:
    """Apply already-composed final skin matrices to weighted vertices.

    Unlike deform_skinned_positions(), this entry point does not apply
    COLLADA inverse-bind or bind-shape matrices. It is intended for native
    avatar formats such as Linden LLM, whose Viewer skin matrices are composed
    from the live joint world matrix and cumulative skeleton pivot.
    """
    if asset.skin is None:
        raise SkinningError("MeshAsset has no skin weights")
    source = asset.positions if positions is None else np.asarray(positions, dtype=np.float64)
    if source.shape != asset.positions.shape:
        raise SkinningError("Input positions must match the MeshAsset vertex array")
    if not np.all(np.isfinite(source)):
        raise SkinningError("Input positions contain NaN or infinity")
    errors = asset.skin.validate(len(source))
    if errors:
        raise SkinningError("Invalid skin weights: " + "; ".join(errors[:8]))

    matrices: dict[str, np.ndarray] = {}
    for name in asset.skin.joint_names:
        values = skin_matrices.get(name)
        if values is None:
            raise SkinningError(f"Missing final skin matrix for joint {name!r}")
        matrices[name] = _matrix4(values, label=f"{name} final skin matrix")

    homogeneous = np.concatenate([source, np.ones((len(source), 1))], axis=1)
    output = np.zeros((len(source), 3), dtype=np.float64)
    for vertex_index, influences in enumerate(asset.skin.vertex_influences):
        if not influences:
            output[vertex_index] = source[vertex_index]
            continue
        point = homogeneous[vertex_index]
        for joint_index, weight in influences:
            joint_name = asset.skin.joint_names[joint_index]
            transformed = matrices[joint_name] @ point
            output[vertex_index] += transformed[:3] * weight
    if not np.all(np.isfinite(output)):
        raise SkinningError("Skinning produced NaN or infinity")
    return output
