import numpy as np
import pytest

from core.asset.model import Joint, MeshAsset, Skeleton, SkinWeights
from core.skin.skinning import SkinningError, deform_skinned_positions


def _column_major(matrix):
    return tuple(np.asarray(matrix, dtype=np.float64).T.reshape(-1))


def test_linear_blend_skinning_applies_world_inverse_bind_and_bind_shape():
    inverse_bind = np.eye(4)
    world = np.eye(4)
    world[:3, 3] = (1.0, 2.0, 3.0)
    bind_shape = np.eye(4)
    bind_shape[0, 0] = 2.0

    asset = MeshAsset(
        name="head",
        positions=np.asarray([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
        faces=np.asarray([[0, 1, 2]]),
        skeleton=Skeleton([Joint("mHead", inverse_bind_matrix=_column_major(inverse_bind))]),
        skin=SkinWeights(("mHead",), [[(0, 1.0)], [(0, 1.0)], [(0, 1.0)]]),
        bind_shape_matrix=_column_major(bind_shape),
    )

    result = deform_skinned_positions(asset, {"mHead": _column_major(world)})
    np.testing.assert_allclose(result, [[3.0, 3.0, 4.0], [1.0, 2.0, 3.0], [5.0, 2.0, 3.0]])
    np.testing.assert_allclose(asset.positions, [[1, 1, 1], [0, 0, 0], [2, 0, 0]])


def test_linear_blend_skinning_can_consume_pre_morphed_positions():
    asset = MeshAsset(
        name="head",
        positions=np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        faces=np.asarray([[0, 1, 2]]),
        skeleton=Skeleton([Joint("mHead", inverse_bind_matrix=_column_major(np.eye(4)))]),
        skin=SkinWeights(("mHead",), [[(0, 1.0)], [(0, 1.0)], [(0, 1.0)]]),
    )
    morphed = asset.positions.copy()
    morphed[:, 2] = 0.25
    result = deform_skinned_positions(asset, {"mHead": _column_major(np.eye(4))}, positions=morphed)
    np.testing.assert_allclose(result, morphed)


def test_skinning_rejects_missing_joint_world_matrix():
    asset = MeshAsset(
        name="head",
        positions=np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        faces=np.asarray([[0, 1, 2]]),
        skeleton=Skeleton([Joint("mHead", inverse_bind_matrix=_column_major(np.eye(4)))]),
        skin=SkinWeights(("mHead",), [[(0, 1.0)], [(0, 1.0)], [(0, 1.0)]]),
    )
    with pytest.raises(SkinningError, match="Missing current world matrix"):
        deform_skinned_positions(asset, {})
