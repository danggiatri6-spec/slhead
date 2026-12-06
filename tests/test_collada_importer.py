from pathlib import Path
from core.collada import import_dae

FIXTURES = Path(__file__).parent / "fixtures"


def test_import_minimal_rigged_dae():
    asset = import_dae(FIXTURES / "minimal_rigged.dae")
    assert asset.positions.shape == (3, 3)
    assert asset.faces.tolist() == [[0, 1, 2]]
    assert asset.uvs.shape == (3, 2)
    assert asset.face_uv_indices.tolist() == [[0, 1, 2]]
    assert asset.skeleton.joint_names == ("mRoot", "mHead")
    assert asset.skeleton.joints[0].parent is None
    assert asset.skeleton.joints[1].parent == "mRoot"
    assert asset.skeleton.joints[0].inverse_bind_matrix == (1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    assert asset.skeleton.joints[1].inverse_bind_matrix == asset.skeleton.joints[0].inverse_bind_matrix
    assert asset.bind_shape_matrix == asset.skeleton.joints[0].inverse_bind_matrix
    assert asset.skin is not None
    assert asset.skin.validate(3) == []


def test_uv_seam_keeps_distinct_corner_uvs_for_same_position():
    asset = import_dae(FIXTURES / "uv_seam.dae")
    assert asset.faces.tolist() == [[0, 1, 2], [0, 2, 3]]
    assert asset.face_uv_indices.tolist() == [[0, 1, 2], [3, 2, 1]]
    # Position vertex 0 uses two different UV entries on adjacent faces.
    assert asset.face_uv_indices[0, 0] != asset.face_uv_indices[1, 0]
    assert asset.uvs[asset.face_uv_indices[0, 0]].tolist() == [0.0, 0.0]
    assert asset.uvs[asset.face_uv_indices[1, 0]].tolist() == [0.25, 0.25]
