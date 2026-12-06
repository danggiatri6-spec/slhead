import numpy as np
import pytest
from core.asset.model import MeshAsset, MorphTarget, SparseMorphTarget, SkinWeights


def test_morph_changes_positions_only():
    positions = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float)
    faces = np.array([[0, 1, 2]])
    uvs = np.array([[0, 0], [1, 0], [0, 1]], dtype=float)
    mesh = MeshAsset("tri", positions, faces, uvs, morphs={
        "wide": MorphTarget("wide", np.array([[0, 0, 0], [1, 0, 0], [0, 0, 0]]))
    })
    result = mesh.apply_morphs({"wide": 0.5})
    assert np.allclose(result[1], [1.5, 0, 0])
    assert np.array_equal(mesh.positions, positions)
    assert np.array_equal(mesh.faces, faces)
    assert np.array_equal(mesh.uvs, uvs)


def test_morph_rejects_unknown_target():
    mesh = MeshAsset("tri", np.zeros((3, 3)), np.array([[0, 1, 2]]))
    with pytest.raises(KeyError):
        mesh.apply_morphs({"missing": 1})


def test_skin_weights_validation():
    skin = SkinWeights(("HEAD", "NECK"), [[(0, 0.7), (1, 0.3)], [(0, 1.0)], []])
    assert skin.validate(3) == []
    bad = SkinWeights(("HEAD",), [[(0, 0.2)]])
    assert any("expected 1" in e for e in bad.validate(1))



def test_sparse_morph_changes_only_referenced_vertices():
    positions = np.zeros((5, 3), dtype=float)
    faces = np.array([[0, 1, 2]])
    sparse = SparseMorphTarget(
        "sparse_wide",
        np.array([1, 4]),
        np.array([[0.5, 0.0, 0.0], [0.0, 0.25, 0.0]]),
    )
    mesh = MeshAsset("sparse", positions, faces, morphs={"sparse_wide": sparse})
    result = mesh.apply_morphs({"sparse_wide": 2.0})
    np.testing.assert_allclose(result[1], [1.0, 0.0, 0.0])
    np.testing.assert_allclose(result[4], [0.0, 0.5, 0.0])
    np.testing.assert_allclose(result[[0, 2, 3]], 0.0)
    np.testing.assert_allclose(mesh.positions, positions)


def test_sparse_morph_rejects_invalid_indices_deltas_and_nonfinite_weights():
    with pytest.raises(ValueError, match="unique non-negative"):
        SparseMorphTarget("bad", np.array([1, 1]), np.zeros((2, 3)))
    with pytest.raises(ValueError, match="finite"):
        SparseMorphTarget("bad", np.array([0]), np.array([[np.nan, 0, 0]]))
    mesh = MeshAsset(
        "small", np.zeros((2, 3)), np.array([[0, 1, 1]]),
        morphs={"outside": SparseMorphTarget("outside", np.array([2]), np.zeros((1, 3)))},
    )
    from core.asset.validation import validate_asset
    assert any("outside the base mesh" in error for error in validate_asset(mesh).errors)
    with pytest.raises(ValueError, match="finite"):
        mesh.apply_morphs({"outside": float("nan")})


@pytest.mark.parametrize("bad_weight", [float("nan"), float("inf"), float("-inf")])
def test_skin_weights_reject_non_finite_values(bad_weight):
    skin = SkinWeights(("HEAD",), [[(0, bad_weight)]])
    assert any("must be finite" in error for error in skin.validate(1))


def test_skin_weights_reject_negative_joint_indices():
    skin = SkinWeights(("HEAD", "NECK"), [[(-1, 1.0)]])
    assert any("joint index out of range" in error for error in skin.validate(1))


@pytest.mark.parametrize("kwargs,match", [
    ({"positions": np.array([[np.nan, 0, 0]])}, "Positions must be finite"),
    ({"uvs": np.array([[np.inf, 0]])}, "UVs must be finite"),
    ({"bind_shape_matrix": (float("nan"),) + (0.0,) * 15}, "16 finite values"),
])
def test_mesh_rejects_non_finite_numeric_data(kwargs, match):
    defaults = {
        "name": "bad",
        "positions": np.zeros((1, 3)),
        "faces": np.empty((0, 3), dtype=int),
    }
    defaults.update(kwargs)
    with pytest.raises(ValueError, match=match):
        MeshAsset(**defaults)


def test_dense_morph_rejects_non_finite_deltas():
    with pytest.raises(ValueError, match="Morph deltas must be finite"):
        MorphTarget("bad", np.array([[0.0, np.nan, 0.0]]))
