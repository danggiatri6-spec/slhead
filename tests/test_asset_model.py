import numpy as np
import pytest
from core.asset.model import MeshAsset, MorphTarget, SkinWeights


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
