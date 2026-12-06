import numpy as np
import pytest

from core.asset.bone_heat import generate_bone_heat_weights


def _quad():
    return (
        np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float),
        np.array([[0, 1, 2], [0, 2, 3]]),
    )


def test_harmonic_weights_are_normalized_and_respect_pins():
    positions, faces = _quad()
    result = generate_bone_heat_weights(positions, faces, ("root", "tip"),
                                        {"root": {0: 1.0}, "tip": {2: 1.0}})
    rows = result.vertex_influences
    assert rows[0] == ((0, 1.0),)
    assert rows[2] == ((1, 1.0),)
    assert all(sum(weight for _, weight in row) == pytest.approx(1.0) for row in rows)
    assert all(0 < len(row) <= 4 for row in rows)


def test_harmonic_weights_are_deterministic():
    positions, faces = _quad()
    args = (positions, faces, ("a", "b"), {"a": {0: 1}, "b": {2: 1}})
    assert generate_bone_heat_weights(*args) == generate_bone_heat_weights(*args)


def test_rejects_unanchored_components_and_invalid_seeds():
    positions = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0],
                          [3, 0, 0], [4, 0, 0], [3, 1, 0]], dtype=float)
    faces = np.array([[0, 1, 2], [3, 4, 5]])
    with pytest.raises(ValueError, match="component"):
        generate_bone_heat_weights(positions, faces, ("root",), {"root": {0: 1}})
    with pytest.raises(ValueError, match="out of range"):
        generate_bone_heat_weights(positions[:3], faces[:1], ("root",), {"root": {9: 1}})


def test_rejects_non_triangular_faces_and_unseeded_isolated_vertices():
    positions = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [2, 2, 2]], dtype=float)
    with pytest.raises(ValueError, match="triangular"):
        generate_bone_heat_weights(positions[:3], np.array([[0, 1, 2, 0]]), ("root",), {"root": {0: 1}})
    with pytest.raises(ValueError, match="component"):
        generate_bone_heat_weights(positions, np.array([[0, 1, 2]]), ("root",), {"root": {0: 1}})


def test_result_converts_to_canonical_skin_weights():
    positions, faces = _quad()
    result = generate_bone_heat_weights(positions, faces, ("root", "tip"),
                                        {"root": {0: 1.0}, "tip": {2: 1.0}})
    skin = result.to_skin_weights()
    assert skin.joint_names == ("root", "tip")
    assert skin.validate(len(positions)) == []
