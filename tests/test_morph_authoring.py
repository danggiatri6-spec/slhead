import numpy as np
import pytest

from core.asset.model import MeshAsset
from core.morph.authoring import MorphAuthoringSession, VertexMask


def make_mesh():
    positions = np.array([
        [0., 0., 0.],
        [0.1, 0., 0.],
        [0.2, 0., 0.],
        [0.1, 0.1, 0.],
    ])
    faces = np.array([[0, 1, 3], [1, 2, 3]])
    return MeshAsset("sculpt-test", positions, faces)


def test_vertex_mask_brush_is_smooth_and_bounded():
    mesh = make_mesh()
    mask = VertexMask.from_brush(mesh.positions, (0., 0., 0.), 0.15)
    assert mask.weights.shape == (4,)
    assert mask.weights[0] == 1
    assert 0 < mask.weights[1] < 1
    assert mask.weights[2] == 0


def test_mask_composition():
    left = VertexMask(np.array([1., 0.5, 0.]))
    right = VertexMask(np.array([0., 0.5, 1.]))
    assert np.allclose(left.combine(right, "max").weights, [1., 0.5, 1.])
    assert np.allclose(left.combine(right, "intersect").weights, [0., 0.25, 0.])


def test_sculpt_session_builds_non_destructive_morph():
    mesh = make_mesh()
    original = mesh.positions.copy()
    session = MorphAuthoringSession(mesh, "face_width")
    session.push((0., 0., 0.), 0.15, (1., 0., 0.), 0.02)
    target = session.build()
    assert target.deltas.shape == mesh.positions.shape
    assert np.linalg.norm(target.deltas[0]) > 0
    assert np.array_equal(mesh.positions, original)
    assert len(mesh.morphs) == 0


def test_sculpt_commit_and_smoothing():
    mesh = make_mesh()
    session = MorphAuthoringSession(mesh, "jaw_width")
    session.push((0., 0., 0.), 0.15, (1., 0., 0.), 0.01)
    session.smooth_step(0.2)
    session.commit()
    assert "jaw_width" in mesh.morphs
    with pytest.raises(ValueError, match="already exists"):
        session.commit()


def test_mask_rejects_invalid_vertex_indices():
    with pytest.raises(IndexError):
        VertexMask.from_vertex_indices(3, [3])
