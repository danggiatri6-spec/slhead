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

 
def test_symmetric_brush_mirrors_across_configured_plane():
    positions = np.array([
        [-0.1, 0., 0.],
        [0.1, 0., 0.],
        [-0.3, 0., 0.],
        [0.3, 0., 0.],
    ])
    mask = VertexMask.from_symmetric_brush(
        positions, (-0.1, 0., 0.), 0.12, symmetry_axis=0, symmetry_plane=0.0
    )
    assert mask.weights[0] == pytest.approx(mask.weights[1])
    assert mask.weights[2] == pytest.approx(mask.weights[3])
    assert mask.weights[0] > 0
    assert mask.weights[2] == 0


def test_sculpt_can_be_constrained_by_region_mask_and_symmetry():
    mesh = MeshAsset(
        "symmetric-test",
        np.array([[-0.1, 0., 0.], [0.1, 0., 0.], [-0.1, 0.1, 0.], [0.1, 0.1, 0.]]),
        np.array([[0, 1, 3], [0, 3, 2]]),
    )
    region = VertexMask.from_vertex_indices(4, [0, 1])
    session = MorphAuthoringSession(mesh, "symmetric")
    session.push((-0.1, 0., 0.), 0.15, (0., 0., 1.), 0.02,
                 mask=region, symmetry_axis=0)
    delta = session.build().deltas
    assert np.linalg.norm(delta[0]) > 0
    assert np.linalg.norm(delta[1]) > 0
    assert np.linalg.norm(delta[2]) == 0
    assert np.linalg.norm(delta[3]) == 0


def test_vertex_mask_is_immutable():
    mask = VertexMask(np.array([0.5, 1.0]))
    with pytest.raises(ValueError):
        mask.weights[0] = 0.0

 
def test_symmetric_width_sculpt_flips_lateral_displacement():
    mesh = MeshAsset(
        "width-test",
        np.array([[-0.1, 0., 0.], [0.1, 0., 0.]]),
        np.empty((0, 3), dtype=np.int64),
    )
    session = MorphAuthoringSession(mesh, "face_width")
    session.push((-0.1, 0., 0.), 0.12, (-1., 0., 0.), 0.01,
                 symmetry_axis=0, symmetry_plane=0.0)
    delta = session.build().deltas
    assert delta[0, 0] < 0
    assert delta[1, 0] > 0
    assert delta[0, 0] == pytest.approx(-delta[1, 0])
