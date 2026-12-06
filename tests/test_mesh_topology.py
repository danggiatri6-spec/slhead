import numpy as np
import pytest

from core.asset.model import MeshAsset
from core.asset.topology import MeshTopology


def square_asset():
    return MeshAsset(
        name="square",
        positions=np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float),
        faces=np.array([[0, 1, 2], [0, 2, 3]], dtype=int),
    )


def test_builds_vertex_neighbors_and_boundary_edges():
    topology = MeshTopology.build(square_asset())
    assert topology.vertex_neighbors == ((1, 2, 3), (0, 2), (0, 1, 3), (0, 2))
    assert len(topology.boundary_edges) == 4
    assert topology.non_manifold_edges == ()
    assert topology.edge_faces[(0, 2)] == (0, 1)


def test_laplacian_smoothing_preserves_boundary_when_requested():
    topology = MeshTopology.build(square_asset())
    values = np.array([[0., 0., 0.], [0., 0., 0.], [2., 0., 0.], [0., 0., 0.]])
    all_smoothed = topology.laplacian_smooth(values, factor=1.0)
    assert not np.array_equal(all_smoothed[0], values[0])

    fixed = topology.laplacian_smooth(values, factor=1.0, preserve_boundary=True)
    np.testing.assert_array_equal(fixed, values)


def test_rejects_invalid_faces_and_morph_shapes():
    asset = square_asset()
    asset.faces = np.array([[0, 1, 1]])
    with pytest.raises(ValueError, match="repeated vertex"):
        MeshTopology.build(asset)

    topology = MeshTopology.build(square_asset())
    with pytest.raises(ValueError, match="Morph deltas"):
        topology.smooth_morph_deltas(np.zeros((4, 2)))


def test_normals_for_planar_quad_and_area_weighted_vertices():
    asset = MeshAsset(
        name="quad",
        positions=np.array([[0., 0., 0.], [2., 0., 0.], [2., 1., 0.], [0., 1., 0.]]),
        faces=np.array([[0, 1, 2, 3]]),
    )
    topology = MeshTopology.build(asset)
    np.testing.assert_allclose(topology.face_normals(asset.positions), [[0., 0., 1.]])
    np.testing.assert_allclose(topology.vertex_normals(asset.positions), np.tile([0., 0., 1.], (4, 1)))


def test_normals_return_zero_for_degenerate_faces_and_isolated_vertices():
    asset = MeshAsset(
        name="degenerate",
        positions=np.array([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.], [9., 9., 9.]]),
        faces=np.array([[0, 1, 2]]),
    )
    topology = MeshTopology.build(asset)
    np.testing.assert_array_equal(topology.face_normals(asset.positions), np.zeros((1, 3)))
    np.testing.assert_array_equal(topology.vertex_normals(asset.positions)[3], np.zeros(3))


def test_topology_edges_are_immutable_and_invalid_indices_are_rejected():
    topology = MeshTopology.build(square_asset())
    with pytest.raises(TypeError):
        topology.edge_faces[(1, 3)] = (0,)

    asset = square_asset()
    asset.faces = np.array([[0, 1, 99]])
    with pytest.raises(ValueError, match="out-of-range"):
        MeshTopology.build(asset)


def test_normal_calculation_rejects_non_finite_positions():
    topology = MeshTopology.build(square_asset())
    positions = square_asset().positions
    positions[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        topology.vertex_normals(positions)
