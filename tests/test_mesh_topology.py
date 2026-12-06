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
