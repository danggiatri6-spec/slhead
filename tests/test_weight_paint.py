import numpy as np
import pytest

from core.asset.model import MeshAsset, SkinWeights
from core.asset.weight_paint import (
    WeldedPaintTopology, paint_weight_brush, smooth_skin_weights,
)


def _seamed_quad():
    # Vertices 0 and 4 occupy the same position but have separate UV corners.
    positions = np.array([
        [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
        [0, 0, 0],
    ], dtype=float)
    faces = np.array([[0, 1, 2], [4, 2, 3]])
    uvs = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0.1, 0]], dtype=float)
    face_uv = np.array([[0, 1, 2], [4, 2, 3]])
    return MeshAsset("seamed", positions, faces, uvs=uvs, face_uv_indices=face_uv)


def _skin():
    return SkinWeights(("root", "head"), [
        [(0, 1.0)], [(0, 1.0)], [(1, 1.0)], [(1, 1.0)], [(1, 1.0)],
    ])


def test_welded_topology_joins_position_duplicates_without_changing_uvs():
    asset = _seamed_quad()
    topology = WeldedPaintTopology.build(asset)
    assert topology.source_to_welded[0] == topology.source_to_welded[4]
    assert len(topology.welded_to_sources[topology.source_to_welded[0]]) == 2
    assert asset.face_uv_indices[0, 0] != asset.face_uv_indices[1, 0]


def test_brush_paints_across_uv_seam_and_normalizes_rows():
    asset = _seamed_quad()
    topology = WeldedPaintTopology.build(asset)
    result = paint_weight_brush(_skin(), topology, 0, 1, 1.0, radius=3.0, strength=1.0)
    rows = result.vertex_influences
    assert rows[0] == rows[4]
    assert all(sum(weight for _, weight in row) == pytest.approx(1.0) for row in rows)
    assert rows[0][0][0] == 1


def test_smoothing_keeps_seam_duplicate_weights_identical():
    topology = WeldedPaintTopology.build(_seamed_quad())
    result = smooth_skin_weights(_skin(), topology, factor=0.5, iterations=2)
    assert result.vertex_influences[0] == result.vertex_influences[4]
    assert all(sum(weight for _, weight in row) == pytest.approx(1.0)
               for row in result.vertex_influences)


def test_brush_rejects_invalid_parameters():
    topology = WeldedPaintTopology.build(_seamed_quad())
    with pytest.raises(ValueError, match="radius"):
        paint_weight_brush(_skin(), topology, 0, 0, 1.0, radius=0)
    with pytest.raises(ValueError, match="joint"):
        paint_weight_brush(_skin(), topology, 0, 8, 1.0, radius=1)
