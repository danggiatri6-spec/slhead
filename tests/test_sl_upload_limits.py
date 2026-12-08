import numpy as np

from core.asset.model import MeshAsset, SkinWeights
from core.collada.exporter import validate_sl_upload_limits


def _asset(joint_count=1, influence_count=1, vertex_count=3):
    names = tuple(f"mJoint{i}" for i in range(joint_count))
    influences = [[(i, 1.0 / influence_count) for i in range(influence_count)]
                  for _ in range(vertex_count)]
    return MeshAsset(
        name="upload-check",
        positions=np.zeros((vertex_count, 3)),
        faces=np.array([[0, 1, 2]], dtype=np.int64),
        skin=SkinWeights(names, influences),
    )


def test_sl_uploader_limit_rejects_more_than_four_influences():
    errors = validate_sl_upload_limits(_asset(joint_count=5, influence_count=5))
    assert any("at most 4" in error for error in errors)


def test_sl_uploader_limit_rejects_more_than_110_skin_joints():
    errors = validate_sl_upload_limits(_asset(joint_count=111, influence_count=1))
    assert any("limit is 110" in error for error in errors)


def test_sl_uploader_limit_accepts_four_influences_and_110_joints():
    assert validate_sl_upload_limits(_asset(joint_count=110, influence_count=4)) == []



def test_sl_uploader_limit_rejects_unweighted_rigged_vertices():
    asset = _asset()
    asset.skin.vertex_influences[1] = []
    errors = validate_sl_upload_limits(asset)
    assert any("Vertex 1 has no skin influences" in error for error in errors)
