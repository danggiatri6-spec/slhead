import numpy as np
from core.asset import Joint, MeshAsset, Skeleton, SkinWeights, validate_asset


def test_valid_rigged_mesh_passes_integrity_check():
    mesh = MeshAsset("test", np.zeros((3, 3)), np.array([[0, 1, 2]]),
                     np.zeros((3, 2)), skeleton=Skeleton([Joint("mHead")]),
                     skin=SkinWeights(("mHead",), [[(0, 1.0)]] * 3))
    assert validate_asset(mesh).ok


def test_static_mesh_is_warning_not_false_rigged_success():
    mesh = MeshAsset("static", np.zeros((3, 3)), np.array([[0, 1, 2]]))
    report = validate_asset(mesh)
    assert report.ok
    assert any("no skin controller" in warning for warning in report.warnings)
