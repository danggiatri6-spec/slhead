from pathlib import Path
import numpy as np
from core.collada import import_dae

FIXTURE = Path(__file__).parent / "fixtures" / "minimal_rigged.dae"


def test_import_minimal_rigged_dae():
    asset = import_dae(FIXTURE)
    assert asset.positions.shape == (3, 3)
    assert asset.faces.tolist() == [[0, 1, 2]]
    assert asset.uvs.shape == (3, 2)
    assert asset.face_uv_indices.shape == (1, 3)
    assert asset.face_uv_indices.tolist() == [[0, 1, 2]]
    assert asset.skeleton.joint_names == ("mRoot", "mHead")
    assert asset.skin is not None
    assert asset.skin.validate(3) == []
