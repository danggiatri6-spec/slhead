"""Opt-in integration test against the upstream Ruth2 v4 rigged head.

The asset is downloaded only into the ephemeral CI workspace. It is not
redistributed or committed to this repository.
"""
import os
from pathlib import Path

import numpy as np
import pytest

from core.collada import import_dae, export_dae


ASSET_PATH = os.environ.get("SLHEAD_RUTH2_DAE")
pytestmark = pytest.mark.skipif(not ASSET_PATH, reason="Ruth2 integration asset not supplied")


def test_ruth2_head_import_and_rigged_round_trip(tmp_path):
    source = Path(ASSET_PATH)
    assert source.is_file()
    asset = import_dae(source)
    assert asset.metadata["source_up_axis"] == "Z_UP"
    assert asset.metadata["canonical_up_axis"] == "Y_UP"
    assert asset.metadata["canonical_unit"] == "meter"

    assert asset.positions.shape == (1529, 3)
    assert asset.faces.shape == (2968, 3)
    assert asset.uvs is not None and asset.uvs.ndim == 2
    assert asset.face_uv_indices is not None
    assert asset.face_uv_indices.shape == asset.faces.shape
    assert asset.skeleton.joint_names.__len__() == 46
    assert {"NECK", "HEAD", "mFaceRoot", "mFaceJaw", "mFaceNoseBridge"} <= set(asset.skeleton.joint_names)
    assert asset.skin is not None
    assert asset.skin.validate(len(asset.positions)) == []
    assert asset.bind_shape_matrix is not None and len(asset.bind_shape_matrix) == 16
    assert all(j.inverse_bind_matrix is not None and len(j.inverse_bind_matrix) == 16 for j in asset.skeleton.joints)
    assert all(j.bind_transform is not None and len(j.bind_transform) == 16 for j in asset.skeleton.joints)

    output = tmp_path / "ruth2-roundtrip.dae"
    export_dae(asset, output)
    import xml.etree.ElementTree as ET
    exported_root = ET.parse(output).getroot()
    exported_asset = next(element for element in exported_root if element.tag.endswith("}asset"))
    assert next(element for element in exported_asset if element.tag.endswith("}up_axis")).text == "Y_UP"
    restored = import_dae(output)

    assert np.array_equal(restored.positions, asset.positions)
    assert np.array_equal(restored.faces, asset.faces)
    assert np.array_equal(restored.uvs, asset.uvs)
    assert np.array_equal(restored.face_uv_indices, asset.face_uv_indices)
    assert restored.skeleton.joint_names == asset.skeleton.joint_names
    assert [j.parent for j in restored.skeleton.joints] == [j.parent for j in asset.skeleton.joints]
    assert [j.bind_transform for j in restored.skeleton.joints] == [j.bind_transform for j in asset.skeleton.joints]
    assert [j.inverse_bind_matrix for j in restored.skeleton.joints] == [j.inverse_bind_matrix for j in asset.skeleton.joints]
    assert restored.skin.vertex_influences == asset.skin.vertex_influences
