"""Optional integration test against an official, pinned Second Life Viewer LLM asset."""
import os

import pytest

from core.sl.llm import parse_llm


def test_official_viewer_head_llm_parses():
    path = os.environ.get("SLHEAD_OFFICIAL_HEAD_LLM")
    if not path:
        pytest.skip("Official Viewer LLM integration asset is not configured")
    mesh = parse_llm(path)
    assert mesh.positions is not None
    assert len(mesh.positions) > 500
    assert len(mesh.faces) > 500
    assert len(mesh.morphs) > 50
    assert "Big_Ears" in {morph.name for morph in mesh.morphs}
    assert "mHead" in mesh.skin_joints



def test_official_head_skin_weight_layout_is_validated_by_main_integration():
    path = os.environ.get("SLHEAD_OFFICIAL_HEAD_LLM")
    if not path:
        pytest.skip("Official Viewer LLM integration asset is not configured")
    mesh = parse_llm(path)
    assert set(mesh.skin_joints) == {"mHead", "mNeck"}
    expanded_pairs = (("mNeck", "mHead"), ("mHead", None))
    skin = mesh.to_skin_weights(expanded_pairs)
    assert skin.validate(len(mesh.positions)) == []
    assert any(len(row) == 2 for row in skin.vertex_influences)
    asset = mesh.to_mesh_asset("official head", expanded_joint_pairs=expanded_pairs)
    assert asset.skin is not None
    assert asset.skin.validate(len(asset.positions)) == []
