"""Integration of pinned Linden avatar_lad metadata with native head Morphs."""
import os

import pytest

from core.sl.avatar_lad_xml import parse_linden_avatar_lad
from core.sl.llm import parse_llm
from core.sl.skeleton_xml import parse_linden_skeleton
from core.sl.skin_weights import build_linden_expanded_joint_pairs
from core.sl.morph_binding import (\n    apply_linden_morph_parameters, resolve_linden_morph_bindings,\n)


def test_official_avatar_lad_parameters_resolve_to_official_head_morphs():
    lad_path = os.environ.get("SLHEAD_OFFICIAL_AVATAR_LAD")
    llm_path = os.environ.get("SLHEAD_OFFICIAL_HEAD_LLM")
    if not lad_path or not llm_path:
        pytest.skip("Pinned official Viewer assets are not configured")

    definition = parse_linden_avatar_lad(lad_path)
    head = parse_llm(llm_path)
    resolution = resolve_linden_morph_bindings(
        definition, {"avatar_head.llm": head}
    )

    names = {binding.parameter_name for binding in resolution.bindings}
    assert "Big_Brow" in names
    assert "Big_Ears" in names
    assert len(resolution.bindings) >= 50
    assert all(binding.mesh_file == "avatar_head.llm" for binding in resolution.bindings)
    assert all(binding.morph_name in {m.name for m in head.morphs}
               for binding in resolution.bindings)



def test_official_head_slider_value_deforms_real_head_vertices():
    import numpy as np

    lad_path = os.environ.get("SLHEAD_OFFICIAL_AVATAR_LAD")
    llm_path = os.environ.get("SLHEAD_OFFICIAL_HEAD_LLM")
    if not lad_path or not llm_path:
        pytest.skip("Pinned official Viewer assets are not configured")

    definition = parse_linden_avatar_lad(lad_path)
    head = parse_llm(llm_path)
    resolution = resolve_linden_morph_bindings(definition, {"avatar_head.llm": head})
    skeleton_path = os.environ.get("SLHEAD_OFFICIAL_SKELETON")
    if not skeleton_path:
        pytest.skip("Pinned official Viewer skeleton is not configured")
    skeleton = parse_linden_skeleton(skeleton_path)
    asset = head.to_mesh_asset("official head", expanded_joint_pairs=build_linden_expanded_joint_pairs(skeleton, head.skin_joints))
    bindings = resolution.by_mesh["avatar_head.llm"]

    neutral = apply_linden_morph_parameters(
        asset, bindings, {"Big_Brow": 0.0}, mesh_file="avatar_head.llm"
    )
    raised = apply_linden_morph_parameters(
        asset, bindings, {"Big_Brow": 1.0}, mesh_file="avatar_head.llm"
    )
    assert neutral.shape == raised.shape == asset.positions.shape
    assert not np.allclose(neutral, raised)
    np.testing.assert_array_equal(asset.positions, head.positions)
