"""Integration of pinned Linden avatar_lad metadata with native head Morphs."""
import os

import numpy as np
import pytest

from core.sl.avatar_lad_xml import parse_linden_avatar_lad
from core.sl.llm import parse_llm
from core.asset.model import SparseMorphTarget
from core.sl.morph_binding import (
    apply_linden_morph_parameters,
    resolve_linden_morph_bindings,
)
from core.sl.skeleton_xml import parse_linden_skeleton
from core.sl.skin_weights import build_linden_expanded_joint_pairs
from core.sl.driver import evaluate_linden_driver


def _official_assets():
    lad_path = os.environ.get("SLHEAD_OFFICIAL_AVATAR_LAD")
    llm_path = os.environ.get("SLHEAD_OFFICIAL_HEAD_LLM")
    skeleton_path = os.environ.get("SLHEAD_OFFICIAL_SKELETON")
    if not lad_path or not llm_path or not skeleton_path:
        pytest.skip("Pinned official Viewer assets are not configured")
    return (
        parse_linden_avatar_lad(lad_path),
        parse_llm(llm_path),
        parse_linden_skeleton(skeleton_path),
    )


def test_official_avatar_lad_parameters_resolve_to_official_head_morphs():
    definition, head, _skeleton = _official_assets()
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


def test_official_head_weights_decode_from_skeleton_and_build_asset():
    _definition, head, skeleton = _official_assets()
    assert set(head.skin_joints) == {"mHead", "mNeck"}
    skin = head.to_skin_weights_from_skeleton(skeleton)
    assert skin.validate(len(head.positions)) == []
    assert any(len(row) == 2 for row in skin.vertex_influences)

    asset = head.to_mesh_asset(
        "official head",
        expanded_joint_pairs=build_linden_expanded_joint_pairs(skeleton, head.skin_joints),
    )
    assert asset.skin is not None
    assert asset.skin.validate(len(asset.positions)) == []


def test_official_head_slider_value_deforms_real_head_vertices():
    definition, head, skeleton = _official_assets()
    resolution = resolve_linden_morph_bindings(
        definition, {"avatar_head.llm": head}
    )
    pairs = build_linden_expanded_joint_pairs(skeleton, head.skin_joints)
    asset = head.to_mesh_asset("official head", expanded_joint_pairs=pairs)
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



def test_official_wide_nose_driver_resolves_real_morph_and_skeleton_parameters():
    definition, _head, _skeleton = _official_assets()
    driver = next(
        parameter for parameter in definition.parameters
        if parameter.name == "Wide_Nose" and parameter.kind == "driver"
    )
    driven = evaluate_linden_driver(definition, driver, 0.5)
    by_id = {item.target.parameter_id: item for item in driven}
    assert {20517, 30517}.issubset(by_id)
    assert by_id[20517].target.kind == "morph"
    assert by_id[30517].target.kind == "skeleton"
    assert by_id[20517].value == pytest.approx(0.5)
    assert by_id[30517].value == pytest.approx(0.5)
