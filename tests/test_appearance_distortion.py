import pytest

from core.sl.avatar_lad_xml import parse_linden_avatar_lad
from core.sl.appearance_distortion import (
    evaluate_linden_skeleton_distortions,
    evaluate_linden_volume_morphs,
)


def test_skeleton_parameter_preserves_scale_and_optional_offset():
    parsed = parse_linden_avatar_lad("""<linden_avatar><skeleton>
      <param id="31" name="Long_Neck" value_min="0" value_max="1">
        <param_skeleton>
          <bone name="mNeck" scale="0 0 0.2" offset="0 0 0.03"/>
          <bone name="mHead" scale="0.1 0.1 0.1"/>
        </param_skeleton>
      </param>
    </skeleton></linden_avatar>""")
    parameter = parsed.by_id[31][0]
    assert parameter.skeleton_bones == ("mNeck", "mHead")
    assert parameter.skeleton_bone_deltas[0].scale == (0.0, 0.0, 0.2)
    assert parameter.skeleton_bone_deltas[0].offset == (0.0, 0.0, 0.03)
    assert parameter.skeleton_bone_deltas[1].offset is None


def test_skeleton_distortion_is_weighted_additive_delta():
    parsed = parse_linden_avatar_lad("""<linden_avatar><skeleton>
      <param id="31" name="Long_Neck" value_min="0" value_max="1">
        <param_skeleton><bone name="mNeck" scale="0 0 0.2"
          offset="0 0 0.03"/></param_skeleton>
      </param>
    </skeleton></linden_avatar>""")
    result = evaluate_linden_skeleton_distortions(
        parsed, {31: 0.5},
        base_scales={"mNeck": (1.0, 1.0, 1.0)},
        base_positions={"mNeck": (0.0, 0.0, 1.0)},
    )
    assert result["mNeck"].scale == pytest.approx((1.0, 1.0, 1.1))
    assert result["mNeck"].position == pytest.approx((0.0, 0.0, 1.015))


def test_volume_morph_applies_scale_and_position_deltas():
    parsed = parse_linden_avatar_lad("""<linden_avatar>
      <mesh file_name="avatar_head.llm">
        <param id="187" name="Big_Head" value_min="0" value_max="1">
          <param_morph><volume_morph name="HEAD" scale="0 0 0.1"
            pos="0 0 0.02"/></param_morph>
        </param>
      </mesh>
    </linden_avatar>""")
    result = evaluate_linden_volume_morphs(
        parsed, {"Big_Head": 0.5},
        base_scales={"HEAD": (1.0, 1.0, 1.0)},
        base_positions={"HEAD": (0.0, 0.0, 0.5)},
        mesh_file="avatar_head.llm",
    )
    assert result["HEAD"].scale == pytest.approx((1.0, 1.0, 1.05))
    assert result["HEAD"].position == pytest.approx((0.0, 0.0, 0.51))


def test_skeleton_parser_rejects_missing_scale_and_nonfinite_offset():
    missing = """<linden_avatar><skeleton><param id="1" name="Bad">
      <param_skeleton><bone name="mHead"/></param_skeleton>
    </param></skeleton></linden_avatar>"""
    with pytest.raises(ValueError, match="has no scale"):
        parse_linden_avatar_lad(missing)
    invalid = """<linden_avatar><skeleton><param id="1" name="Bad">
      <param_skeleton><bone name="mHead" scale="1 1 1"
        offset="nan 0 0"/></param_skeleton>
    </param></skeleton></linden_avatar>"""
    with pytest.raises(ValueError, match="NaN or infinity"):
        parse_linden_avatar_lad(invalid)
