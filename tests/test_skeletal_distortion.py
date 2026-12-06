import pytest

from core.sl.avatar_lad_xml import parse_linden_avatar_lad
from core.sl.skeleton_xml import parse_linden_skeleton
from core.sl.skeletal_distortion import evaluate_linden_skeleton_parameters


def test_skeleton_parameter_applies_weighted_scale_and_offset_to_local_bone():
    lad = parse_linden_avatar_lad("""<linden_avatar><skeleton>
      <param id="10" name="Long_Neck" value_min="0" value_max="1" value_default="0">
        <param_skeleton><bone name="mNeck" scale="0 0 0.2" offset="0 0 0.1"/></param_skeleton>
      </param>
    </skeleton></linden_avatar>""")
    skeleton = parse_linden_skeleton("""<linden_skeleton num_bones="1">
      <bone name="mNeck" pos="0 0 1" scale="1 1 1"/>
    </linden_skeleton>""")

    result = evaluate_linden_skeleton_parameters(lad, skeleton, {10: 0.5})
    assert result.joints["mNeck"].scale == pytest.approx((1, 1, 1.1))
    assert result.joints["mNeck"].position == pytest.approx((0, 0, 1.05))


def test_skeleton_parameter_clamps_values_and_preserves_unaffected_bones():
    lad = parse_linden_avatar_lad("""<linden_avatar><skeleton>
      <param id="10" name="Long_Neck" value_min="0" value_max="1">
        <param_skeleton><bone name="mNeck" scale="0 0 0.2"/></param_skeleton>
      </param>
    </skeleton></linden_avatar>""")
    skeleton = parse_linden_skeleton("""<linden_skeleton num_bones="3">
      <bone name="mNeck" pos="0 0 1" scale="1 1 1"/>
      <bone name="mHead" pos="0 0 2" scale="1 1 1"><bone name="mFace" pos="0 0 0" scale="1 1 1"/></bone>
    </linden_skeleton>""")

    result = evaluate_linden_skeleton_parameters(lad, skeleton, {"Long_Neck": 2})
    assert result.joints["mNeck"].scale == pytest.approx((1, 1, 1.2))
    assert result.joints["mFace"].scale == pytest.approx((1, 1, 1))


def test_skeleton_parameter_rejects_unknown_bone_and_nonfinite_input():
    lad = parse_linden_avatar_lad("""<linden_avatar><skeleton>
      <param id="10" name="Bad" value_min="0" value_max="1">
        <param_skeleton><bone name="missing" scale="0 0 1"/></param_skeleton>
      </param>
    </skeleton></linden_avatar>""")
    skeleton = parse_linden_skeleton('<linden_skeleton num_bones="0"/>')
    with pytest.raises(ValueError, match="missing bone"):
        evaluate_linden_skeleton_parameters(lad, skeleton, {10: 1})

    good_lad = parse_linden_avatar_lad("""<linden_avatar><skeleton>
      <param id="10" name="Good"><param_skeleton><bone name="mNeck" scale="0 0 1"/></param_skeleton></param>
    </skeleton></linden_avatar>""")
    good_skeleton = parse_linden_skeleton('<linden_skeleton num_bones="1"><bone name="mNeck" pos="0 0 0"/></linden_skeleton>')
    with pytest.raises(ValueError, match="not finite"):
        evaluate_linden_skeleton_parameters(good_lad, good_skeleton, {10: float("nan")})


def test_collision_volume_inherits_parent_scale_and_volume_morph_adds_delta():
    lad = parse_linden_avatar_lad("""<linden_avatar><skeleton>
      <param id="10" name="Head_Wide" value_min="0" value_max="1">
        <param_skeleton><bone name="mHead" scale="0.2 0.1 0"/></param_skeleton>
      </param>
    </skeleton><mesh file_name="avatar_head.llm">
      <param id="11" name="Big_Cheeks" value_min="0" value_max="1">
        <param_morph><volume_morph name="L_FACE" scale="0.05 0 0" pos="0.01 0 0"/></param_morph>
      </param>
    </mesh></linden_avatar>""")
    skeleton = parse_linden_skeleton("""<linden_skeleton num_bones="2" num_collision_volumes="1">
      <bone name="mHead" pos="0 0 1" scale="1 1 1">
        <collision_volume name="L_FACE" pos="0.1 0 0" scale="0.2 0.3 0.4"/>
        <bone name="mFace" pos="0 0 0" scale="1 1 1"/>
      </bone>
    </linden_skeleton>""")

    result = evaluate_linden_skeleton_parameters(lad, skeleton, {10: 0.5, 11: 0.5})
    assert result.collision_volumes["L_FACE"].scale == pytest.approx((0.245, 0.315, 0.4))
    assert result.collision_volumes["L_FACE"].position == pytest.approx((0.105, 0, 0))


def test_sex_mismatch_uses_parameter_default_weight():
    lad = parse_linden_avatar_lad("""<linden_avatar><skeleton>
      <param id="10" name="Female_Neck" sex="female" value_min="0" value_max="1" value_default="0.25">
        <param_skeleton><bone name="mNeck" scale="0 0 0.4"/></param_skeleton>
      </param>
    </skeleton></linden_avatar>""")
    skeleton = parse_linden_skeleton('<linden_skeleton num_bones="1"><bone name="mNeck" pos="0 0 0" scale="1 1 1"/></linden_skeleton>')
    result = evaluate_linden_skeleton_parameters(lad, skeleton, {10: 1.0}, sex="male")
    assert result.joints["mNeck"].scale == pytest.approx((1, 1, 1.1))
