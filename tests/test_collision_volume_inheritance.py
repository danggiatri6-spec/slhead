import pytest

from core.sl.skeleton_xml import parse_linden_skeleton
from core.sl.avatar_lad_xml import parse_linden_avatar_lad
from core.sl.appearance_distortion import (
    evaluate_linden_collision_volume_transforms,
    evaluate_linden_appearance_distortions,
)


def test_skeleton_parser_preserves_collision_volume_parent_and_transform():
    skeleton = parse_linden_skeleton("""<linden_skeleton num_bones="1" num_collision_volumes="1">
      <bone name="mHead" pos="0 0 0" rot="0 0 0">
        <collision_volume name="HEAD" pos="0 0 0.5" rot="0 0 0"
          scale="2 2 2"/>
      </bone>
    </linden_skeleton>""")
    volume = skeleton.collision_volumes[0]
    assert volume.name == "HEAD"
    assert volume.parent_bone == "mHead"
    assert volume.scale == (2.0, 2.0, 2.0)
    assert volume.position == (0.0, 0.0, 0.5)


def test_collision_volume_inherits_parent_skeletal_scale_and_adds_volume_morph():
    skeleton = parse_linden_skeleton("""<linden_skeleton num_bones="1" num_collision_volumes="1">
      <bone name="mHead" pos="0 0 0" rot="0 0 0">
        <collision_volume name="HEAD" pos="0 0 0.5" rot="0 0 0"
          scale="2 2 2"/>
      </bone>
    </linden_skeleton>""")
    appearance = parse_linden_avatar_lad("""<linden_avatar>
      <skeleton>
        <param id="31" name="Head_Scale" value_min="0" value_max="1">
          <param_skeleton><bone name="mHead" scale="0.1 0.2 0.3"/></param_skeleton>
        </param>
      </skeleton>
      <mesh file_name="avatar_head.llm">
        <param id="187" name="Big_Head" value_min="0" value_max="1">
          <param_morph><volume_morph name="HEAD" scale="0.05 0 0"
            pos="0 0 0.02"/></param_morph>
        </param>
      </mesh>
    </linden_avatar>""")

    result = evaluate_linden_collision_volume_transforms(
        skeleton, appearance, {31: 1.0, 187: 0.5},
        mesh_file="avatar_head.llm",
    )
    assert result["HEAD"].scale == pytest.approx((2.225, 2.4, 2.6))
    assert result["HEAD"].position == pytest.approx((0.0, 0.0, 0.51))


def test_unified_appearance_pass_can_include_skeleton_collision_volumes():
    skeleton = parse_linden_skeleton("""<linden_skeleton num_bones="1" num_collision_volumes="1">
      <bone name="mHead" pos="0 0 0" rot="0 0 0">
        <collision_volume name="HEAD" pos="0 0 0" rot="0 0 0"
          scale="1 1 1"/>
      </bone>
    </linden_skeleton>""")
    appearance = parse_linden_avatar_lad("""<linden_avatar><skeleton>
      <param id="31" name="Head_Scale" value_min="0" value_max="1">
        <param_skeleton><bone name="mHead" scale="0.1 0.1 0.1"/></param_skeleton>
      </param>
    </skeleton></linden_avatar>""")

    result = evaluate_linden_appearance_distortions(
        appearance, {31: 0.5}, skeleton=skeleton,
    )
    assert result.collision_volumes["HEAD"].scale == pytest.approx((1.05, 1.05, 1.05))


def test_unified_volume_morph_evaluation_respects_mesh_context():
    skeleton = parse_linden_skeleton("""<linden_skeleton num_bones="1" num_collision_volumes="1">
      <bone name="mHead" pos="0 0 0">
        <collision_volume name="HEAD" pos="0 0 0" scale="1 1 1"/>
      </bone>
    </linden_skeleton>""")
    appearance = parse_linden_avatar_lad("""<linden_avatar>
      <mesh file_name="avatar_head.llm">
        <param id="187" name="Head_Volume" value_min="0" value_max="1">
          <param_morph><volume_morph name="HEAD" scale="0.1 0 0"/></param_morph>
        </param>
      </mesh>
      <mesh file_name="avatar_eyelash.llm">
        <param id="187" name="Head_Volume" value_min="0" value_max="1">
          <param_morph><volume_morph name="HEAD" scale="0.8 0 0"/></param_morph>
        </param>
      </mesh>
    </linden_avatar>""")
    result = evaluate_linden_appearance_distortions(
        appearance, {187: 1.0}, skeleton=skeleton, mesh_file="avatar_head.llm",
    )
    assert result.collision_volumes["HEAD"].scale == pytest.approx((1.1, 1, 1))
