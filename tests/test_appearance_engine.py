import numpy as np
import pytest

from core.asset.model import MeshAsset, MorphTarget
from core.sl.avatar_lad_xml import parse_linden_avatar_lad
from core.sl.appearance_engine import evaluate_linden_mesh_appearance
from core.sl.morph_binding import LindenMorphBinding
from core.sl.skeleton_xml import parse_linden_skeleton


def test_unified_mesh_appearance_applies_vertex_morph_skeleton_and_volume():
    definition = parse_linden_avatar_lad("""<linden_avatar>
      <skeleton>
        <param id="10" name="Head_Scale" value_min="0" value_max="1">
          <param_skeleton><bone name="mHead" scale="0.1 0.2 0.3"/></param_skeleton>
        </param>
      </skeleton>
      <mesh file_name="avatar_head.llm">
        <param id="11" name="Big_Head" value_min="0" value_max="1">
          <param_morph><volume_morph name="HEAD" scale="0.05 0 0" pos="0 0 0.02"/></param_morph>
        </param>
      </mesh>
    </linden_avatar>""")
    skeleton = parse_linden_skeleton("""<linden_skeleton num_bones="1" num_collision_volumes="1">
      <bone name="mHead" pos="0 0 1" scale="1 1 1">
        <collision_volume name="HEAD" pos="0 0 0.5" rot="0 0 0" scale="2 2 2"/>
      </bone>
    </linden_skeleton>""")
    asset = MeshAsset(
        name="head",
        positions=np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]),
        faces=np.array([[0, 1, 2]]),
        morphs={"Big_Head": MorphTarget("Big_Head", np.array([[0., 0., 0.1]] * 3))},
    )
    binding = LindenMorphBinding(
        parameter_id=11, parameter_name="Big_Head", mesh_file="avatar_head.llm",
        morph_name="Big_Head", minimum=0, maximum=1, default=0,
        sex="both", wearable="shape", edit_group="shape_head",
    )

    result = evaluate_linden_mesh_appearance(
        definition, asset, [binding], skeleton, {10: 0.5, 11: 0.5},
        mesh_file="avatar_head.llm",
    )
    assert result.positions[:, 2] == pytest.approx((0.05, 0.05, 0.05))
    assert result.distortions.joints["mHead"].scale == pytest.approx((1.05, 1.1, 1.15))
    assert result.joint_world_transforms["mHead"].world_position == pytest.approx((0, 0, 1))
    world_matrix = np.asarray(result.joint_world_transforms["mHead"].world_matrix)
    assert world_matrix[:3, :3] == pytest.approx(np.diag((1.05, 1.1, 1.15)))
    assert result.distortions.collision_volumes["HEAD"].scale == pytest.approx((2.125, 2.2, 2.3))
    assert result.distortions.collision_volumes["HEAD"].position == pytest.approx((0, 0, 0.51))
    volume_world = result.collision_volume_world_transforms["HEAD"]
    assert volume_world.world_position == pytest.approx((0, 0, 1.5865))
    volume_matrix = np.asarray(volume_world.world_matrix)
    assert volume_matrix[:3, :3] == pytest.approx(np.diag((2.125, 2.2, 2.3)))
    assert asset.positions[:, 2] == pytest.approx((0, 0, 0))
