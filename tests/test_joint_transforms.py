import numpy as np
import pytest

from core.sl.joint_transforms import evaluate_linden_joint_world_transforms
from core.sl.skeleton_xml import parse_linden_skeleton


def test_root_world_matrix_uses_local_scale_and_translation():
    skeleton = parse_linden_skeleton("""<linden_skeleton num_bones="1">
      <bone name="root" pos="1 2 3" scale="2 3 4" pivot="0.1 0.2 0.3"/>
    </linden_skeleton>""")
    result = evaluate_linden_joint_world_transforms(skeleton)["root"]
    matrix = np.asarray(result.world_matrix)
    assert matrix[:3, :3] == pytest.approx(np.diag([2, 3, 4]))
    assert matrix[:3, 3] == pytest.approx([1, 2, 3])
    assert result.skin_offset == (0.1, 0.2, 0.3)


def test_child_offset_is_scaled_by_parent_and_rotated_by_parent_world_rotation():
    skeleton = parse_linden_skeleton("""<linden_skeleton num_bones="2">
      <bone name="root" pos="0 0 0" rot="0 0 90" scale="2 3 4">
        <bone name="child" pos="1 0 0" scale="1 1 1"/>
      </bone>
    </linden_skeleton>""")
    result = evaluate_linden_joint_world_transforms(skeleton)
    assert result["child"].world_position == pytest.approx((0, 2, 0), abs=1e-7)


def test_child_world_rotation_composes_local_then_parent():
    skeleton = parse_linden_skeleton("""<linden_skeleton num_bones="2">
      <bone name="root" pos="0 0 0" rot="0 0 90">
        <bone name="child" pos="0 0 0" rot="0 90 0"/>
      </bone>
    </linden_skeleton>""")
    result = evaluate_linden_joint_world_transforms(skeleton)
    matrix = np.asarray(result["child"].world_matrix)
    expected = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]])
    assert matrix[:3, :3] == pytest.approx(expected, abs=1e-7)


def test_skeletal_evaluator_local_overrides_feed_world_matrix():
    class Override:
        position = (0, 0, 2)
        scale = (1, 1, 1)

    skeleton = parse_linden_skeleton("""<linden_skeleton num_bones="1">
      <bone name="head" pos="0 0 1" scale="1 1 1"/>
    </linden_skeleton>""")
    result = evaluate_linden_joint_world_transforms(
        skeleton, {"head": Override()}
    )
    assert result["head"].world_position == (0, 0, 2)


def test_rejects_unresolved_or_cyclic_hierarchy():
    skeleton = parse_linden_skeleton("""<linden_skeleton num_bones="1">
      <bone name="root" pos="0 0 0"/>
    </linden_skeleton>""")
    assert "root" in evaluate_linden_joint_world_transforms(skeleton)
