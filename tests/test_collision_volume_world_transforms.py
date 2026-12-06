import numpy as np
import pytest

from core.sl.joint_transforms import (
    evaluate_linden_joint_world_transforms,
    evaluate_linden_collision_volume_world_transforms,
)
from core.sl.skeletal_distortion import LindenCollisionVolumeTransform
from core.sl.skeleton_xml import parse_linden_skeleton


def test_collision_volume_is_composed_as_a_child_joint():
    skeleton = parse_linden_skeleton("""<linden_skeleton num_bones="1" num_collision_volumes="1">
      <bone name="mHead" pos="1 2 3" rot="0 0 90" scale="2 3 4">
        <collision_volume name="HEAD" pos="1 0 0" rot="0 0 0" scale="1 2 3"/>
      </bone>
    </linden_skeleton>""")
    joints = evaluate_linden_joint_world_transforms(skeleton)
    volumes = evaluate_linden_collision_volume_world_transforms(skeleton, joints)
    volume = volumes["HEAD"]
    assert volume.world_position == pytest.approx((1, 4, 3), abs=1e-7)
    matrix = np.asarray(volume.world_matrix)
    assert matrix[:3, :3] == pytest.approx(
        np.array([[0, -2, 0], [1, 0, 0], [0, 0, 3]]), abs=1e-7
    )


def test_collision_volume_uses_distorted_local_position_and_inherited_scale():
    skeleton = parse_linden_skeleton("""<linden_skeleton num_bones="1" num_collision_volumes="1">
      <bone name="mHead" pos="0 0 0" scale="2 2 2">
        <collision_volume name="HEAD" pos="1 0 0" scale="1 1 1"/>
      </bone>
    </linden_skeleton>""")
    joints = evaluate_linden_joint_world_transforms(skeleton)
    overrides = {"HEAD": LindenCollisionVolumeTransform(
        "HEAD", "mHead", (1.2, 1.3, 1.4), (1.1, 0, 0),
    )}
    volumes = evaluate_linden_collision_volume_world_transforms(
        skeleton, joints, overrides,
    )
    assert volumes["HEAD"].world_position == pytest.approx((2.2, 0, 0))
    assert volumes["HEAD"].local_scale == pytest.approx((1.2, 1.3, 1.4))
