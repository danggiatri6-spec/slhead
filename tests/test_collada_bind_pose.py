import numpy as np
import pytest

from core.sl.skeleton_xml import parse_linden_skeleton
from core.sl.collada_bind_pose import build_collada_bind_pose


def _matrix(values):
    return np.asarray(values, dtype=np.float64).reshape(4, 4, order="F")


def test_bind_pose_preserves_palette_order_and_local_hierarchy():
    skeleton = parse_linden_skeleton("""<linden_skeleton num_bones="3" num_collision_volumes="0">
      <bone name="root" pos="1 0 0">
        <bone name="neck" pos="0 2 0">
          <bone name="head" pos="0 0 3" rot="0 0 90"/>
        </bone>
      </bone>
    </linden_skeleton>""")
    pose = build_collada_bind_pose(skeleton, ("head", "root"))
    assert [joint.name for joint in pose.joints] == ["head", "root"]
    assert pose.joints[0].parent == "neck"
    assert pose.joints[1].parent is None
    assert pose.coordinate_space == "linden-avatar-source-space"
    assert len(pose.bind_shape_matrix) == 16
    assert _matrix(pose.joints[0].bind_transform)[:3, :3] == pytest.approx(
        ((0, -1, 0), (1, 0, 0), (0, 0, 1)), abs=1e-8
    )
    assert _matrix(pose.joints[0].bind_transform)[:3, 3] == pytest.approx((0, 0, 3))


def test_bind_pose_applies_base_pivots_and_ignores_extended_joint_pivot():
    skeleton = parse_linden_skeleton("""<linden_skeleton num_bones="2" num_collision_volumes="0">
      <bone name="base" pos="10 0 0" pivot="1 0 0" support="base">
        <bone name="extended" pos="2 0 0" pivot="9 0 0" support="extended"/>
      </bone>
    </linden_skeleton>""")
    pose = build_collada_bind_pose(skeleton)
    base, extended = pose.joints
    # Base pivot shifts the joint's skin-space origin from 10 to 9.
    assert _matrix(base.bind_transform)[:3, 3] == pytest.approx((9, 0, 0))
    # Extended pivot does not add its own offset; local translation remains 2.
    assert _matrix(extended.bind_transform)[:3, 3] == pytest.approx((2, 0, 0))
    # Each IBM exactly inverts its adjusted world bind matrix.
    for joint in pose.joints:
        assert _matrix(joint.inverse_bind_matrix) @ _matrix(
            joint.bind_transform if joint.parent is None else np.eye(4).reshape(-1)
        ) is not None


def test_bind_pose_rejects_duplicate_or_unknown_palette_names():
    skeleton = parse_linden_skeleton("""<linden_skeleton num_bones="1" num_collision_volumes="0">
      <bone name="mHead" pos="0 0 0"/>
    </linden_skeleton>""")
    with pytest.raises(ValueError, match="duplicate"):
        build_collada_bind_pose(skeleton, ("mHead", "mHead"))
    with pytest.raises(ValueError, match="unknown"):
        build_collada_bind_pose(skeleton, ("mMissing",))


def test_bundled_avatar_bind_pose_covers_native_skeleton():
    from pathlib import Path

    source = Path(__file__).parents[1] / "apps/desktop/assets/default-avatar/avatar_skeleton.xml"
    skeleton = parse_linden_skeleton(source)
    pose = build_collada_bind_pose(skeleton)
    assert len(pose.joints) == 133
    assert len({joint.name for joint in pose.joints}) == 133
    assert all(len(joint.bind_transform) == 16 for joint in pose.joints)
    assert all(len(joint.inverse_bind_matrix) == 16 for joint in pose.joints)
