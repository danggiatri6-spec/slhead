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
    np.testing.assert_allclose(
        _matrix(pose.joints[0].bind_transform)[:3, :3],
        ((0, -1, 0), (1, 0, 0), (0, 0, 1)), atol=1e-8,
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
    assert _matrix(base.inverse_bind_matrix)[:3, 3] == pytest.approx((-9, 0, 0))
    assert _matrix(extended.inverse_bind_matrix)[:3, 3] == pytest.approx((-11, 0, 0))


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



def test_bind_pose_local_chain_reconstructs_adjusted_world_and_inverse_is_identity():
    from core.sl.joint_transforms import evaluate_linden_joint_world_transforms

    skeleton = parse_linden_skeleton("""<linden_skeleton num_bones="4" num_collision_volumes="0">
      <bone name="root" pos="3 -2 1" rot="0 0 30" scale="2 3 0.5" pivot="0.5 0 0" support="base">
        <bone name="neck" pos="1 2 0" rot="10 0 0" scale="1 2 1" pivot="0 0.25 0" support="base">
          <bone name="head" pos="0 0 4" rot="0 20 0" pivot="9 9 9" support="extended">
            <bone name="jaw" pos="0.5 0 1" rot="0 0 -15" scale="0.8 1.1 1"/>
          </bone>
        </bone>
      </bone>
    </linden_skeleton>""")
    pose = build_collada_bind_pose(skeleton)
    evaluated = evaluate_linden_joint_world_transforms(skeleton)
    by_name = {bone.name: bone for bone in skeleton.bones}
    records = {joint.name: joint for joint in pose.joints}

    adjusted_world = {}
    for bone in skeleton.bones:
        offset = np.zeros(3)
        current = bone
        while current is not None:
            if current.support == "base":
                offset += np.asarray(current.pivot)
            current = by_name[current.parent] if current.parent else None
        pivot = np.eye(4)
        pivot[:3, 3] = -offset
        adjusted_world[bone.name] = np.asarray(evaluated[bone.name].world_matrix) @ pivot

    rebuilt = {}
    for bone in skeleton.bones:
        local = _matrix(records[bone.name].bind_transform)
        rebuilt[bone.name] = local if bone.parent is None else rebuilt[bone.parent] @ local
        np.testing.assert_allclose(rebuilt[bone.name], adjusted_world[bone.name], atol=1e-8)
        inverse = _matrix(records[bone.name].inverse_bind_matrix)
        np.testing.assert_allclose(inverse @ adjusted_world[bone.name], np.eye(4), atol=1e-8)


def test_linden_child_offset_uses_parent_scale_but_child_matrix_does_not_inherit_it():
    from core.sl.joint_transforms import evaluate_linden_joint_world_transforms

    skeleton = parse_linden_skeleton("""<linden_skeleton num_bones="2" num_collision_volumes="0">
      <bone name="root" pos="0 0 0" rot="0 0 90" scale="2 3 4">
        <bone name="child" pos="1 0 0" scale="5 6 7"/>
      </bone>
    </linden_skeleton>""")
    world = evaluate_linden_joint_world_transforms(skeleton)
    # Parent scale affects the child's local offset before parent rotation.
    assert world["child"].world_position == pytest.approx((0, 2, 0), abs=1e-8)
    # The child's world matrix uses its own local scale, not parent*child scale.
    np.testing.assert_allclose(
        np.asarray(world["child"].world_matrix)[:3, :3],
        np.asarray(((0, -1, 0), (1, 0, 0), (0, 0, 1))) @ np.diag((5, 6, 7)),
        atol=1e-8,
    )
