import pytest

from core.sl.skeleton_xml import LindenBone, LindenSkeletonDefinition
from core.sl.skin_weights import build_linden_expanded_joint_pairs


def _bone(name, parent):
    return LindenBone(
        name=name, parent=parent, position=(0, 0, 0),
        rotation_degrees=(0, 0, 0), pivot=(0, 0, 0),
        end=(0, 0, 0), scale=(1, 1, 1),
    )


def test_expanded_joint_pairs_repeat_shared_ancestors_for_each_leaf_branch():
    names = [
        ("mPelvis", None), ("mTorso", "mPelvis"), ("mChest", "mTorso"),
        ("mNeck", "mChest"), ("mHead", "mNeck"),
        ("mCollarLeft", "mNeck"), ("mShoulderLeft", "mCollarLeft"),
        ("mWristLeft", "mShoulderLeft"),
        ("mCollarRight", "mNeck"), ("mShoulderRight", "mCollarRight"),
    ]
    skeleton = LindenSkeletonDefinition(
        version="1", declared_bone_count=len(names),
        declared_collision_volume_count=0,
        bones=tuple(_bone(name, parent) for name, parent in names),
        collision_volume_names=(),
    )
    pairs = build_linden_expanded_joint_pairs(
        skeleton,
        ("mShoulderRight", "mWristLeft", "mPelvis", "mNeck", "mCollarRight",
         "mTorso", "mCollarLeft", "mChest", "mShoulderLeft"),
    )
    assert pairs == (
        ("mPelvis", "mTorso"), ("mTorso", "mChest"), ("mChest", "mNeck"),
        ("mNeck", "mCollarLeft"), ("mCollarLeft", "mShoulderLeft"),
        ("mShoulderLeft", "mWristLeft"), ("mWristLeft", None),
        ("mPelvis", "mTorso"), ("mTorso", "mChest"), ("mChest", "mNeck"),
        ("mNeck", "mCollarRight"), ("mCollarRight", "mShoulderRight"),
        ("mShoulderRight", None),
    )


def test_expanded_joint_pairs_reject_unknown_or_duplicate_skin_joints():
    skeleton = LindenSkeletonDefinition(
        version="1", declared_bone_count=1,
        declared_collision_volume_count=0,
        bones=(_bone("mHead", None),), collision_volume_names=(),
    )
    with pytest.raises(ValueError, match="missing from Linden skeleton"):
        build_linden_expanded_joint_pairs(skeleton, ("mNeck",))
    with pytest.raises(ValueError, match="duplicates"):
        build_linden_expanded_joint_pairs(skeleton, ("mHead", "mHead"))
