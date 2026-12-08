import pytest

from core.asset.model import SkinWeights
from core.sl.linden_rig import build_linden_rig_asset
from core.sl.skeleton_xml import parse_linden_skeleton


def test_compact_linden_rig_keeps_full_ancestor_chain_and_remaps_weights():
    skeleton = parse_linden_skeleton("""<linden_skeleton num_bones="5" num_collision_volumes="0">
      <bone name="mRoot" pos="0 0 0" support="base">
        <bone name="mPelvis" pos="0 0 1" support="base">
          <bone name="mTorso" pos="0 0 2" support="base">
            <bone name="mHead" pos="0 0 3" support="base">
              <bone name="mFaceJaw" pos="0 0 1" support="extended"/>
            </bone>
          </bone>
        </bone>
      </bone>
    </linden_skeleton>""")
    source_skin = SkinWeights(
        ("mFaceJaw", "mHead"),
        [[(0, 0.75), (1, 0.25)], [(1, 1.0)]],
    )
    rig = build_linden_rig_asset(skeleton, source_skin)

    assert rig.skeleton.joint_names == (
        "mRoot", "mPelvis", "mTorso", "mHead", "mFaceJaw",
    )
    assert [joint.parent for joint in rig.skeleton.joints] == [
        None, "mRoot", "mPelvis", "mTorso", "mHead",
    ]
    assert rig.skin.joint_names == rig.skeleton.joint_names
    assert rig.skin.vertex_influences == [
        [(4, 0.75), (3, 0.25)], [(3, 1.0)],
    ]
    assert rig.skin.validate(2) == []
    assert len(rig.bind_shape_matrix) == 16


def test_compact_linden_rig_rejects_palette_over_sl_joint_limit():
    skeleton = parse_linden_skeleton("""<linden_skeleton num_bones="2" num_collision_volumes="0">
      <bone name="root" pos="0 0 0"><bone name="head" pos="0 0 1"/></bone>
    </linden_skeleton>""")
    skin = SkinWeights(("head",), [[(0, 1.0)]])
    with pytest.raises(ValueError, match="limit is 1"):
        build_linden_rig_asset(skeleton, skin, max_joints=1)
