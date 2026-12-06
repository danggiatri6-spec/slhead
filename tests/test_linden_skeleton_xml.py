from core.sl.skeleton_xml import LindenBone, LindenSkeletonDefinition, parse_linden_skeleton


def test_parse_nested_linden_bones_and_preserve_source_values():
    xml = """<linden_skeleton num_bones="3" num_collision_volumes="1" version="2.0">
      <bone name="mPelvis" pos="0 0 1.067" rot="0 0 0"
            pivot="0 0 1.067" end="0 0 0.084" scale="1 1 1"
            support="base" connected="false">
        <collision_volume name="PELVIS" pos="0 0 0" />
        <bone name="mSpine1" pos="0 0 0.084" rot="0 0 0"
              pivot="0 0 0.084" end="0 0 -0.084" scale="1 1 1"
              support="extended" connected="true">
          <bone name="mTorso" pos="0 0 -0.084" rot="0 0 0"
                pivot="0 0 -0.084" end="0 0 0.2" scale="1 1 1"
                support="base" connected="true" aliases="chest avatar_mTorso" />
        </bone>
      </bone>
    </linden_skeleton>"""
    skeleton = parse_linden_skeleton(xml)

    assert skeleton.version == "2.0"
    assert skeleton.bone_names == ("mPelvis", "mSpine1", "mTorso")
    assert skeleton.bones[0].parent is None
    assert skeleton.bones[1].parent == "mPelvis"
    assert skeleton.bones[2].parent == "mSpine1"
    assert skeleton.bones[0].position == (0.0, 0.0, 1.067)
    assert skeleton.bones[2].aliases == ("chest", "avatar_mTorso")
    assert skeleton.bones[1].connected is True
    assert skeleton.collision_volume_names == ("PELVIS",)
    assert skeleton.validate() == []


def test_reject_wrong_root_and_missing_bone_name():
    try:
        parse_linden_skeleton("<not_skeleton />")
    except ValueError as exc:
        assert "Expected <linden_skeleton>" in str(exc)
    else:
        raise AssertionError("wrong root should fail")

    bad = '<linden_skeleton><bone pos="0 0 0" /></linden_skeleton>'
    try:
        parse_linden_skeleton(bad)
    except ValueError as exc:
        assert "must have a name" in str(exc)
    else:
        raise AssertionError("unnamed bone should fail")


def test_reject_declared_count_mismatch():
    xml = '<linden_skeleton num_bones="2"><bone name="mPelvis" pos="0 0 0" /></linden_skeleton>'
    try:
        parse_linden_skeleton(xml)
    except ValueError as exc:
        assert "declared bone count 2 != parsed 1" in str(exc)
    else:
        raise AssertionError("count mismatch should fail")


def test_manual_skeleton_definition_rejects_parent_cycles():
    bone_a = LindenBone("a", "b", (0, 0, 0), (0, 0, 0), (0, 0, 0),
                        (0, 0, 0), (1, 1, 1))
    bone_b = LindenBone("b", "a", (0, 0, 0), (0, 0, 0), (0, 0, 0),
                        (0, 0, 0), (1, 1, 1))
    skeleton = LindenSkeletonDefinition(
        version="test", declared_bone_count=2,
        declared_collision_volume_count=0, bones=(bone_a, bone_b),
        collision_volume_names=(),
    )
    assert any("cycle" in error for error in skeleton.validate())
