import pytest

from core.sl.avatar_lad_xml import parse_linden_avatar_lad


def test_parse_mesh_morph_ranges_mesh_context_and_volume_morphs():
    xml = """<linden_avatar version="2.0" wearable_definition_version="22">
      <skeleton>
        <param id="32" name="Male_Skeleton" group="1">
          <param_skeleton><bone name="mNeck" scale="0 0 .2"/></param_skeleton>
        </param>
      </skeleton>
      <mesh type="headMesh" lod="0" file_name="avatar_head.llm">
        <param id="187" name="Big_Head" label="Head Size" group="0"
          wearable="shape" sex="both" edit_group="shape_head"
          value_min="-.5" value_max="1" value_default="0.1"
          label_min="Small" label_max="Big">
          <param_morph><volume_morph name="HEAD" scale="0 0 .1" pos="0 0 0.02"/></param_morph>
        </param>
        <param id="188" name="Square_Head" group="1" wearable="shape"
          value_min="0" value_max=".7"><param_morph/></param>
      </mesh>
      <driver_parameters>
        <param id="2" name="Nose_Big_Out" group="0" wearable="shape"
          value_min="-.8" value_max="2.5">
          <param_driver><driven id="20002"/><driven id="30002"/></param_driver>
        </param>
      </driver_parameters>
    </linden_avatar>"""
    definition = parse_linden_avatar_lad(xml)

    assert definition.version == "2.0"
    assert len(definition.parameters) == 4
    big_head = definition.by_id[187][0]
    assert big_head.name == "Big_Head"
    assert big_head.label == "Head Size"
    assert big_head.minimum == -0.5
    assert big_head.maximum == 1.0
    assert big_head.default == 0.1
    assert big_head.mesh_file == "avatar_head.llm"
    assert big_head.volume_morphs[0][0] == "HEAD"
    assert big_head.volume_morphs[0][1] == (0.0, 0.0, 0.1)
    assert definition.by_id[32][0].skeleton_bones == ("mNeck",)
    assert definition.by_id[2][0].driven_parameters[1].parameter_id == 30002
    assert [p.name for p in definition.tweakable_shape_parameters] == ["Big_Head"]


def test_parser_preserves_repeated_ids_and_rejects_bad_ranges():
    xml = """<linden_avatar>
      <mesh file_name="head.llm">
        <param id="9" name="A"><param_morph/></param>
      </mesh>
      <mesh file_name="head_lod1.llm">
        <param id="9" name="A_LOD"><param_morph/></param>
      </mesh>
    </linden_avatar>"""
    parsed = parse_linden_avatar_lad(xml)
    assert len(parsed.by_id[9]) == 2

    invalid = '<linden_avatar><mesh><param id="1" name="Bad" value_min="2" value_max="1"/></mesh></linden_avatar>'
    with pytest.raises(ValueError, match="minimum exceeds maximum"):
        parse_linden_avatar_lad(invalid)


def test_parser_rejects_wrong_root_and_malformed_driven_ids():
    with pytest.raises(ValueError, match="Expected <linden_avatar>"):
        parse_linden_avatar_lad("<wrong/>")
    bad = """<linden_avatar><driver_parameters>
      <param id="1" name="Driver"><param_driver><driven/></param_driver></param>
    </driver_parameters></linden_avatar>"""
    with pytest.raises(ValueError, match="without id"):
        parse_linden_avatar_lad(bad)



def test_missing_default_uses_viewer_zero_and_nonfinite_values_are_rejected():
    xml = """<linden_avatar>
      <mesh file_name="head.llm">
        <param id="1" name="Centered" value_min="-.5" value_max="1">
          <param_morph/>
        </param>
      </mesh>
    </linden_avatar>"""
    parsed = parse_linden_avatar_lad(xml)
    assert parsed.parameters[0].default == 0.0

    bad_vector = """<linden_avatar><mesh file_name="head.llm">
      <param id="2" name="Bad"><param_morph>
        <volume_morph name="HEAD" scale="nan 0 0"/>
      </param_morph></param>
    </mesh></linden_avatar>"""
    with pytest.raises(ValueError, match="NaN or infinity"):
        parse_linden_avatar_lad(bad_vector)
