from core.sl.avatar_lad_xml import parse_linden_avatar_lad
from core.sl.appearance_distortion import evaluate_linden_appearance_distortions


def test_driver_can_drive_skeleton_distortion_in_unified_appearance_pass():
    definition = parse_linden_avatar_lad("""<linden_avatar>
      <skeleton>
        <param id="31" name="Long_Neck" value_min="0" value_max="1">
          <param_skeleton><bone name="mNeck" scale="0 0 0.2"
            offset="0 0 0.04"/></param_skeleton>
        </param>
      </skeleton>
      <driver_parameters>
        <param id="7" name="Neck_Control" value_min="0" value_max="1">
          <param_driver><driven id="31" min1="0" max1="1"
            max2="1" min2="1"/></param_driver>
        </param>
      </driver_parameters>
    </linden_avatar>""")

    result = evaluate_linden_appearance_distortions(
        definition, {"Neck_Control": 0.5},
        base_joint_scales={"mNeck": (1.0, 1.0, 1.0)},
        base_joint_positions={"mNeck": (0.0, 0.0, 1.0)},
    )
    assert result.effective_parameter_values[31] == 0.5
    assert result.joints["mNeck"].scale == (1.0, 1.0, 1.1)
    assert result.joints["mNeck"].position == (0.0, 0.0, 1.02)
