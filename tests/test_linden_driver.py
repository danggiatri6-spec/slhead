import pytest

from core.sl.avatar_lad_xml import parse_linden_avatar_lad
from core.sl.driver import evaluate_linden_driver


def _definition():
    return parse_linden_avatar_lad("""<linden_avatar>
      <mesh file_name="head.llm">
        <param id="10" name="Nose_Width" value_min="0" value_max="1">
          <param_driver><driven id="20"/></param_driver>
        </param>
        <param id="20" name="Nose_Width_Morph" value_min="-1" value_max="1">
          <param_morph/>
        </param>
      </mesh>
    </linden_avatar>""")


def test_default_linden_driver_curve_maps_driver_range_to_target_range():
    definition = _definition()
    driver = definition.by_id[10][0]
    assert evaluate_linden_driver(definition, driver, 0.0)[0].value == -1.0
    assert evaluate_linden_driver(definition, driver, 0.25)[0].value == -0.5
    assert evaluate_linden_driver(definition, driver, 0.5)[0].value == 0.0
    assert evaluate_linden_driver(definition, driver, 1.0)[0].value == 1.0
    assert evaluate_linden_driver(definition, driver, 2.0)[0].value == 1.0


def test_linden_driver_custom_four_point_curve_has_plateau_and_falloff():
    definition = parse_linden_avatar_lad("""<linden_avatar>
      <mesh file_name="head.llm">
        <param id="10" name="Driver" value_min="0" value_max="1">
          <param_driver><driven id="20" min1="0.2" max1="0.4"
            max2="0.6" min2="0.8"/></param_driver>
        </param>
        <param id="20" name="Target" value_min="-1" value_max="1">
          <param_morph/>
        </param>
      </mesh>
    </linden_avatar>""")
    driver = definition.by_id[10][0]
    assert evaluate_linden_driver(definition, driver, 0.1)[0].value == -1.0
    assert evaluate_linden_driver(definition, driver, 0.3)[0].value == pytest.approx(0.0)
    assert evaluate_linden_driver(definition, driver, 0.5)[0].value == 1.0
    assert evaluate_linden_driver(definition, driver, 0.7)[0].value == pytest.approx(0.0)
    assert evaluate_linden_driver(definition, driver, 0.9)[0].value == -1.0


def test_linden_driver_rejects_missing_targets_nonfinite_and_wrong_kind():
    definition = _definition()
    with pytest.raises(ValueError, match="not a Linden driver"):
        evaluate_linden_driver(definition, definition.by_id[20][0], 0.5)
    with pytest.raises(ValueError, match="finite"):
        evaluate_linden_driver(definition, definition.by_id[10][0], float("nan"))
    missing = parse_linden_avatar_lad("""<linden_avatar>
      <driver_parameters><param id="1" name="Missing">
        <param_driver><driven id="999"/></param_driver>
      </param></driver_parameters>
    </linden_avatar>""")
    with pytest.raises(ValueError, match="missing parameter ID"):
        evaluate_linden_driver(missing, missing.by_id[1][0], 0.5)

def test_effective_parameter_resolution_skips_unavailable_optional_driver_targets():
    from core.sl.appearance_distortion import resolve_linden_effective_parameter_values

    definition = parse_linden_avatar_lad("""<linden_avatar>
      <mesh file_name="head.llm">
        <param id="10" name="Driver" value_min="0" value_max="1">
          <param_driver><driven id="20"/><driven id="999"/></param_driver>
        </param>
        <param id="20" name="Target" value_min="-1" value_max="1">
          <param_morph/>
        </param>
      </mesh>
    </linden_avatar>""")
    effective = resolve_linden_effective_parameter_values(definition, {"Driver": 0.5})
    assert effective[20] == pytest.approx(0.0)
    assert effective["Target"] == pytest.approx(0.0)
