from types import SimpleNamespace

import numpy as np

from core.asset.model import MeshAsset, MorphTarget
from core.sl.avatar_lad_xml import parse_linden_avatar_lad
from core.sl.morph_binding import apply_linden_appearance_morphs


def test_unified_appearance_applies_driver_resolved_real_mesh_morph():
    definition = parse_linden_avatar_lad("""<linden_avatar>
      <mesh file_name="avatar_head.llm">
        <param id="10" name="Smile" value_min="0" value_max="1" value_default="0">
          <param_morph/>
        </param>
      </mesh>
      <driver_parameters>
        <param id="20" name="Smile_Control" value_min="0" value_max="1">
          <param_driver><driven id="10" min1="0" max1="1" max2="1" min2="1"/></param_driver>
        </param>
      </driver_parameters>
    </linden_avatar>""")

    base = np.zeros((3, 3), dtype=np.float64)
    asset = MeshAsset(
        name="head", positions=base,
        faces=np.asarray([[0, 1, 2]], dtype=np.int64),
        morphs={"Smile": MorphTarget("Smile", np.asarray([
            [0.0, 0.0, 0.2], [0.0, 0.1, 0.0], [0.1, 0.0, 0.0],
        ]))},
    )
    llm_mesh = SimpleNamespace(morphs=[SimpleNamespace(name="Smile")])

    result = apply_linden_appearance_morphs(
        definition, {"avatar_head.llm": llm_mesh},
        {"avatar_head.llm": asset}, {"Smile_Control": 0.5},
    )
    np.testing.assert_allclose(result["avatar_head.llm"], np.asarray([
        [0.0, 0.0, 0.1], [0.0, 0.05, 0.0], [0.05, 0.0, 0.0],
    ]))
    assert np.array_equal(asset.positions, base)
