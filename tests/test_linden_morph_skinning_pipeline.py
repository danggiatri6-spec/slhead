from types import SimpleNamespace

import numpy as np

from core.asset.model import Joint, MeshAsset, MorphTarget, Skeleton, SkinWeights
from core.sl.avatar_lad_xml import parse_linden_avatar_lad
from core.sl.morph_binding import deform_linden_mesh_appearance


def _column_major(matrix):
    return tuple(np.asarray(matrix, dtype=np.float64).T.reshape(-1))


def test_end_to_end_linden_morph_then_collada_skinning():
    definition = parse_linden_avatar_lad("""<linden_avatar>
      <mesh file_name="avatar_head.llm">
        <param id="10" name="Smile" value_min="0" value_max="1" value_default="0">
          <param_morph/>
        </param>
      </mesh>
    </linden_avatar>""")

    base = np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    asset = MeshAsset(
        name="head", positions=base, faces=np.asarray([[0, 1, 2]]),
        skeleton=Skeleton([Joint("mHead", inverse_bind_matrix=_column_major(np.eye(4)))]),
        skin=SkinWeights(("mHead",), [[(0, 1.0)], [(0, 1.0)], [(0, 1.0)]]),
        morphs={"Smile": MorphTarget("Smile", np.tile([0.0, 0.0, 0.2], (3, 1)))},
    )
    llm_mesh = SimpleNamespace(morphs=[SimpleNamespace(name="Smile")])
    world = np.eye(4)
    world[2, 3] = 1.0

    result = deform_linden_mesh_appearance(
        definition, {"avatar_head.llm": llm_mesh},
        {"avatar_head.llm": asset}, {"Smile": 0.5},
        {"mHead": _column_major(world)}, mesh_file="avatar_head.llm",
    )
    np.testing.assert_allclose(result, [
        [0.0, 0.0, 1.1], [1.0, 0.0, 1.1], [0.0, 1.0, 1.1],
    ])
    np.testing.assert_allclose(asset.positions, base)
