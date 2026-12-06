from types import SimpleNamespace

import numpy as np

from core.asset.model import Joint, MeshAsset, MorphTarget, Skeleton, SkinWeights
from core.sl.avatar_lad_xml import parse_linden_avatar_lad
from core.sl.morph_binding import deform_linden_mesh_appearance_from_skeleton
from core.sl.skeleton_xml import parse_linden_skeleton


def _column_major(matrix):
    return tuple(np.asarray(matrix, dtype=np.float64).T.reshape(-1))


def test_integrated_linden_morph_skeleton_world_matrix_and_skinning():
    definition = parse_linden_avatar_lad("""<linden_avatar>
      <skeleton>
        <param id="1" name="Head_Offset" value_min="0" value_max="1" value_default="0">
          <param_skeleton><bone name="mHead" offset="0 0 0.5" scale="0 0 0"/></param_skeleton>
        </param>
      </skeleton>
      <mesh file_name="avatar_head.llm">
        <param id="10" name="Smile" value_min="0" value_max="1" value_default="0">
          <param_morph/>
        </param>
      </mesh>
    </linden_avatar>""")
    skeleton = parse_linden_skeleton("""<linden_skeleton num_bones="1">
      <bone name="mHead" pos="0 0 1" scale="1 1 1"/>
    </linden_skeleton>""")
    base = np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    asset = MeshAsset(
        name="head", positions=base, faces=np.asarray([[0, 1, 2]]),
        skeleton=Skeleton([Joint("mHead", inverse_bind_matrix=_column_major(np.eye(4)))]),
        skin=SkinWeights(("mHead",), [[(0, 1.0)], [(0, 1.0)], [(0, 1.0)]]),
        morphs={"Smile": MorphTarget("Smile", np.tile([0.0, 0.0, 0.2], (3, 1)))},
    )
    llm_mesh = SimpleNamespace(morphs=[SimpleNamespace(name="Smile")])
    result = deform_linden_mesh_appearance_from_skeleton(
        definition, skeleton, {"avatar_head.llm": llm_mesh},
        {"avatar_head.llm": asset}, {"Head_Offset": 1.0, "Smile": 0.5},
        mesh_file="avatar_head.llm",
    )
    np.testing.assert_allclose(result, [
        [0.0, 0.0, 1.6], [1.0, 0.0, 1.6], [0.0, 1.0, 1.6],
    ])
    np.testing.assert_allclose(asset.positions, base)
