from types import SimpleNamespace

import numpy as np

from core.asset.model import MeshAsset, MorphTarget, SkinWeights
from core.sl.avatar_lad_xml import parse_linden_avatar_lad
from core.sl.morph_binding import deform_linden_llm_mesh_appearance
from core.sl.skeleton_xml import parse_linden_skeleton
from core.sl.skin_matrices import build_linden_skinning_matrices
from core.sl.joint_transforms import evaluate_linden_joint_world_transforms


def test_linden_skin_matrix_uses_cumulative_base_support_pivots_only():
    skeleton = parse_linden_skeleton("""<linden_skeleton num_bones="3">
      <bone name="root" pos="0 0 1" pivot="0 0 1" support="base">
        <bone name="helper" pos="0 0 0.2" pivot="0 0 0.2" support="extended">
          <bone name="head" pos="0 0 0.3" pivot="0 0 0.3" support="base"/>
        </bone>
      </bone>
    </linden_skeleton>""")
    world = evaluate_linden_joint_world_transforms(skeleton)
    matrices = build_linden_skinning_matrices(skeleton, world, ("head",))
    matrix = np.asarray(matrices["head"]).reshape(4, 4).T
    # World position is 1.5; only root + head base pivots (1.3) are removed.
    np.testing.assert_allclose(matrix[:3, 3], [0, 0, 0.2])


def test_native_llm_path_applies_morph_then_viewer_pivot_skinning():
    definition = parse_linden_avatar_lad("""<linden_avatar>
      <skeleton>
        <param id="1" name="Head_Offset" value_min="0" value_max="1">
          <param_skeleton><bone name="mHead" scale="0 0 0" offset="0 0 0.2"/></param_skeleton>
        </param>
      </skeleton>
      <mesh file_name="avatar_head.llm">
        <param id="2" name="Smile" value_min="0" value_max="1">
          <param_morph/>
        </param>
      </mesh>
      <mesh file_name="avatar_upper.llm">
        <param id="3" name="Unloaded_Upper_Morph" value_min="0" value_max="1">
          <param_morph/>
        </param>
      </mesh>
    </linden_avatar>""")
    skeleton = parse_linden_skeleton("""<linden_skeleton num_bones="2">
      <bone name="root" pos="0 0 0" support="base">
        <bone name="mHead" pos="0 0 1" pivot="0 0 1" support="base"/>
      </bone>
    </linden_skeleton>""")
    base = np.asarray([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    asset = MeshAsset(
        name="head", positions=base, faces=np.asarray([[0, 1, 2]]),
        skin=SkinWeights(("mHead",), [[(0, 1.0)] for _ in range(3)]),
        morphs={"Smile": MorphTarget("Smile", np.tile([0., 0., 0.1], (3, 1)))},
    )
    llm_mesh = SimpleNamespace(
        morphs=[SimpleNamespace(name="Smile")],
        packed_weights=np.ones(3, dtype=np.float64),
        has_weights=True,
        skin_joints=("mHead",),
    )
    result = deform_linden_llm_mesh_appearance(
        definition, skeleton, {"avatar_head.llm": llm_mesh},
        {"avatar_head.llm": asset}, {"Head_Offset": 1.0, "Smile": 0.5},
        mesh_file="avatar_head.llm",
    )
    np.testing.assert_allclose(result[:, 2], [0.25, 0.25, 0.25])
    np.testing.assert_allclose(asset.positions, base)


def test_linden_packed_weights_use_zero_based_viewer_palette_and_lerp():
    from core.skin.skinning import deform_with_linden_packed_weights

    positions = np.asarray([[1., 0., 0.], [1., 0., 0.], [1., 0., 0.]])
    packed = np.asarray([0.0, 0.5, 1.0])
    identity = np.eye(4)
    second = np.eye(4)
    second[0, 3] = 2.0
    third = np.eye(4)
    third[0, 3] = 4.0

    result = deform_with_linden_packed_weights(
        positions, packed, [
            identity.T.reshape(-1), second.T.reshape(-1), third.T.reshape(-1),
        ],
    )
    np.testing.assert_allclose(result[:, 0], [1.0, 2.0, 3.0])


def test_linden_packed_weights_reject_palette_overrun():
    import pytest
    from core.skin.skinning import SkinningError, deform_with_linden_packed_weights

    with pytest.raises(SkinningError, match="exceeds palette size"):
        deform_with_linden_packed_weights(
            np.asarray([[0., 0., 0.]]), np.asarray([1.0]), [np.eye(4).T.reshape(-1)],
        )
