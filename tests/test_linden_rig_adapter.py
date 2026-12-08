import numpy as np

from core.asset.model import MeshAsset, SkinWeights
from core.sl.linden_rig import apply_linden_rig_to_mesh_asset
from core.sl.skeleton_xml import parse_linden_skeleton


def _definition():
    return parse_linden_skeleton("""<linden_skeleton num_bones="3" num_collision_volumes="0">
      <bone name="mRoot" pos="0 0 0" support="base">
        <bone name="mHead" pos="0 0 1" support="base">
          <bone name="mFaceJaw" pos="0 0 0.1" support="extended"/>
        </bone>
      </bone>
    </linden_skeleton>""")


def _column_major(matrix):
    return tuple(np.asarray(matrix, dtype=np.float64).T.reshape(-1))


def test_apply_linden_rig_replaces_provisional_palette_and_converts_to_y_up():
    bind_shape = np.eye(4)
    bind_shape[0, 3] = 0.25
    asset = MeshAsset(
        name="head",
        positions=np.asarray([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float),
        faces=np.asarray([[0, 1, 2]]),
        uvs=np.asarray([[0, 0], [1, 0], [0, 1]], dtype=float),
        face_uv_indices=np.asarray([[0, 1, 2]]),
        skin=SkinWeights(("mFaceJaw", "mHead"), [
            [(0, 0.75), (1, 0.25)], [(1, 1.0)], [(0, 1.0)],
        ]),
        bind_shape_matrix=_column_major(bind_shape),
    )

    result = apply_linden_rig_to_mesh_asset(asset, _definition())

    np.testing.assert_allclose(result.positions, asset.positions + [0.25, 0, 0])
    assert result.skeleton.joint_names == ("mRoot", "mHead", "mFaceJaw")
    assert result.skin.joint_names == result.skeleton.joint_names
    assert result.skin.vertex_influences == [
        [(2, 0.75), (1, 0.25)], [(1, 1.0)], [(2, 1.0)],
    ]
    # Linden source-space +Z head offset becomes canonical COLLADA +Y.
    assert result.skeleton.joints[1].bind_transform[13] == 1.0
    assert result.bind_shape_matrix == _column_major(np.eye(4))
    assert result.face_uv_indices.tolist() == [[0, 1, 2]]
    assert result.metadata["rig_coordinate_space"] == "Y_UP meters"
