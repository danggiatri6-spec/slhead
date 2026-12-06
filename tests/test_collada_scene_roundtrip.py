from pathlib import Path
import copy

import numpy as np

from core.asset.scene import MeshScene
from core.asset.model import SkinWeights
from core.collada import export_dae_scene, import_dae_scene, import_dae


FIXTURES = Path(__file__).parent / "fixtures"


def test_multi_mesh_rigged_scene_export_import_round_trip_preserves_uv_seams(tmp_path):
    first = import_dae(FIXTURES / "uv_seam.dae")
    # The seam fixture exercises per-corner UV indices. Attach the same valid
    # rig to this topology using the minimal rigged fixture's shared skeleton.
    rig = import_dae(FIXTURES / "minimal_rigged.dae")
    first.skeleton = rig.skeleton
    first.skin = SkinWeights(
        rig.skin.joint_names,
        rig.skin.vertex_influences + [rig.skin.vertex_influences[0]],
    )
    first.bind_shape_matrix = rig.bind_shape_matrix
    first.name = "head surface"

    second = copy.deepcopy(rig)
    second.name = "eye surface"
    second.positions = second.positions + np.asarray([0.0, 0.0, 0.125])

    scene = MeshScene({
        "head-geometry": first,
        "eye-geometry": second,
    })
    output = tmp_path / "multi-mesh.dae"
    export_dae_scene(scene, output)
    restored = import_dae_scene(output)

    assert set(restored.meshes) == {"slhead-geometry", "mesh1-slhead-geometry"}
    head = restored["slhead-geometry"]
    eye = restored["mesh1-slhead-geometry"]

    assert head.name == "head surface"
    assert eye.name == "eye surface"
    np.testing.assert_array_equal(head.positions, first.positions)
    np.testing.assert_array_equal(eye.positions, second.positions)
    np.testing.assert_array_equal(head.faces, first.faces)
    np.testing.assert_array_equal(head.uvs, first.uvs)
    np.testing.assert_array_equal(head.face_uv_indices, first.face_uv_indices)
    assert head.face_uv_indices[0, 0] != head.face_uv_indices[1, 0]

    for restored_mesh, original in ((head, first), (eye, second)):
        assert restored_mesh.skin is not None
        assert restored_mesh.skin.joint_names == original.skin.joint_names
        assert restored_mesh.skin.vertex_influences == original.skin.vertex_influences
        assert restored_mesh.skeleton.joint_names == original.skeleton.joint_names
        assert [joint.parent for joint in restored_mesh.skeleton.joints] == [
            joint.parent for joint in original.skeleton.joints
        ]
        assert restored_mesh.bind_shape_matrix == original.bind_shape_matrix
