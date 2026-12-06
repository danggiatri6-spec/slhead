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

def test_scene_appearance_deforms_multiple_meshes_with_mesh_specific_morphs():
    from core.asset.scene import MeshScene
    from core.sl.morph_binding import deform_linden_scene_appearance

    definition = parse_linden_avatar_lad("""<linden_avatar>
      <mesh file_name="avatar_head.llm">
        <param id="10" name="Smile" value_min="0" value_max="1" value_default="0">
          <param_morph/>
        </param>
      </mesh>
      <mesh file_name="avatar_eyelashes.llm">
        <param id="11" name="Blink" value_min="0" value_max="1" value_default="0">
          <param_morph/>
        </param>
      </mesh>
      <mesh file_name="avatar_upper.llm">
        <param id="12" name="Shoulder_Width" value_min="0" value_max="1" value_default="0">
          <param_morph/>
        </param>
      </mesh>
    </linden_avatar>""")

    base = np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    skeleton = Skeleton([
        Joint("mHead", inverse_bind_matrix=_column_major(np.eye(4))),
    ])

    def make_asset(name, mesh_file, morph_name, delta):
        return MeshAsset(
            name=name, positions=base.copy(), faces=np.asarray([[0, 1, 2]]),
            skeleton=skeleton,
            skin=SkinWeights(("mHead",), [[(0, 1.0)] for _ in range(3)]),
            morphs={morph_name: MorphTarget(
                morph_name, np.tile(delta, (3, 1)),
            )},
            metadata={"mesh_file": f"avatar/meshes/{mesh_file}"},
        )

    head = make_asset("head", "avatar_head.llm", "Smile", [0.0, 0.0, 0.2])
    lashes = make_asset("eyelashes", "avatar_eyelashes.llm", "Blink", [0.0, 0.1, 0.0])
    scene = MeshScene({"head-geometry": head, "lashes-geometry": lashes})
    llm_meshes = {
        "avatar_head.llm": SimpleNamespace(morphs=[SimpleNamespace(name="Smile")]),
        "avatar_eyelashes.llm": SimpleNamespace(morphs=[SimpleNamespace(name="Blink")]),
    }
    world = np.eye(4)
    world[2, 3] = 1.0

    result = deform_linden_scene_appearance(
        definition, llm_meshes, scene, {"Smile": 0.5, "Blink": 1.0},
        {"mHead": _column_major(world)},
    )

    np.testing.assert_allclose(result["head-geometry"], base + [0.0, 0.0, 1.1])
    np.testing.assert_allclose(result["lashes-geometry"], base + [0.0, 0.1, 1.0])
    np.testing.assert_allclose(head.positions, base)
    np.testing.assert_allclose(lashes.positions, base)

def test_scene_appearance_from_skeleton_evaluates_mesh_specific_morphs():
    from core.asset.scene import MeshScene
    from core.sl.morph_binding import deform_linden_scene_appearance_from_skeleton
    from core.sl.skeleton_xml import parse_linden_skeleton

    definition = parse_linden_avatar_lad("""<linden_avatar>
      <mesh file_name="avatar_head.llm">
        <param id="10" name="Smile" value_min="0" value_max="1" value_default="0">
          <param_morph/>
        </param>
      </mesh>
      <mesh file_name="avatar_eyelashes.llm">
        <param id="11" name="Blink" value_min="0" value_max="1" value_default="0">
          <param_morph/>
        </param>
      </mesh>
    </linden_avatar>""")
    skeleton_definition = parse_linden_skeleton("""<linden_skeleton>
      <bone name="mHead" pos="0 0 0" pivot="0 0 0"/>
    </linden_skeleton>""")
    base = np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    rig = Skeleton([Joint("mHead", inverse_bind_matrix=_column_major(np.eye(4)))])
    def asset(name, mesh_file, morph_name, delta):
        return MeshAsset(
            name=name, positions=base.copy(), faces=np.asarray([[0, 1, 2]]),
            skeleton=rig,
            skin=SkinWeights(("mHead",), [[(0, 1.0)] for _ in range(3)]),
            morphs={morph_name: MorphTarget(morph_name, np.tile(delta, (3, 1)))},
            metadata={"mesh_file": mesh_file},
        )
    head = asset("head", "avatar_head.llm", "Smile", [0.0, 0.0, 0.2])
    lashes = asset("eyelashes", "avatar_eyelashes.llm", "Blink", [0.0, 0.1, 0.0])
    scene = MeshScene({"head": head, "lashes": lashes})
    llm_meshes = {
        "avatar_head.llm": SimpleNamespace(morphs=[SimpleNamespace(name="Smile")]),
        "avatar_eyelashes.llm": SimpleNamespace(morphs=[SimpleNamespace(name="Blink")]),
    }

    result = deform_linden_scene_appearance_from_skeleton(
        definition, skeleton_definition, llm_meshes, scene,
        {"Smile": 0.5, "Blink": 1.0},
    )
    np.testing.assert_allclose(result["head"], base + [0.0, 0.0, 0.1])
    np.testing.assert_allclose(result["lashes"], base + [0.0, 0.1, 0.0])
    np.testing.assert_allclose(head.positions, base)
    np.testing.assert_allclose(lashes.positions, base)



def test_native_llm_scene_uses_viewer_packed_weights_for_each_mesh():
    from core.asset.scene import MeshScene
    from core.sl.morph_binding import deform_linden_scene_llm_appearance
    from core.sl.skeleton_xml import parse_linden_skeleton

    definition = parse_linden_avatar_lad("""<linden_avatar>
      <mesh file_name="avatar_head.llm">
        <param id="10" name="Smile" value_min="0" value_max="1" value_default="0">
          <param_morph/>
        </param>
      </mesh>
      <mesh file_name="avatar_eyelashes.llm">
        <param id="11" name="Blink" value_min="0" value_max="1" value_default="0">
          <param_morph/>
        </param>
      </mesh>
      <mesh file_name="avatar_upper.llm">
        <param id="12" name="Shoulder_Width" value_min="0" value_max="1" value_default="0">
          <param_morph/>
        </param>
      </mesh>
    </linden_avatar>""")
    skeleton = parse_linden_skeleton("""<linden_skeleton num_bones="2">
      <bone name="mRoot" pos="0 0 0" support="base">
        <bone name="mHead" pos="0 0 0" pivot="0 0 0" support="base"/>
      </bone>
    </linden_skeleton>""")
    base = np.asarray([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])

    def make_asset(name, filename, morph, delta):
        return MeshAsset(
            name=name, positions=base.copy(), faces=np.asarray([[0, 1, 2]]),
            morphs={morph: MorphTarget(morph, np.tile(delta, (3, 1)))},
            metadata={"mesh_file": f"avatar/meshes/{filename}"},
        )

    head = make_asset("head", "avatar_head.llm", "Smile", [0., 0., .2])
    lashes = make_asset("lashes", "avatar_eyelashes.llm", "Blink", [0., .1, 0.])
    scene = MeshScene({"head": head, "lashes": lashes})
    llm_meshes = {
        "avatar_head.llm": SimpleNamespace(
            morphs=[SimpleNamespace(name="Smile")], packed_weights=np.ones(3),
            has_weights=True, skin_joints=("mHead",),
        ),
        "avatar_eyelashes.llm": SimpleNamespace(
            morphs=[SimpleNamespace(name="Blink")], packed_weights=np.ones(3),
            has_weights=True, skin_joints=("mHead",),
        ),
    }

    result = deform_linden_scene_llm_appearance(
        definition, skeleton, llm_meshes, scene,
        {"Smile": .5, "Blink": 1.0},
    )
    np.testing.assert_allclose(result["head"], base + [0., 0., .1])
    np.testing.assert_allclose(result["lashes"], base + [0., .1, 0.])
    np.testing.assert_allclose(head.positions, base)
    np.testing.assert_allclose(lashes.positions, base)



def test_llm_mesh_lookup_rejects_duplicate_basenames_in_different_directories():
    import pytest
    from core.sl.morph_binding import resolve_linden_morph_bindings

    definition = parse_linden_avatar_lad("""<linden_avatar>
      <mesh file_name="avatar_head.llm">
        <param id="10" name="Smile" value_min="0" value_max="1" value_default="0">
          <param_morph/>
        </param>
      </mesh>
    </linden_avatar>""")
    mesh = SimpleNamespace(morphs=[SimpleNamespace(name="Smile")])

    with pytest.raises(ValueError, match="both resolve to 'avatar_head.llm'"):
        resolve_linden_morph_bindings(
            definition,
            {
                "official/avatar_head.llm": mesh,
                "custom/avatar_head.llm": mesh,
            },
        )
