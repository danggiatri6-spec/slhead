"""Optional integration test against an official, pinned Second Life Viewer LLM asset."""
import os

import pytest
import numpy as np

from core.sl.llm import parse_llm
from core.sl.skin_weights import build_linden_expanded_joint_pairs


def test_official_viewer_head_llm_parses():
    path = os.environ.get("SLHEAD_OFFICIAL_HEAD_LLM")
    if not path:
        pytest.skip("Official Viewer LLM integration asset is not configured")
    mesh = parse_llm(path)
    assert mesh.positions is not None
    assert len(mesh.positions) > 500
    assert len(mesh.faces) > 500
    assert len(mesh.morphs) > 50
    assert "Big_Ears" in {morph.name for morph in mesh.morphs}
    assert "mHead" in mesh.skin_joints



def test_official_head_skin_weight_layout_is_validated_by_main_integration():
    path = os.environ.get("SLHEAD_OFFICIAL_HEAD_LLM")
    if not path:
        pytest.skip("Official Viewer LLM integration asset is not configured")
    mesh = parse_llm(path)
    assert set(mesh.skin_joints) == {"mHead", "mNeck"}
    expanded_pairs = (("mNeck", "mHead"), ("mHead", None))
    skin = mesh.to_skin_weights(expanded_pairs)
    assert skin.validate(len(mesh.positions)) == []
    assert any(len(row) == 2 for row in skin.vertex_influences)
    asset = mesh.to_mesh_asset("official head", expanded_joint_pairs=expanded_pairs)
    assert asset.skin is not None
    assert asset.skin.validate(len(asset.positions)) == []


def test_official_head_uses_viewer_pivot_skinning_pipeline():
    skeleton_path = os.environ.get("SLHEAD_OFFICIAL_SKELETON")
    llm_path = os.environ.get("SLHEAD_OFFICIAL_HEAD_LLM")
    if not skeleton_path or not llm_path:
        pytest.skip("Official Viewer skeleton and head LLM integration assets are not configured")

    from core.sl.skeleton_xml import parse_linden_skeleton
    from core.sl.joint_transforms import evaluate_linden_joint_world_transforms
    from core.sl.skin_matrices import build_linden_skinning_matrices
    from core.skin.skinning import deform_with_skin_matrices

    skeleton = parse_linden_skeleton(skeleton_path)
    mesh = parse_llm(llm_path)
    asset = mesh.to_mesh_asset(
        "official avatar head",
        expanded_joint_pairs=build_linden_expanded_joint_pairs(
            skeleton, mesh.skin_joints,
        ),
    )
    assert asset.skin is not None
    assert asset.skin.validate(len(asset.positions)) == []

    world = evaluate_linden_joint_world_transforms(skeleton)
    matrices = build_linden_skinning_matrices(
        skeleton, world, asset.skin.joint_names,
    )
    assert set(matrices) == {"mHead", "mNeck"}
    deformed = deform_with_skin_matrices(asset, matrices)
    assert deformed.shape == asset.positions.shape
    assert np.isfinite(deformed).all()


def test_official_head_packed_weights_fit_viewer_render_palette():
    skeleton_path = os.environ.get("SLHEAD_OFFICIAL_SKELETON")
    llm_path = os.environ.get("SLHEAD_OFFICIAL_HEAD_LLM")
    if not skeleton_path or not llm_path:
        pytest.skip("Official Viewer skeleton and head LLM integration assets are not configured")

    from core.sl.skeleton_xml import parse_linden_skeleton
    from core.sl.joint_transforms import evaluate_linden_joint_world_transforms
    from core.sl.viewer_joint_palette import build_linden_viewer_joint_palette
    from core.skin.skinning import deform_with_linden_packed_weights

    skeleton = parse_linden_skeleton(skeleton_path)
    mesh = parse_llm(llm_path)
    world = evaluate_linden_joint_world_transforms(skeleton)
    palette = build_linden_viewer_joint_palette(
        skeleton, world, mesh.skin_joints,
    )
    assert len(palette) >= len(mesh.skin_joints)

    packed = mesh.packed_weights
    assert packed is not None
    indices = np.floor(packed).astype(np.int64)
    fractions = packed - indices
    assert indices.min() >= 0
    assert indices.max() < len(palette)
    interpolated = fractions > 1e-7
    assert np.all(indices[interpolated] + 1 < len(palette))

    deformed = deform_with_linden_packed_weights(
        mesh.positions, packed,
        [entry.matrix_column_major for entry in palette],
    )
    assert deformed.shape == mesh.positions.shape
    assert np.isfinite(deformed).all()



def test_official_head_avatar_lad_morphs_resolve_to_native_llm_records():
    lad_path = os.environ.get("SLHEAD_OFFICIAL_AVATAR_LAD")
    llm_path = os.environ.get("SLHEAD_OFFICIAL_HEAD_LLM")
    if not lad_path or not llm_path:
        pytest.skip("Official Viewer avatar_lad and head LLM assets are not configured")

    from core.sl.avatar_lad_xml import parse_linden_avatar_lad
    from core.sl.morph_binding import resolve_linden_morph_bindings

    definition = parse_linden_avatar_lad(lad_path)
    mesh = parse_llm(llm_path)
    resolution = resolve_linden_morph_bindings(
        definition,
        {"avatar_head.llm": mesh},
        mesh_files={"avatar_head.llm"},
    )

    assert resolution.bindings
    assert not resolution.missing_meshes
    assert not resolution.missing_morphs
    assert any(binding.morph_name == "Big_Ears" for binding in resolution.bindings)
    asset = mesh.to_mesh_asset("official avatar head")
    assert all(binding.morph_name in asset.morphs for binding in resolution.bindings)


@pytest.mark.parametrize("env_name,mesh_file", [
    ("SLHEAD_OFFICIAL_HAIR_LLM", "avatar_hair.llm"),
    ("SLHEAD_OFFICIAL_EYELASHES_LLM", "avatar_eyelashes.llm"),
    ("SLHEAD_OFFICIAL_EYE_LLM", "avatar_eye.llm"),
    ("SLHEAD_OFFICIAL_UPPER_BODY_LLM", "avatar_upper_body.llm"),
    ("SLHEAD_OFFICIAL_LOWER_BODY_LLM", "avatar_lower_body.llm"),
    ("SLHEAD_OFFICIAL_SKIRT_LLM", "avatar_skirt.llm"),
])
def test_official_viewer_body_and_auxiliary_meshes_parse_and_skin(env_name, mesh_file):
    path = os.environ.get(env_name)
    if not path:
        pytest.skip(f"Official Viewer {mesh_file} integration asset is not configured")

    from core.sl.skeleton_xml import parse_linden_skeleton
    from core.sl.joint_transforms import evaluate_linden_joint_world_transforms
    from core.sl.viewer_joint_palette import build_linden_viewer_joint_palette
    from core.skin.skinning import deform_with_linden_packed_weights

    mesh = parse_llm(path)
    assert not mesh.is_lod
    assert mesh.positions is not None and len(mesh.positions) > 0
    assert mesh.faces.ndim == 2 and mesh.faces.shape[1] == 3
    assert mesh.tex_coords is not None and mesh.tex_coords.shape == (len(mesh.positions), 2)
    assert mesh.morphs, f"{mesh_file} should preserve its native Morph records"
    if not mesh.has_weights:
        return

    assert mesh.packed_weights is not None
    assert len(mesh.packed_weights) == len(mesh.positions)
    skeleton_path = os.environ.get("SLHEAD_OFFICIAL_SKELETON")
    assert skeleton_path, "Official skeleton is required for weighted mesh validation"
    skeleton = parse_linden_skeleton(skeleton_path)
    world = evaluate_linden_joint_world_transforms(skeleton)
    palette = build_linden_viewer_joint_palette(skeleton, world, mesh.skin_joints)
    assert palette
    packed = mesh.packed_weights
    slots = np.floor(packed).astype(np.int64)
    assert np.all(slots >= 0)
    assert np.all(slots < len(palette))
    fractional = (packed - slots) > 1e-7
    assert np.all(slots[fractional] + 1 < len(palette))
    deformed = deform_with_linden_packed_weights(
        mesh.positions, packed, [entry.matrix_column_major for entry in palette],
    )
    assert deformed.shape == mesh.positions.shape
    assert np.isfinite(deformed).all()

def test_official_viewer_native_llm_scene_deforms_all_loaded_weighted_meshes():
    """Exercise the real avatar_lad -> native LLM Morph -> Viewer palette path."""
    from core.asset.scene import MeshScene
    from core.sl.avatar_lad_xml import parse_linden_avatar_lad
    from core.sl.morph_binding import deform_linden_scene_llm_appearance
    from core.sl.skeleton_xml import parse_linden_skeleton

    lad_path = os.environ.get("SLHEAD_OFFICIAL_AVATAR_LAD")
    skeleton_path = os.environ.get("SLHEAD_OFFICIAL_SKELETON")
    if not lad_path or not skeleton_path:
        pytest.skip("Official avatar_lad and skeleton assets are not configured")

    configured = (
        ("SLHEAD_OFFICIAL_HEAD_LLM", "avatar_head.llm"),
        ("SLHEAD_OFFICIAL_HAIR_LLM", "avatar_hair.llm"),
        ("SLHEAD_OFFICIAL_EYELASHES_LLM", "avatar_eyelashes.llm"),
        ("SLHEAD_OFFICIAL_EYE_LLM", "avatar_eye.llm"),
        ("SLHEAD_OFFICIAL_UPPER_BODY_LLM", "avatar_upper_body.llm"),
        ("SLHEAD_OFFICIAL_LOWER_BODY_LLM", "avatar_lower_body.llm"),
        ("SLHEAD_OFFICIAL_SKIRT_LLM", "avatar_skirt.llm"),
    )
    llm_meshes = {}
    scene_assets = {}
    for env_name, mesh_file in configured:
        path = os.environ.get(env_name)
        if not path:
            continue
        mesh = parse_llm(path)
        if not mesh.has_weights or mesh.packed_weights is None:
            continue
        asset = mesh.to_mesh_asset(mesh_file)
        asset.metadata["mesh_file"] = mesh_file
        llm_meshes[mesh_file] = mesh
        scene_assets[mesh_file.removesuffix(".llm")] = asset

    if not scene_assets:
        pytest.skip("No configured official weighted base meshes are available")
    assert "avatar_head" in scene_assets, "The official weighted head must be in the scene"

    definition = parse_linden_avatar_lad(lad_path)
    skeleton = parse_linden_skeleton(skeleton_path)
    source_positions = {
        key: asset.positions.copy() for key, asset in scene_assets.items()
    }
    scene = MeshScene(scene_assets)

    results = deform_linden_scene_llm_appearance(
        definition, skeleton, llm_meshes, scene, {},
    )

    assert set(results) == set(scene_assets)
    for geometry_id, result in results.items():
        original = source_positions[geometry_id]
        assert result.shape == original.shape, geometry_id
        assert np.isfinite(result).all(), geometry_id
        np.testing.assert_array_equal(
            scene_assets[geometry_id].positions, original,
            err_msg=f"{geometry_id} source positions were mutated",
        )

    # Prove that a real avatar_lad visual parameter changes its owning mesh,
    # rather than merely proving that the base meshes can be skinned.
    from core.sl.morph_binding import resolve_linden_morph_bindings

    resolution = resolve_linden_morph_bindings(
        definition, llm_meshes, mesh_files=set(
            asset.metadata["mesh_file"] for asset in scene_assets.values()
        ),
    )
    geometry_by_file = {
        asset.metadata["mesh_file"]: geometry_id
        for geometry_id, asset in scene_assets.items()
    }
    driven_parameter_ids = {
        driven.parameter_id
        for parameter in definition.parameters
        if parameter.kind == "driver"
        for driven in parameter.driven_parameters
    }
    candidate = None
    for binding in resolution.bindings:
        if binding.parameter_id in driven_parameter_ids:
            continue
        geometry_id = geometry_by_file.get(binding.mesh_file)
        if geometry_id is None or binding.maximum <= binding.minimum:
            continue
        morph = scene_assets[geometry_id].morphs[binding.morph_name]
        if np.any(np.abs(morph.deltas) > 1e-12):
            candidate = (binding, geometry_id)
            break

    assert candidate is not None, "Official weighted meshes must expose a non-zero bound Morph"
    binding, target_geometry = candidate
    changed_value = (
        binding.maximum if abs(binding.maximum - binding.default) > 1e-8
        else binding.minimum
    )
    assert abs(changed_value - binding.default) > 1e-8

    changed = deform_linden_scene_llm_appearance(
        definition, skeleton, llm_meshes, scene,
        {binding.parameter_id: changed_value},
    )
    assert not np.allclose(
        changed[target_geometry], results[target_geometry],
        rtol=1e-7, atol=1e-9,
    ), (
        f"Changing {binding.parameter_name!r} did not deform "
        f"its owning mesh {target_geometry!r}"
    )
    np.testing.assert_array_equal(
        scene_assets[target_geometry].positions,
        source_positions[target_geometry],
        err_msg="Non-default Morph evaluation mutated source mesh positions",
    )


def test_official_viewer_head_lods_bind_to_shared_base_mesh():
    """Official LOD files reuse the base head vertex arrays and remap table."""
    from core.sl.llm import bind_linden_lod_mesh

    base_path = os.environ.get("SLHEAD_OFFICIAL_HEAD_LLM")
    if not base_path:
        pytest.skip("Pinned official Viewer base head mesh is not configured")
    base = parse_llm(base_path)
    assert base.positions is not None

    loaded = 0
    for level in range(1, 5):
        path = os.environ.get(f"SLHEAD_OFFICIAL_HEAD_LOD_{level}")
        if not path:
            continue
        lod = parse_llm(path, is_lod=True)
        binding = bind_linden_lod_mesh(base, lod)
        assert binding.faces.shape[1] == 3
        assert len(binding.faces) > 0
        assert int(binding.faces.max()) < len(base.positions)
        assert binding.uv_index_for_vertex(0) < len(base.tex_coords)
        loaded += 1

    assert loaded == 4, "All four official head LOD levels must be tested"


@pytest.mark.parametrize("base_env,lod_envs,expected_levels", [
    ("SLHEAD_OFFICIAL_HAIR_LLM", [
        "SLHEAD_OFFICIAL_AVATAR_HAIR_LOD_1",
        "SLHEAD_OFFICIAL_AVATAR_HAIR_LOD_2",
        "SLHEAD_OFFICIAL_AVATAR_HAIR_LOD_3",
        "SLHEAD_OFFICIAL_AVATAR_HAIR_LOD_4",
    ], 4),
    ("SLHEAD_OFFICIAL_UPPER_BODY_LLM", [
        "SLHEAD_OFFICIAL_AVATAR_UPPER_BODY_LOD_1",
        "SLHEAD_OFFICIAL_AVATAR_UPPER_BODY_LOD_2",
        "SLHEAD_OFFICIAL_AVATAR_UPPER_BODY_LOD_3",
        "SLHEAD_OFFICIAL_AVATAR_UPPER_BODY_LOD_4",
    ], 4),
    ("SLHEAD_OFFICIAL_LOWER_BODY_LLM", [
        "SLHEAD_OFFICIAL_AVATAR_LOWER_BODY_LOD_1",
        "SLHEAD_OFFICIAL_AVATAR_LOWER_BODY_LOD_2",
        "SLHEAD_OFFICIAL_AVATAR_LOWER_BODY_LOD_3",
        "SLHEAD_OFFICIAL_AVATAR_LOWER_BODY_LOD_4",
    ], 4),
    ("SLHEAD_OFFICIAL_SKIRT_LLM", [
        "SLHEAD_OFFICIAL_AVATAR_SKIRT_LOD_1",
        "SLHEAD_OFFICIAL_AVATAR_SKIRT_LOD_2",
        "SLHEAD_OFFICIAL_AVATAR_SKIRT_LOD_3",
        "SLHEAD_OFFICIAL_AVATAR_SKIRT_LOD_4",
    ], 4),
    ("SLHEAD_OFFICIAL_EYE_LLM", [
        "SLHEAD_OFFICIAL_AVATAR_EYE_LOD_1",
    ], 1),
])
def test_official_viewer_auxiliary_lods_bind_to_their_base_mesh(
    base_env, lod_envs, expected_levels,
):
    """Official body, hair and eye LODs reuse their own base mesh vertex arrays."""
    from core.sl.llm import bind_linden_lod_mesh

    base_path = os.environ.get(base_env)
    if not base_path:
        pytest.skip(f"Official base mesh {base_env} is not configured")
    base = parse_llm(base_path)
    assert base.positions is not None and base.tex_coords is not None

    loaded = 0
    for env_name in lod_envs:
        path = os.environ.get(env_name)
        if not path:
            continue
        lod = parse_llm(path, is_lod=True)
        binding = bind_linden_lod_mesh(base, lod)
        assert binding.faces.ndim == 2 and binding.faces.shape[1] == 3
        assert len(binding.faces) > 0
        assert int(binding.faces.max()) < len(base.positions)
        for vertex_index in np.unique(binding.faces):
            uv_index = binding.uv_index_for_vertex(int(vertex_index))
            assert 0 <= uv_index < len(base.tex_coords)
        loaded += 1

    assert loaded == expected_levels, (
        f"{base_env}: expected {expected_levels} official LOD files, found {loaded}"
    )
