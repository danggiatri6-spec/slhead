from pathlib import Path
import copy
import xml.etree.ElementTree as ET

from core.collada import import_dae_scene, export_dae_scene

FIXTURES = Path(__file__).parent / "fixtures"


def _two_rigged_mesh_scene_file(tmp_path):
    source = ET.parse(FIXTURES / "minimal_rigged.dae")
    root = source.getroot()
    geometry = next(e for e in root.iter() if e.tag.endswith("}geometry"))
    duplicate = copy.deepcopy(geometry)
    duplicate.set("id", "teeth-geometry")
    duplicate.set("name", "Teeth")
    root.find(".//{*}library_geometries").append(duplicate)
    controller = next(e for e in root.iter() if e.tag.endswith("}controller"))
    duplicate_controller = copy.deepcopy(controller)
    duplicate_controller.set("id", "teeth-controller")
    skin = next(e for e in duplicate_controller if e.tag.endswith("}skin"))
    skin.set("source", "#teeth-geometry")
    root.find(".//{*}library_controllers").append(duplicate_controller)
    path = tmp_path / "two-rigged-meshes.dae"
    source.write(path, encoding="utf-8", xml_declaration=True)
    return path


def test_import_scene_keeps_each_geometry_and_matching_controller(tmp_path):
    source = ET.parse(FIXTURES / "minimal_rigged.dae")
    root = source.getroot()
    geometry = next(e for e in root.iter() if e.tag.endswith("}geometry"))
    duplicate = copy.deepcopy(geometry)
    duplicate.set("id", "eye-geometry")
    duplicate.set("name", "Eye")
    root.find(".//{*}library_geometries").append(duplicate)
    path = tmp_path / "multi-geometry.dae"
    source.write(path, encoding="utf-8", xml_declaration=True)
    scene = import_dae_scene(path)
    assert len(scene) == 2
    assert scene.metadata["geometry_count"] == 2
    assert scene["head"].skin is not None
    assert scene["head"].skeleton.joint_names == ("mRoot", "mHead")
    assert scene["eye-geometry"].skin is None
    assert scene["eye-geometry"].skeleton.joints == []
    assert scene["eye-geometry"].positions.shape == (3, 3)


def test_import_scene_matches_multiple_controllers_by_geometry_source(tmp_path):
    scene = import_dae_scene(_two_rigged_mesh_scene_file(tmp_path))
    assert scene["head"].skin is not None
    assert scene["teeth-geometry"].skin is not None
    assert scene["head"].skin.vertex_influences == scene["teeth-geometry"].skin.vertex_influences
    assert scene["head"].skeleton.joint_names == scene["teeth-geometry"].skeleton.joint_names


def test_import_scene_rejects_duplicate_geometry_ids(tmp_path):
    source = ET.parse(FIXTURES / "minimal_rigged.dae")
    root = source.getroot()
    geometry = next(e for e in root.iter() if e.tag.endswith("}geometry"))
    root.find(".//{*}library_geometries").append(copy.deepcopy(geometry))
    path = tmp_path / "duplicate-geometry-id.dae"
    source.write(path, encoding="utf-8", xml_declaration=True)
    import pytest
    from core.collada import ColladaImportError
    with pytest.raises(ColladaImportError, match="Duplicate geometry id"):
        import_dae_scene(path)


def test_multi_geometry_export_import_round_trip_preserves_meshes_and_skin(tmp_path):
    original = import_dae_scene(_two_rigged_mesh_scene_file(tmp_path))
    output = tmp_path / "multi-mesh-round-trip.dae"
    export_dae_scene(original, output)
    restored = import_dae_scene(output)

    assert len(restored) == 2
    assert restored.names == original.names
    restored_by_name = {mesh.name: mesh for mesh in restored.meshes.values()}
    for geometry_id in original:
        before = original[geometry_id]
        after = restored_by_name[before.name]
        assert after.positions.tolist() == before.positions.tolist()
        assert after.faces.tolist() == before.faces.tolist()
        assert after.uvs.tolist() == before.uvs.tolist()
        assert after.face_uv_indices.tolist() == before.face_uv_indices.tolist()
        assert after.skin.vertex_influences == before.skin.vertex_influences
        assert after.skeleton.joint_names == before.skeleton.joint_names
        assert [j.parent for j in after.skeleton.joints] == [j.parent for j in before.skeleton.joints]
        assert [j.inverse_bind_matrix for j in after.skeleton.joints] == [
            j.inverse_bind_matrix for j in before.skeleton.joints
        ]
        assert [j.bind_transform for j in after.skeleton.joints] == [
            j.bind_transform for j in before.skeleton.joints
        ]
        assert after.bind_shape_matrix == before.bind_shape_matrix


def test_multi_geometry_export_rejects_different_skeletons(tmp_path):
    import pytest
    from core.asset.scene import MeshScene
    scene = import_dae_scene(_two_rigged_mesh_scene_file(tmp_path))
    scene["teeth-geometry"].skeleton.joints[1] = copy.copy(scene["teeth-geometry"].skeleton.joints[1])
    changed = scene["teeth-geometry"].skeleton.joints[1]
    from core.asset.model import Joint
    scene["teeth-geometry"].skeleton.joints[1] = Joint(
        changed.name, changed.parent, changed.inverse_bind_matrix,
        tuple([2.0] + list(changed.bind_transform[1:])),
    )
    with pytest.raises(ValueError, match="same ordered bind-pose skeleton"):
        export_dae_scene(scene, tmp_path / "should-not-export.dae")
