from pathlib import Path
import copy
import xml.etree.ElementTree as ET

from core.collada import import_dae_scene

FIXTURES = Path(__file__).parent / "fixtures"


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
    assert scene["geometry"].skin is not None
    assert scene["geometry"].skeleton.joint_names == ("mRoot", "mHead")
    assert scene["eye-geometry"].skin is None
    assert scene["eye-geometry"].skeleton.joints == []
    assert scene["eye-geometry"].positions.shape == (3, 3)


def test_import_scene_matches_multiple_controllers_by_geometry_source(tmp_path):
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
    path = tmp_path / "multi-rigged-geometry.dae"
    source.write(path, encoding="utf-8", xml_declaration=True)
    scene = import_dae_scene(path)
    assert scene["geometry"].skin is not None
    assert scene["teeth-geometry"].skin is not None
    assert scene["geometry"].skin.vertex_influences == scene["teeth-geometry"].skin.vertex_influences
    assert scene["geometry"].skeleton.joint_names == scene["teeth-geometry"].skeleton.joint_names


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