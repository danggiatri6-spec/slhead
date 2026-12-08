from pathlib import Path
from core.collada import export_dae, import_dae

FIXTURES = Path(__file__).parent / "fixtures"


def test_import_minimal_rigged_dae():
    asset = import_dae(FIXTURES / "minimal_rigged.dae")
    assert asset.positions.shape == (3, 3)
    assert asset.faces.tolist() == [[0, 1, 2]]
    assert asset.uvs.shape == (3, 2)
    assert asset.face_uv_indices.tolist() == [[0, 1, 2]]
    assert asset.skeleton.joint_names == ("mRoot", "mHead")
    assert asset.skeleton.joints[0].parent is None
    assert asset.skeleton.joints[1].parent == "mRoot"
    assert asset.skeleton.joints[0].inverse_bind_matrix == (1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    assert asset.skeleton.joints[1].inverse_bind_matrix == asset.skeleton.joints[0].inverse_bind_matrix
    assert asset.skeleton.joints[0].bind_transform == (1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    assert asset.skeleton.joints[1].bind_transform[12:15] == (0.125, 0.25, 0.5)
    assert asset.bind_shape_matrix == asset.skeleton.joints[0].inverse_bind_matrix
    assert asset.skin is not None
    assert asset.skin.validate(3) == []


def test_uv_seam_keeps_distinct_corner_uvs_for_same_position():
    asset = import_dae(FIXTURES / "uv_seam.dae")
    assert asset.faces.tolist() == [[0, 1, 2], [0, 2, 3]]
    assert asset.face_uv_indices.tolist() == [[0, 1, 2], [3, 2, 1]]
    # Position vertex 0 uses two different UV entries on adjacent faces.
    assert asset.face_uv_indices[0, 0] != asset.face_uv_indices[1, 0]
    assert asset.uvs[asset.face_uv_indices[0, 0]].tolist() == [0.0, 0.0]
    assert asset.uvs[asset.face_uv_indices[1, 0]].tolist() == [0.25, 0.25]


def test_rigged_dae_export_import_round_trip(tmp_path):
    original = import_dae(FIXTURES / "minimal_rigged.dae")
    output = tmp_path / "round-trip.dae"
    export_dae(original, output)
    restored = import_dae(output)

    assert restored.positions.tolist() == original.positions.tolist()
    assert restored.faces.tolist() == original.faces.tolist()
    assert restored.uvs.tolist() == original.uvs.tolist()
    assert restored.face_uv_indices.tolist() == original.face_uv_indices.tolist()
    assert restored.skeleton.joint_names == original.skeleton.joint_names
    assert [j.parent for j in restored.skeleton.joints] == [j.parent for j in original.skeleton.joints]
    assert [j.inverse_bind_matrix for j in restored.skeleton.joints] == [
        j.inverse_bind_matrix for j in original.skeleton.joints
    ]
    assert [j.bind_transform for j in restored.skeleton.joints] == [
        j.bind_transform for j in original.skeleton.joints
    ]
    assert restored.bind_shape_matrix == original.bind_shape_matrix
    assert restored.skin.vertex_influences == original.skin.vertex_influences


def test_import_rejects_negative_skin_indices(tmp_path):
    source = (FIXTURES / "minimal_rigged.dae").read_text()
    source = source.replace("<v>1 0 0 1 1 2 1 0</v>", "<v>-1 0 0 1 1 2 1 0</v>")
    path = tmp_path / "negative-index.dae"
    path.write_text(source)
    import pytest
    from core.collada import ColladaImportError
    with pytest.raises(ColladaImportError, match="index out of range"):
        import_dae(path)


def test_import_selects_controller_matching_first_geometry(tmp_path):
    source = (FIXTURES / "minimal_rigged.dae").read_text()
    source = source.replace(
        "<library_controllers>",
        '<library_controllers><controller id="unrelated"><skin source="#other-geometry"/></controller>',
        1,
    )
    path = tmp_path / "multiple-controllers.dae"
    path.write_text(source)
    asset = import_dae(path)
    assert asset.skin is not None
    assert asset.skeleton.joint_names == ("mRoot", "mHead")


def test_import_rejects_missing_vertex_weight_streams(tmp_path):
    source = (FIXTURES / "minimal_rigged.dae").read_text()
    source = source.replace("<vcount>1 2 1</vcount>", "")
    path = tmp_path / "missing-vcount.dae"
    path.write_text(source)
    import pytest
    from core.collada import ColladaImportError
    with pytest.raises(ColladaImportError, match="vcount"):
        import_dae(path)



def test_import_converts_z_up_geometry_and_bind_pose_to_canonical_y_up_meters(tmp_path):
    source = (FIXTURES / "minimal_rigged.dae").read_text()
    source = source.replace(
        'version="1.4.1">',
        'version="1.4.1"><asset><unit meter="0.01" name="centimeter"/><up_axis>Z_UP</up_axis></asset>',
        1,
    )
    path = tmp_path / "z-up-centimeter.dae"
    path.write_text(source)

    asset = import_dae(path)
    assert asset.metadata["source_up_axis"] == "Z_UP"
    assert asset.metadata["source_unit_meter"] == 0.01
    assert asset.metadata["canonical_up_axis"] == "Y_UP"
    assert asset.metadata["canonical_unit"] == "meter"
    assert asset.positions.tolist() == [
        [0.0, 0.0, 0.0],
        [0.01, 0.0, 0.0],
        [0.0, 0.0, -0.01],
    ]
    assert asset.skeleton.joints[1].bind_transform[12:15] == (
        0.00125, 0.005, -0.0025,
    )
    assert asset.bind_shape_matrix == asset.skeleton.joints[0].inverse_bind_matrix
