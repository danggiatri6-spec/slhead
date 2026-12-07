from types import SimpleNamespace

import numpy as np

from apps.api import main as api


def test_payload_evaluates_every_selected_mesh_with_native_skinning(monkeypatch):
    calls = []

    def deform(definition, skeleton, llm_meshes, assets, values, *, mesh_file, sex):
        calls.append((mesh_file, dict(values), sex))
        return np.asarray([[len(calls), 0.0, 0.0]])

    def attributes(llm_mesh, bindings, values, *, definition, mesh_file, sex):
        return SimpleNamespace(tex_coords=np.asarray([[0.25, 0.75]]), normals=np.asarray([[0.0, 0.0, 1.0]]))

    monkeypatch.setattr(api, "deform_linden_llm_mesh_appearance", deform)
    monkeypatch.setattr(api, "apply_linden_morph_attributes", attributes)

    meshes = {
        "avatar_head.llm": SimpleNamespace(faces=np.asarray([[0, 0, 0]]), has_weights=True, position=(1, 2, 3), rotation_angles=(10, 20, 30), scale=(1, 1, 1)),
        "avatar_eyelashes.llm": SimpleNamespace(faces=np.asarray([[0, 0, 0]]), has_weights=False, position=(0, 0, 0), rotation_angles=(0, 0, 0), scale=(1, 1, 1)),
    }
    session = api.PreviewSession(
        llm_meshes=meshes,
        assets={name: object() for name in meshes},
        avatar_definition=object(),
        skeleton=object(),
        bindings=(),
    )

    result = api._payload(session, {80: 0.7}, "female")

    assert [item["mesh_file"] for item in result["meshes"]] == list(meshes)
    assert result["vertex_count"] == 2
    assert result["face_count"] == 2
    assert result["meshes"][0]["positions"] == [[1.0, 0.0, 0.0]]
    assert result["meshes"][1]["positions"] == [[2.0, 0.0, 0.0]]
    assert result["meshes"][0]["uvs"] == [[0.25, 0.75]]
    assert result["meshes"][0]["normals"] == [[0.0, 0.0, 1.0]]
    assert result["meshes"][0]["transform"] == {
        "position": [0.0, 0.0, 0.0],
        "rotation_degrees_xyz": [0.0, 0.0, 0.0],
        "scale": [1.0, 1.0, 1.0],
        "rotation_order": 0,
    }
    assert calls == [
        ("avatar_head.llm", {80: 0.7}, "female"),
        ("avatar_eyelashes.llm", {80: 0.7}, "female"),
    ]


def test_update_rejects_unknown_or_unavailable_visual_parameters():
    session_id = "test-session"
    api.SESSIONS[session_id] = api.PreviewSession(
        llm_meshes={},
        assets={},
        avatar_definition=object(),
        skeleton=object(),
        bindings=(),
    )
    try:
        try:
            api.update_morphs(session_id, api.MorphUpdate(values={999: 1.0}))
        except api.HTTPException as exc:
            assert exc.status_code == 422
            assert "Unknown or unavailable" in exc.detail
        else:
            raise AssertionError("unknown parameter must be rejected")
    finally:
        api.SESSIONS.pop(session_id, None)


def test_official_bundled_avatar_assets_initialize_native_preview():
    """Exercise the same multi-file import path used by the built-in Load button."""
    import asyncio
    import io
    import os

    import pytest
    from starlette.datastructures import UploadFile

    names_and_env = [
        ("avatar_head.llm", "SLHEAD_OFFICIAL_HEAD_LLM"),
        ("avatar_eye.llm", "SLHEAD_OFFICIAL_EYE_LLM"),
        ("avatar_eyelashes.llm", "SLHEAD_OFFICIAL_EYELASHES_LLM"),
        ("avatar_lad.xml", "SLHEAD_OFFICIAL_AVATAR_LAD"),
        ("avatar_skeleton.xml", "SLHEAD_OFFICIAL_SKELETON"),
    ]
    paths = [(name, os.environ.get(key)) for name, key in names_and_env]
    if any(not path or not os.path.isfile(path) for _, path in paths):
        pytest.skip("Pinned official avatar assets are only downloaded in integration CI")

    async def upload(name, path):
        with open(path, "rb") as source:
            return UploadFile(filename=name, file=io.BytesIO(source.read()))

    async def run_import():
        mesh_uploads = [await upload(name, path) for name, path in paths[:3]]
        lad_upload = await upload(*paths[3])
        skeleton_upload = await upload(*paths[4])
        return await api.create_session(mesh_uploads, lad_upload, skeleton_upload)

    result = asyncio.run(run_import())
    try:
        assert result["mesh_files"] == [
            "avatar_head.llm",
            "avatar_eye.llm",
            "avatar_eyelashes.llm",
        ]
        assert result["preview"]["meshes"]
        assert {item["mesh_file"] for item in result["preview"]["meshes"]} == set(result["mesh_files"])
        assert result["preview"]["vertex_count"] > 0
        assert result["preview"]["face_count"] > 0
        assert result["skeleton_bones"] > 0
        assert result["parameters"]
        assert all(item["positions"] for item in result["preview"]["meshes"])
    finally:
        api.delete_session(result["session_id"])



def test_vendored_official_head_assets_exist_in_source_checkout():
    """The actual Git checkout, not a CI download, contains a usable Linden Head."""
    manifest = api.default_avatar_assets()
    assert manifest["available"] is True, manifest.get("missing")
    head = api.parse_llm(api._DEFAULT_AVATAR_DIR / "avatar_head.llm")
    eyes = api.parse_llm(api._DEFAULT_AVATAR_DIR / "avatar_eye.llm")
    lashes = api.parse_llm(api._DEFAULT_AVATAR_DIR / "avatar_eyelashes.llm")
    lad = api.parse_linden_avatar_lad(api._DEFAULT_AVATAR_DIR / "avatar_lad.xml")
    skeleton = api.parse_linden_skeleton(api._DEFAULT_AVATAR_DIR / "avatar_skeleton.xml")
    assert len(head.positions) > 0 and len(head.faces) > 0
    assert len(eyes.positions) > 0 and len(lashes.positions) > 0
    assert lad.parameters
    assert skeleton.bones


def test_default_avatar_manifest_uses_vendored_assets_without_network(monkeypatch, tmp_path):
    """A source checkout must load its committed default head assets offline."""
    required = (
        "avatar_head.llm",
        "avatar_eye.llm",
        "avatar_eyelashes.llm",
        "avatar_lad.xml",
        "avatar_skeleton.xml",
    )
    for name in required:
        payload = b"Linden Binary Mesh 1.0" + bytes(64) if name.endswith(".llm") else b"<avatar/>"
        (tmp_path / name).write_bytes(payload)

    def no_network(*args, **kwargs):
        raise AssertionError("default avatar loading must not access the network")

    monkeypatch.setattr(api, "_DEFAULT_AVATAR_DIR", tmp_path)
    monkeypatch.setattr(api, "urlopen", no_network, raising=False)

    manifest = api.default_avatar_assets()

    assert manifest["available"] is True
    assert manifest["meshes"] == [
        "avatar_head.llm",
        "avatar_eye.llm",
        "avatar_eyelashes.llm",
    ]
    assert manifest["avatar_lad"] == "avatar_lad.xml"
    assert manifest["skeleton"] == "avatar_skeleton.xml"


def test_vendored_default_head_morph_controls_change_real_vertex_positions():
    """The committed default avatar must expose at least one working face Morph."""
    import asyncio
    import io

    from starlette.datastructures import UploadFile

    root = api._DEFAULT_AVATAR_DIR

    async def load_upload(name):
        return UploadFile(filename=name, file=io.BytesIO((root / name).read_bytes()))

    async def create_default_session():
        meshes = [
            await load_upload("avatar_head.llm"),
            await load_upload("avatar_eye.llm"),
            await load_upload("avatar_eyelashes.llm"),
        ]
        lad = await load_upload("avatar_lad.xml")
        skeleton = await load_upload("avatar_skeleton.xml")
        return await api.create_session(meshes, lad, skeleton)

    result = asyncio.run(create_default_session())
    session_id = result["session_id"]
    try:
        assert result["preview"]["vertex_count"] > 0
        assert result["parameters"], "Bundled avatar must expose editable Morph controls"
        original = {
            item["mesh_file"]: np.asarray(item["positions"], dtype=float)
            for item in result["preview"]["meshes"]
        }

        changed_parameter = None
        for parameter in result["parameters"]:
            candidate_value = (
                parameter["maximum"]
                if abs(parameter["maximum"] - parameter["default"]) > 1e-8
                else parameter["minimum"]
            )
            if abs(candidate_value - parameter["default"]) <= 1e-8:
                continue
            updated = api.update_morphs(
                session_id,
                api.MorphUpdate(values={parameter["id"]: candidate_value}),
            )
            updated_positions = {
                item["mesh_file"]: np.asarray(item["positions"], dtype=float)
                for item in updated["meshes"]
            }
            target = parameter["mesh_file"]
            if target in original and not np.allclose(
                original[target], updated_positions[target], rtol=1e-7, atol=1e-9,
            ):
                changed_parameter = parameter
                break

        assert changed_parameter is not None, (
            "No built-in Linden Morph slider changed the actual preview vertices"
        )
    finally:
        api.delete_session(session_id)
