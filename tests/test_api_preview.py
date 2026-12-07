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
        "avatar_head.llm": SimpleNamespace(faces=np.asarray([[0, 0, 0]]), position=(1, 2, 3), rotation_angles=(10, 20, 30), scale=(1, 1, 1)),
        "avatar_eyelashes.llm": SimpleNamespace(faces=np.asarray([[0, 0, 0]]), position=(0, 0, 0), rotation_angles=(0, 0, 0), scale=(1, 1, 1)),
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
        "position": [1, 2, 3],
        "rotation_degrees_xyz": [10, 20, 30],
        "scale": [1, 1, 1],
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



def test_default_avatar_assets_bootstrap_for_source_checkout(monkeypatch, tmp_path):
    """A source run must get a real built-in head without manual file selection."""
    class Response:
        def __init__(self, payload):
            self.payload = payload

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return self.payload

    def fake_urlopen(url, timeout):
        name = url.rsplit("/", 1)[-1]
        if name.endswith(".llm"):
            return Response(b"Linden Binary Mesh 1.0" + b"\x00" * 64)
        return Response(b"<?xml version='1.0'?><avatar/>")

    monkeypatch.setattr(api, "_DEFAULT_AVATAR_DIR", tmp_path)
    monkeypatch.setattr(api, "urlopen", fake_urlopen)

    manifest = api.default_avatar_assets()

    assert manifest["available"] is True
    assert manifest["meshes"] == [
        "avatar_head.llm",
        "avatar_eye.llm",
        "avatar_eyelashes.llm",
    ]
    assert (tmp_path / "avatar_head.llm").read_bytes().startswith(
        b"Linden Binary Mesh 1.0"
    )
    assert (tmp_path / "avatar_lad.xml").is_file()
    assert (tmp_path / "avatar_skeleton.xml").is_file()
