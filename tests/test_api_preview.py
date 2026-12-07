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
