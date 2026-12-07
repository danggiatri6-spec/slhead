"""Small FastAPI bridge for the native Linden head preview core.

The service accepts the official source trio (one base .llm, avatar_lad.xml,
avatar_skeleton.xml), retains source data per session, and evaluates real
avatar_lad Morph records. It deliberately does not synthesize missing targets.
"""
from __future__ import annotations

from dataclasses import dataclass
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from core.sl.avatar_lad_xml import parse_linden_avatar_lad
from core.sl.llm import parse_llm
from core.sl.morph_binding import (
    apply_linden_morph_parameters,
    resolve_linden_morph_bindings,
)
from core.sl.skeleton_xml import parse_linden_skeleton


MAX_UPLOAD_BYTES = 64 * 1024 * 1024
app = FastAPI(title="SLHead Studio API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type"],
)


@dataclass
class PreviewSession:
    mesh_file: str
    llm_mesh: object
    asset: object
    avatar_definition: object
    skeleton: object
    bindings: tuple


SESSIONS: dict[str, PreviewSession] = {}


class MorphUpdate(BaseModel):
    values: dict[int, float] = Field(default_factory=dict)
    sex: str = Field(default="both", pattern="^(both|male|female)$")


async def _read_upload(upload: UploadFile, expected_suffix: str) -> bytes:
    name = (upload.filename or "").lower()
    if not name.endswith(expected_suffix):
        raise HTTPException(415, f"Expected a {expected_suffix} file")
    data = await upload.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Upload exceeds 64 MiB limit")
    if not data:
        raise HTTPException(400, "Uploaded file is empty")
    return data


def _payload(session: PreviewSession, values: dict[int, float], sex: str) -> dict:
    positions = apply_linden_morph_parameters(
        session.asset, session.bindings, values,
        mesh_file=session.mesh_file, sex=sex,
    )
    return {
        "positions": positions.tolist(),
        "faces": session.llm_mesh.faces.tolist(),
        "uvs": session.llm_mesh.tex_coords.tolist(),
        "vertex_count": int(len(positions)),
        "face_count": int(len(session.llm_mesh.faces)),
    }


@app.get("/api/health")
def health() -> dict:
    return {"ok": True, "engine": "native-llm", "sessions": len(SESSIONS)}


@app.post("/api/sessions")
async def create_session(
    mesh: UploadFile = File(...),
    avatar_lad: UploadFile = File(...),
    skeleton: UploadFile = File(...),
) -> dict:
    mesh_bytes, lad_bytes, skeleton_bytes = await _read_upload(mesh, ".llm"), await _read_upload(avatar_lad, ".xml"), await _read_upload(skeleton, ".xml")
    try:
        llm_mesh = parse_llm(mesh_bytes)
        if llm_mesh.is_lod or llm_mesh.positions is None:
            raise ValueError("Preview requires a base .llm mesh, not an LOD file")
        mesh_file = (mesh.filename or "avatar_head.llm").replace("\\", "/").rsplit("/", 1)[-1]
        asset = llm_mesh.to_mesh_asset(mesh_file)
        definition = parse_linden_avatar_lad(lad_bytes)
        rig = parse_linden_skeleton(skeleton_bytes)
        resolution = resolve_linden_morph_bindings(definition, {mesh_file: llm_mesh})
        bindings = resolution.by_mesh.get(mesh_file, ())
        directly_editable = {
            p.parameter_id for p in definition.parameters
            if p.kind == "morph" and p.mesh_file and p.mesh_file.replace("\\", "/").rsplit("/", 1)[-1] == mesh_file
        }
        available_ids = {item.parameter_id for item in bindings}
        missing_direct = sorted(directly_editable - available_ids)
        if missing_direct:
            # Missing targets remain visible as diagnostics, never fake sliders.
            pass
        session = PreviewSession(mesh_file, llm_mesh, asset, definition, rig, bindings)
    except Exception as exc:
        raise HTTPException(422, f"Cannot initialize Linden preview: {exc}") from exc

    session_id = str(uuid4())
    SESSIONS[session_id] = session
    parameters = [
        {
            "id": item.parameter_id,
            "name": item.parameter_name,
            "label": next((p.label for p in definition.parameters if p.parameter_id == item.parameter_id and p.name == item.parameter_name), item.parameter_name),
            "group": item.edit_group,
            "minimum": item.minimum,
            "maximum": item.maximum,
            "default": item.default,
            "sex": item.sex,
        }
        for item in bindings
    ]
    defaults = {item.parameter_id: item.default for item in bindings}
    return {
        "session_id": session_id,
        "mesh_file": mesh_file,
        "parameters": parameters,
        "missing_morphs": [{"mesh": m, "name": n} for m, n in resolution.missing_morphs],
        "missing_meshes": [{"parameter": p, "mesh": m} for p, m in resolution.missing_meshes],
        "preview": _payload(session, defaults, "both"),
        "skeleton_bones": len(rig.bones),
        "note": "Preview uses real vertex Morph records. Skinning and Viewer upload acceptance are separate validation stages.",
    }


@app.post("/api/sessions/{session_id}/morphs")
def update_morphs(session_id: str, update: MorphUpdate) -> dict:
    session = SESSIONS.get(session_id)
    if session is None:
        raise HTTPException(404, "Preview session not found")
    allowed = {item.parameter_id for item in session.bindings}
    unknown = set(update.values) - allowed
    if unknown:
        raise HTTPException(422, f"Unknown or unavailable Morph parameter IDs: {sorted(unknown)}")
    try:
        return _payload(session, update.values, update.sex)
    except Exception as exc:
        raise HTTPException(422, f"Morph evaluation failed: {exc}") from exc


@app.delete("/api/sessions/{session_id}")
def delete_session(session_id: str) -> dict:
    if SESSIONS.pop(session_id, None) is None:
        raise HTTPException(404, "Preview session not found")
    return {"deleted": True}
