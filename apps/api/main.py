"""FastAPI bridge for native Linden multi-mesh, Morph and skin preview."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PurePosixPath
import io
import os
import subprocess
import shutil
import sys
import tempfile
from uuid import uuid4
import xml.etree.ElementTree as ET

import numpy as np

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from core.sl.avatar_lad_xml import parse_linden_avatar_lad
from core.sl.llm import parse_llm
from core.sl.morph_binding import (
    apply_linden_morph_attributes,
    deform_linden_llm_mesh_appearance,
    resolve_linden_morph_bindings,
)
from core.sl.skeleton_xml import parse_linden_skeleton
from core.collada import ColladaImportError, export_dae, import_dae
from core.sl.linden_rig import apply_linden_rig_to_mesh_asset


MAX_UPLOAD_BYTES = 64 * 1024 * 1024
MAX_MESHES_PER_SESSION = 12
_BUNDLE_ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[2]))
_DEFAULT_AVATAR_DIR = _BUNDLE_ROOT / "apps" / "desktop" / "assets" / "default-avatar"
_DEFAULT_MESHES = ("avatar_head.llm", "avatar_eye.llm", "avatar_eyelashes.llm")
_DEFAULT_AVATAR_DIR.mkdir(parents=True, exist_ok=True)


def _missing_default_avatar_assets() -> list[str]:
    """Return missing vendored assets; the editor never downloads avatar files at runtime."""
    required = (*_DEFAULT_MESHES, "avatar_lad.xml", "avatar_skeleton.xml")
    return [
        name for name in required
        if not (_DEFAULT_AVATAR_DIR / name).is_file()
        or (_DEFAULT_AVATAR_DIR / name).stat().st_size == 0
    ]


app = FastAPI(title="SLHead Studio API", version="0.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type"],
)


@dataclass
class PreviewSession:
    llm_meshes: dict
    assets: dict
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
    from core.sl.skeletal_distortion import evaluate_linden_skeleton_parameters
    from core.sl.joint_transforms import evaluate_linden_joint_world_transforms

    meshes = []
    for mesh_file, llm_mesh in session.llm_meshes.items():
        # Weighted LLM positions are already in avatar-root space after the
        # Viewer joint palette is applied. Applying the header mesh offset a
        # second time separates the head from the unweighted rigid parts.
        positions = deform_linden_llm_mesh_appearance(
            session.avatar_definition,
            session.skeleton,
            session.llm_meshes,
            session.assets,
            values,
            mesh_file=mesh_file,
            sex=sex,
        )
        attributes = apply_linden_morph_attributes(
            llm_mesh,
            session.bindings,
            values,
            definition=session.avatar_definition,
            mesh_file=mesh_file,
            sex=sex,
        )
        transform = {
            "position": [0.0, 0.0, 0.0] if llm_mesh.has_weights else list(llm_mesh.position),
            "rotation_degrees_xyz": [0.0, 0.0, 0.0] if llm_mesh.has_weights else list(llm_mesh.rotation_angles),
            "scale": [1.0, 1.0, 1.0] if llm_mesh.has_weights else list(llm_mesh.scale),
            "rotation_order": 0,
        }

        def append_mesh(mesh_positions, instance_id, instance_transform):
            meshes.append({
                "mesh_file": mesh_file,
                "instance_id": instance_id,
                "positions": mesh_positions.tolist(),
                "faces": llm_mesh.faces.tolist(),
                "uvs": attributes.tex_coords.tolist(),
                "normals": attributes.normals.tolist(),
                "transform": instance_transform,
                "vertex_count": int(len(mesh_positions)),
                "face_count": int(len(llm_mesh.faces)),
            })

        # The Viewer creates two rigid eye-ball mesh instances, each parented
        # to its own eye joint. The LLM file is shared, but the transforms are
        # not: mEyeLeft and mEyeRight place the two copies on the skull.
        if mesh_file == "avatar_eye.llm" and not llm_mesh.has_weights:
            local = evaluate_linden_skeleton_parameters(
                session.avatar_definition, session.skeleton, values, sex=sex,
            )
            world = evaluate_linden_joint_world_transforms(session.skeleton, local.joints)
            for joint_name in ("mEyeLeft", "mEyeRight"):
                joint = world.get(joint_name)
                if joint is None:
                    raise ValueError(f"Default eye mesh requires skeleton joint {joint_name!r}")
                matrix = np.asarray(joint.world_matrix, dtype=np.float64)
                eye_positions = positions @ matrix[:3, :3].T + matrix[:3, 3]
                append_mesh(
                    eye_positions,
                    f"{mesh_file}:{joint_name}",
                    {"position": [0.0, 0.0, 0.0], "rotation_degrees_xyz": [0.0, 0.0, 0.0], "scale": [1.0, 1.0, 1.0], "rotation_order": 0},
                )
        else:
            append_mesh(positions, mesh_file, transform)

    return {
        "meshes": meshes,
        "vertex_count": sum(item["vertex_count"] for item in meshes),
        "face_count": sum(item["face_count"] for item in meshes),
    }

@app.get("/api/health")
def health() -> dict:
    return {"ok": True, "engine": "native-llm-morph-skin", "sessions": len(SESSIONS)}


@app.get("/api/default-avatar")
def default_avatar_assets() -> dict:
    missing = _missing_default_avatar_assets()
    if missing:
        return {"available": False, "missing": missing, "meshes": []}
    return {
        "available": True,
        "meshes": list(_DEFAULT_MESHES),
        "avatar_lad": "avatar_lad.xml",
        "skeleton": "avatar_skeleton.xml",
        "asset_base": "/assets/default-avatar",
    }


@app.post("/api/sessions")
async def create_session(
    meshes: list[UploadFile] = File(...),
    avatar_lad: UploadFile = File(...),
    skeleton: UploadFile = File(...),
) -> dict:
    if not meshes or len(meshes) > MAX_MESHES_PER_SESSION:
        raise HTTPException(400, f"Select between 1 and {MAX_MESHES_PER_SESSION} base LLM meshes")
    lad_bytes = await _read_upload(avatar_lad, ".xml")
    skeleton_bytes = await _read_upload(skeleton, ".xml")
    llm_meshes = {}
    assets = {}
    try:
        definition = parse_linden_avatar_lad(lad_bytes)
        rig = parse_linden_skeleton(skeleton_bytes)
        for upload in meshes:
            raw = await _read_upload(upload, ".llm")
            mesh = parse_llm(raw)
            if mesh.is_lod or mesh.positions is None:
                raise ValueError(f"{upload.filename}: preview requires a base .llm mesh, not an LOD file")
            mesh_file = PurePosixPath((upload.filename or "avatar_head.llm").replace("\\", "/")).name
            if mesh_file in llm_meshes:
                raise ValueError(f"Duplicate mesh filename: {mesh_file}")
            llm_meshes[mesh_file] = mesh
            assets[mesh_file] = mesh.to_mesh_asset(mesh_file)

        resolution = resolve_linden_morph_bindings(definition, llm_meshes, mesh_files=set(llm_meshes))
        # A selected mesh may have no editable parameters (e.g. lashes); it
        # remains part of the rendered avatar. Missing unrelated avatar files
        # are diagnostics, not import blockers.
        session = PreviewSession(
            llm_meshes=llm_meshes,
            assets=assets,
            avatar_definition=definition,
            skeleton=rig,
            bindings=resolution.bindings,
        )
        preview = _payload(session, {}, "both")
    except Exception as exc:
        raise HTTPException(422, f"Cannot initialize native Linden avatar preview: {exc}") from exc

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
            "mesh_file": item.mesh_file,
        }
        for item in resolution.bindings
    ]
    return {
        "session_id": session_id,
        "mesh_files": list(llm_meshes),
        "parameters": parameters,
        "missing_morphs": [{"mesh": m, "name": n} for m, n in resolution.missing_morphs],
        "missing_meshes": [{"parameter": p, "mesh": m} for p, m in resolution.missing_meshes],
        "preview": preview,
        "skeleton_bones": len(rig.bones),
        "note": "Preview applies native avatar_lad skeletal distortions, LLM Morphs and Viewer packed-weight skinning. Viewer upload acceptance is not implied.",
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
        raise HTTPException(422, f"Native Morph/skin evaluation failed: {exc}") from exc


def _validate_collada_skin(dae_root: ET.Element) -> None:
    """Reject structurally incomplete or out-of-range COLLADA skin data."""
    local = lambda element: element.tag.rsplit("}", 1)[-1]
    elements = list(dae_root.iter())
    controllers = [e for e in elements if local(e) == "controller"]
    joints = [e for e in elements if local(e) == "node" and e.get("type") == "JOINT"]
    vertex_weights = [e for e in elements if local(e) == "vertex_weights"]
    if not controllers or not joints or not vertex_weights:
        raise HTTPException(422, "Export is not a rigged COLLADA file: controller, JOINT nodes or vertex_weights are missing")
    if len(joints) > 110:
        raise HTTPException(422, f"Export contains {len(joints)} joints; SL rigged mesh limit is 110")

    by_id = {e.get("id"): e for e in elements if e.get("id")}

    # A structurally valid skin controller needs a JOINT palette and one
    # inverse-bind matrix per palette entry. Merely having a vertex_weights
    # block is insufficient: viewers use these matrices to move vertices from
    # mesh bind space into each joint's bind space.
    for controller in controllers:
        skin = next((e for e in controller if local(e) == "skin"), None)
        if skin is None:
            raise HTTPException(422, "COLLADA controller is missing its skin element")
        joint_block = next((e for e in skin if local(e) == "joints"), None)
        if joint_block is None:
            raise HTTPException(422, "COLLADA skin is missing its joints palette")
        joint_inputs = {e.get("semantic"): e for e in joint_block if local(e) == "input"}
        if "JOINT" not in joint_inputs or "INV_BIND_MATRIX" not in joint_inputs:
            raise HTTPException(422, "COLLADA joints must reference JOINT and INV_BIND_MATRIX sources")

        def source_array(input_element, allowed):
            source_id = input_element.get("source", "").lstrip("#")
            source = by_id.get(source_id)
            if source is None or local(source) != "source":
                raise HTTPException(422, "COLLADA joints input references a missing source")
            array = next((e for e in source if local(e) in allowed), None)
            if array is None or not array.text:
                raise HTTPException(422, "COLLADA joints source has no data array")
            values = array.text.split()
            accessor = next((e for e in source.iter() if local(e) == "accessor"), None)
            if accessor is None:
                raise HTTPException(422, "COLLADA joints source has no accessor")
            try:
                count = int(accessor.get("count", "0"))
                stride = int(accessor.get("stride", "1"))
                array_count = int(array.get("count", str(len(values))))
            except ValueError as exc:
                raise HTTPException(422, "COLLADA joints source accessor is invalid") from exc
            if count < 1 or stride < 1 or array_count != len(values) or count * stride > len(values):
                raise HTTPException(422, "COLLADA joints source array/accessor counts are inconsistent")
            return values, count, stride

        names, palette_count, name_stride = source_array(joint_inputs["JOINT"], {"Name_array", "IDREF_array"})
        if name_stride != 1 or len(set(names[:palette_count])) != palette_count:
            raise HTTPException(422, "COLLADA joint palette contains invalid or duplicate names")
        inverse_values, inverse_count, inverse_stride = source_array(
            joint_inputs["INV_BIND_MATRIX"], {"float_array"})
        if inverse_stride != 16 or inverse_count != palette_count or len(inverse_values) < palette_count * 16:
            raise HTTPException(422, "COLLADA inverse-bind matrix count does not match its joint palette")
        try:
            matrices = [float(value) for value in inverse_values[:palette_count * 16]]
        except ValueError as exc:
            raise HTTPException(422, "COLLADA inverse-bind matrices contain non-numeric values") from exc
        import math
        if any(not math.isfinite(value) for value in matrices):
            raise HTTPException(422, "COLLADA inverse-bind matrices contain NaN or infinity")
        scene_joint_names = {node.get("sid") or node.get("name") or node.get("id")
                             for node in joints}
        missing_names = set(names[:palette_count]) - scene_joint_names
        if missing_names:
            raise HTTPException(422, "COLLADA joint palette references missing JOINT nodes: "
                                + ", ".join(sorted(missing_names)))

    for weights in vertex_weights:
        counts = next((e for e in weights if local(e) == "vcount"), None)
        packed_element = next((e for e in weights if local(e) == "v"), None)
        inputs = [e for e in weights if local(e) == "input"]
        if counts is None or not counts.text or packed_element is None or packed_element.text is None or not inputs:
            raise HTTPException(422, "Export contains incomplete COLLADA vertex skin data")
        try:
            per_vertex = [int(value) for value in counts.text.split()]
            packed = [int(value) for value in packed_element.text.split()]
            offsets = [int(e.get("offset", "0")) for e in inputs]
        except (TypeError, ValueError) as exc:
            raise HTTPException(422, "Export contains non-integer COLLADA skin indices") from exc
        if any(value < 1 for value in per_vertex):
            raise HTTPException(422, "Export contains vertices without skin weights")
        declared = weights.get("count")
        if declared is not None:
            try:
                declared_count = int(declared)
            except (TypeError, ValueError) as exc:
                raise HTTPException(422, "COLLADA vertex_weights count is not an integer") from exc
            if declared_count != len(per_vertex):
                raise HTTPException(422, "COLLADA vertex_weights count does not match vcount")
        if any(offset < 0 for offset in offsets) or len(set(offsets)) != len(offsets):
            raise HTTPException(422, "COLLADA skin inputs contain invalid offsets")
        stride = max(offsets) + 1
        if len(packed) != sum(per_vertex) * stride:
            raise HTTPException(422, "COLLADA vertex_weights index data length is inconsistent")
        if any(index < 0 for index in packed):
            raise HTTPException(422, "COLLADA skin data contains a negative index")

        semantic_inputs = {e.get("semantic"): e for e in inputs}
        if "JOINT" not in semantic_inputs or "WEIGHT" not in semantic_inputs:
            raise HTTPException(422, "COLLADA vertex_weights must reference JOINT and WEIGHT sources")
        source_limits = {}
        for semantic in ("JOINT", "WEIGHT"):
            source_ref = semantic_inputs[semantic].get("source", "").lstrip("#")
            source = by_id.get(source_ref)
            if source is None or local(source) != "source":
                raise HTTPException(422, f"COLLADA {semantic} input references a missing source")
            array = next((e for e in source if local(e) in ("Name_array", "IDREF_array", "float_array")), None)
            if array is None or not array.text:
                raise HTTPException(422, f"COLLADA {semantic} source has no data array")
            values = array.text.split()
            try:
                declared_array_count = int(array.get("count", str(len(values))))
            except (TypeError, ValueError) as exc:
                raise HTTPException(422, f"COLLADA {semantic} array count is invalid") from exc
            if declared_array_count != len(values):
                raise HTTPException(422, f"COLLADA {semantic} array count does not match its data")
            accessor = next((e for e in source.iter() if local(e) == "accessor"), None)
            try:
                accessor_count = int(accessor.get("count")) if accessor is not None else len(values)
            except (TypeError, ValueError) as exc:
                raise HTTPException(422, f"COLLADA {semantic} accessor count is invalid") from exc
            if accessor_count < 1:
                raise HTTPException(422, f"COLLADA {semantic} accessor is empty")
            source_limits[semantic] = accessor_count
            if semantic == "WEIGHT":
                try:
                    numeric = [float(value) for value in values]
                except ValueError as exc:
                    raise HTTPException(422, "COLLADA weight array contains non-numeric values") from exc
                import math
                if any(not math.isfinite(value) or value < 0 for value in numeric):
                    raise HTTPException(422, "COLLADA weight array contains invalid weights")

        joint_offset = int(semantic_inputs["JOINT"].get("offset", "0"))
        weight_offset = int(semantic_inputs["WEIGHT"].get("offset", "0"))
        cursor = 0
        for influence_count in per_vertex:
            total_weight = 0.0
            for _ in range(influence_count):
                record = packed[cursor:cursor + stride]
                cursor += stride
                if record[joint_offset] >= source_limits["JOINT"] or record[weight_offset] >= source_limits["WEIGHT"]:
                    raise HTTPException(422, "COLLADA skin index exceeds its referenced source array")
                weight_source = by_id[semantic_inputs["WEIGHT"].get("source", "").lstrip("#")]
                float_array = next(e for e in weight_source if local(e) == "float_array")
                total_weight += float(float_array.text.split()[record[weight_offset]])
            if total_weight <= 1e-8:
                raise HTTPException(422, "COLLADA vertex has zero total skin weight")


@app.post("/api/rigging/auto")
async def auto_rig_mesh(
    mesh: UploadFile = File(...),
    blender_executable: str = Form(...),
):
    """Bind an imported mesh to the bundled Linden skeleton using Blender headless."""
    filename = PurePosixPath((mesh.filename or "head.obj").replace(chr(92), "/")).name
    suffix = Path(filename).suffix.lower()
    supported = {".obj", ".fbx", ".glb", ".gltf", ".dae", ".ply", ".stl", ".blend"}
    if suffix not in supported:
        raise HTTPException(415, "Supported formats: OBJ, FBX, GLB, GLTF, DAE, PLY, STL, BLEND")
    data = await mesh.read(MAX_UPLOAD_BYTES + 1)
    if not data:
        raise HTTPException(400, "Uploaded mesh is empty")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Upload exceeds 64 MiB limit")
    blender_value = blender_executable.strip()
    if blender_value:
        blender = Path(blender_value).expanduser()
    else:
        discovered = shutil.which("blender")
        candidates = [Path(discovered)] if discovered else []
        candidates.extend([
            Path("C:/Program Files/Blender Foundation/Blender 4.5/blender.exe"),
            Path("C:/Program Files/Blender Foundation/Blender 4.4/blender.exe"),
            Path("C:/Program Files/Blender Foundation/Blender 4.3/blender.exe"),
            Path("/Applications/Blender.app/Contents/MacOS/Blender"),
            Path("/usr/bin/blender"),
        ])
        blender = next((item for item in candidates if item.is_file()), Path("blender"))
    if not blender.is_file() and not shutil.which(str(blender)):
        raise HTTPException(400, "Blender not found. Install Blender or enter the full path to blender.exe")
    worker = _BUNDLE_ROOT / "core" / "blender" / "auto_rig.py"
    skeleton = _DEFAULT_AVATAR_DIR / "avatar_skeleton.xml"
    if not worker.is_file() or not skeleton.is_file():
        raise HTTPException(500, "Bundled Linden skeleton or Blender worker is missing")
    with tempfile.TemporaryDirectory(prefix="slhead-rig-") as temp:
        source = Path(temp) / ("source" + suffix)
        output = Path(temp) / "slhead_rigged.dae"
        source.write_bytes(data)
        try:
            completed = subprocess.run(
                [str(blender), "-b", "--python", str(worker), "--",
                 str(source), str(skeleton), str(output)],
                capture_output=True, text=True, timeout=240, check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise HTTPException(504, "Blender auto-rigging timed out after 240 seconds") from exc
        if completed.returncode != 0 or not output.is_file():
            detail = (completed.stderr or completed.stdout or "Unknown Blender error")[-5000:]
            raise HTTPException(422, "Automatic Linden rigging failed: " + detail)
        try:
            provisional_payload = output.read_bytes()
            provisional_root = ET.fromstring(provisional_payload)
            _validate_collada_skin(provisional_root)
            if any(element.tag.rsplit("}", 1)[-1] == "morph" for element in provisional_root.iter()):
                raise ValueError(
                    "Blender exported COLLADA Morph controllers (shape keys), which this native "
                    "Linden rebuild path does not yet preserve; refusing to drop them silently."
                )
            provisional_asset = import_dae(output)
            geometry_count = int(provisional_asset.metadata.get("geometry_count", 0))
            if geometry_count != 1:
                raise ValueError(
                    f"Auto-rig MVP currently exports one mesh geometry; Blender produced {geometry_count}. "
                    "Import a single combined head mesh for this workflow."
                )
            linden_definition = parse_linden_skeleton(skeleton)
            native_asset = apply_linden_rig_to_mesh_asset(
                provisional_asset, linden_definition, max_joints=110,
            )
            native_output = Path(temp) / "slhead_linden_rigged.dae"
            export_dae(native_asset, native_output)
            payload = native_output.read_bytes()
            dae_root = ET.fromstring(payload)
            _validate_collada_skin(dae_root)
        except HTTPException:
            raise
        except (ColladaImportError, ET.ParseError, OSError, TypeError, ValueError) as exc:
            raise HTTPException(
                422, "Could not rebuild a native Linden COLLADA rig from Blender weights: " + str(exc),
            ) from exc
    return StreamingResponse(
        io.BytesIO(payload), media_type="model/vnd.collada+xml",
        headers={"Content-Disposition": 'attachment; filename="slhead_rigged.dae"'},
    )


@app.delete("/api/sessions/{session_id}")
def delete_session(session_id: str) -> dict:
    if SESSIONS.pop(session_id, None) is None:
        raise HTTPException(404, "Preview session not found")
    return {"deleted": True}


# Serve the compiled editor from the same process in desktop builds.
_default_assets = _BUNDLE_ROOT / "apps" / "desktop" / "assets"
if _default_assets.is_dir():
    app.mount("/assets", StaticFiles(directory=str(_default_assets)), name="assets")
_web_dist = _BUNDLE_ROOT / "apps" / "web" / "dist"
if _web_dist.is_dir():
    app.mount("/", StaticFiles(directory=str(_web_dist), html=True), name="editor")
