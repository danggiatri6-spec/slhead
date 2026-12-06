"""Inspection-oriented COLLADA importer for mesh geometry and skin controllers.

This module intentionally rejects ambiguous geometry/controller layouts rather than
silently corrupting vertex correspondence. It is not yet a lossless COLLADA round-trip
implementation.
"""
from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np

from core.asset.model import Joint, MeshAsset, Skeleton, SkinWeights


class ColladaImportError(ValueError):
    pass


def _tag(element: ET.Element) -> str:
    return element.tag.rsplit("}", 1)[-1]


def _children(element: ET.Element, name: str) -> list[ET.Element]:
    return [child for child in element if _tag(child) == name]


def _first(element: ET.Element, name: str) -> ET.Element | None:
    return next((child for child in element if _tag(child) == name), None)


def _floats(element: ET.Element | None) -> list[float]:
    if element is None or element.text is None:
        return []
    try:
        return [float(value) for value in element.text.split()]
    except ValueError as exc:
        raise ColladaImportError("Invalid numeric array in DAE") from exc


def _resolve_source(mesh: ET.Element, source_id: str) -> tuple[list[float], int]:
    source = next((e for e in _children(mesh, "source") if e.get("id") == source_id.lstrip("#")), None)
    if source is None:
        raise ColladaImportError(f"Missing geometry source {source_id}")
    array = _first(source, "float_array")
    values = _floats(array)
    accessor = next((e for e in source.iter() if _tag(e) == "accessor"), None)
    stride = int(accessor.get("stride", "1")) if accessor is not None else 1
    if stride < 1 or len(values) % stride:
        raise ColladaImportError(f"Invalid source stride/data for {source_id}")
    return values, stride


def _parse_geometry(root: ET.Element) -> tuple[str, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, int]:
    geometries = [e for e in root.iter() if _tag(e) == "geometry"]
    if not geometries:
        raise ColladaImportError("No COLLADA geometry found")
    geometry = geometries[0]
    mesh = _first(geometry, "mesh")
    if mesh is None:
        raise ColladaImportError("First geometry has no mesh")
    vertices = _first(mesh, "vertices")
    if vertices is None:
        raise ColladaImportError("Geometry has no vertices element")
    pos_input = next((e for e in _children(vertices, "input") if e.get("semantic") == "POSITION"), None)
    if pos_input is None:
        raise ColladaImportError("VERTEX source has no POSITION input")
    positions_flat, pos_stride = _resolve_source(mesh, pos_input.get("source", ""))
    if pos_stride < 3:
        raise ColladaImportError("Position source stride must be at least 3")
    positions = np.asarray(positions_flat, dtype=np.float64).reshape(-1, pos_stride)[:, :3]

    primitive = next((e for e in mesh if _tag(e) in {"triangles", "polylist"}), None)
    if primitive is None:
        raise ColladaImportError("Only triangles and polylist primitives are currently supported")
    inputs = _children(primitive, "input")
    offsets = [int(e.get("offset", "0")) for e in inputs]
    tuple_width = max(offsets, default=0) + 1
    vertex_input = next((e for e in inputs if e.get("semantic") == "VERTEX"), None)
    if vertex_input is None:
        raise ColladaImportError("Primitive has no VERTEX input")
    vertex_offset = int(vertex_input.get("offset", "0"))
    raw_p = _floats(_first(primitive, "p"))
    if len(raw_p) % tuple_width:
        raise ColladaImportError("Primitive index stream has invalid tuple width")
    tuples = np.asarray(raw_p, dtype=np.int64).reshape(-1, tuple_width)
    vertex_indices = tuples[:, vertex_offset]
    if vertex_indices.size and (vertex_indices.min() < 0 or vertex_indices.max() >= len(positions)):
        raise ColladaImportError("Primitive references an out-of-range vertex")

    uv_input = next((e for e in inputs if e.get("semantic") == "TEXCOORD" and e.get("set", "0") == "0"), None)
    corner_uv_indices = tuples[:, int(uv_input.get("offset", "0"))] if uv_input is not None else None
    if _tag(primitive) == "triangles":
        if len(vertex_indices) % 3:
            raise ColladaImportError("Triangle index count is not divisible by 3")
        faces = vertex_indices.reshape(-1, 3)
        face_uv_indices = corner_uv_indices.reshape(-1, 3) if corner_uv_indices is not None else None
    else:
        vcount = np.asarray(_floats(_first(primitive, "vcount")), dtype=np.int64)
        faces_list, uv_faces_list, cursor = [], [], 0
        for count in vcount:
            polygon = vertex_indices[cursor:cursor + count]
            uv_polygon = corner_uv_indices[cursor:cursor + count] if corner_uv_indices is not None else None
            if len(polygon) != count or count < 3:
                raise ColladaImportError("Invalid polylist vcount")
            for i in range(1, count - 1):
                faces_list.append([polygon[0], polygon[i], polygon[i + 1]])
                if uv_polygon is not None:
                    uv_faces_list.append([uv_polygon[0], uv_polygon[i], uv_polygon[i + 1]])
            cursor += count
        if cursor != len(vertex_indices):
            raise ColladaImportError("polylist vcount does not consume index stream")
        faces = np.asarray(faces_list, dtype=np.int64)
        face_uv_indices = np.asarray(uv_faces_list, dtype=np.int64) if corner_uv_indices is not None else None

    uvs = None
    if uv_input is not None:
        uv_values, uv_stride = _resolve_source(mesh, uv_input.get("source", ""))
        if uv_stride < 2:
            raise ColladaImportError("UV source stride must be at least 2")
        uv_array = np.asarray(uv_values, dtype=np.float64).reshape(-1, uv_stride)[:, :2]
        # DAE UV indices may be split at seams; preserve the source UV table here.
        uvs = uv_array

    if face_uv_indices is not None and uvs is not None and face_uv_indices.size and face_uv_indices.max() >= len(uvs):
        raise ColladaImportError("Primitive references an out-of-range UV index")
    return geometry.get("name") or geometry.get("id") or "DAE Mesh", positions, faces, uvs, face_uv_indices, len(geometries)


def _parse_skin(root: ET.Element, vertex_count: int) -> tuple[Skeleton, SkinWeights] | None:
    controllers = [e for e in root.iter() if _tag(e) == "controller"]
    if not controllers:
        return None
    skin = _first(controllers[0], "skin")
    if skin is None:
        return None
    sources = {e.get("id"): e for e in _children(skin, "source")}

    joint_input = next((e for e in skin.iter() if _tag(e) == "input" and e.get("semantic") == "JOINT"), None)
    weight_input = next((e for e in skin.iter() if _tag(e) == "input" and e.get("semantic") == "WEIGHT"), None)
    if joint_input is None or weight_input is None:
        raise ColladaImportError("Skin controller lacks JOINT or WEIGHT input")

    def source_names(source_ref: str) -> list[str]:
        source = sources.get(source_ref.lstrip("#"))
        if source is None:
            raise ColladaImportError(f"Missing skin source {source_ref}")
        name_array = next((e for e in source if _tag(e) in {"Name_array", "IDREF_array"}), None)
        if name_array is None or name_array.text is None:
            raise ColladaImportError("Joint source has no Name_array/IDREF_array")
        return name_array.text.split()

    joint_names = source_names(joint_input.get("source", ""))
    weight_source = sources.get(weight_input.get("source", "").lstrip("#"))
    if weight_source is None:
        raise ColladaImportError("Missing weight source")
    weight_values = _floats(_first(weight_source, "float_array"))
    weights_element = _first(skin, "vertex_weights")
    if weights_element is None:
        raise ColladaImportError("Skin controller has no vertex_weights")
    inputs = _children(weights_element, "input")
    offsets = {e.get("semantic"): int(e.get("offset", "0")) for e in inputs}
    stride = max(offsets.values(), default=0) + 1
    vcount = [int(x) for x in (_first(weights_element, "vcount").text or "").split()]
    v = [int(x) for x in (_first(weights_element, "v").text or "").split()]
    if len(vcount) != vertex_count:
        raise ColladaImportError(f"Skin vertex count {len(vcount)} != geometry vertices {vertex_count}")
    influences, cursor = [], 0
    for count in vcount:
        row = []
        for _ in range(count):
            pair = v[cursor:cursor + stride]
            if len(pair) != stride:
                raise ColladaImportError("Truncated skin vertex index stream")
            ji, wi = pair[offsets["JOINT"]], pair[offsets["WEIGHT"]]
            if ji >= len(joint_names) or wi >= len(weight_values):
                raise ColladaImportError("Skin joint/weight index out of range")
            row.append((ji, weight_values[wi]))
            cursor += stride
        influences.append(row)
    if cursor != len(v):
        raise ColladaImportError("Skin index stream has trailing values")
    skeleton = Skeleton([Joint(name) for name in joint_names])
    return skeleton, SkinWeights(tuple(joint_names), influences)


def import_dae(path: str | Path) -> MeshAsset:
    """Import the first geometry and first skin controller from a COLLADA file."""
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, OSError) as exc:
        raise ColladaImportError(f"Cannot read COLLADA file: {exc}") from exc
    if _tag(root) != "COLLADA":
        raise ColladaImportError("File root is not COLLADA")
    name, positions, faces, uvs, face_uv_indices, geometry_count = _parse_geometry(root)
    parsed_skin = _parse_skin(root, len(positions))
    skeleton, skin = parsed_skin if parsed_skin else (Skeleton(), None)
    return MeshAsset(name, positions, faces, uvs, skeleton, skin,
                     metadata={"geometry_count": geometry_count, "source_format": "COLLADA",
                               "import_scope": "first geometry; triangles/polylist; first skin controller"},
                     face_uv_indices=face_uv_indices)
