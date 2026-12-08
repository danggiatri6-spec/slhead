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
from core.asset.scene import MeshScene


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
        values = [float(value) for value in element.text.split()]
    except ValueError as exc:
        raise ColladaImportError("Invalid numeric array in DAE") from exc
    if not np.isfinite(values).all():
        raise ColladaImportError("Numeric arrays in DAE must contain only finite values")
    return values


def _integers(element: ET.Element | None, field: str) -> list[int]:
    if element is None or element.text is None:
        raise ColladaImportError(f"Missing {field} integer stream")
    try:
        return [int(value) for value in element.text.split()]
    except ValueError as exc:
        raise ColladaImportError(f"Invalid integer in {field} stream") from exc


def _resolve_source(mesh: ET.Element, source_id: str) -> tuple[list[float], int]:
    source = next((e for e in _children(mesh, "source") if e.get("id") == source_id.lstrip("#")), None)
    if source is None:
        raise ColladaImportError(f"Missing geometry source {source_id}")
    array = _first(source, "float_array")
    values = _floats(array)
    accessor = next((e for e in source.iter() if _tag(e) == "accessor"), None)
    stride = int(accessor.get("stride", "1")) if accessor is not None else 1
    offset = int(accessor.get("offset", "0")) if accessor is not None else 0
    count = int(accessor.get("count", "0")) if accessor is not None else 0
    if stride < 1 or offset < 0:
        raise ColladaImportError(f"Invalid source accessor for {source_id}")
    values = values[offset:offset + count * stride if count else None]
    if len(values) % stride:
        raise ColladaImportError(f"Invalid source stride/data for {source_id}")
    return values, stride


def _parse_geometry(root: ET.Element, geometry_id: str | None = None) -> tuple[str, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, int]:
    geometries = [e for e in root.iter() if _tag(e) == "geometry"]
    if not geometries:
        raise ColladaImportError("No COLLADA geometry found")
    if geometry_id is None:
        geometry = geometries[0]
    else:
        geometry = next((item for item in geometries if item.get("id") == geometry_id), None)
        if geometry is None:
            raise ColladaImportError(f"Geometry {geometry_id!r} was not found")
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



def _joint_bind_transform(node: ET.Element) -> tuple[float, ...]:
    """Read a COLLADA node's local bind transform as 16 column-major values.

    Older/minimal DAE files sometimes omit an explicit transform; COLLADA's
    default node transform is identity, which is used only for that case.
    """
    matrix = _first(node, "matrix")
    if matrix is not None:
        values = _floats(matrix)
        if len(values) != 16:
            raise ColladaImportError("Joint matrix must contain exactly 16 values")
        return tuple(values)

    result = np.eye(4, dtype=np.float64)
    for transform in node:
        kind = _tag(transform)
        values = _floats(transform)
        item = np.eye(4, dtype=np.float64)
        if kind == "translate":
            if len(values) != 3:
                raise ColladaImportError("Joint translate must contain 3 values")
            item[:3, 3] = values
        elif kind == "scale":
            if len(values) != 3:
                raise ColladaImportError("Joint scale must contain 3 values")
            item[0, 0], item[1, 1], item[2, 2] = values
        elif kind == "rotate":
            if len(values) != 4:
                raise ColladaImportError("Joint rotate must contain axis and angle")
            axis = np.asarray(values[:3], dtype=np.float64)
            norm = float(np.linalg.norm(axis))
            if norm == 0:
                raise ColladaImportError("Joint rotate axis cannot be zero")
            x, y, z = axis / norm
            angle = np.deg2rad(values[3])
            c, s, t = np.cos(angle), np.sin(angle), 1.0 - np.cos(angle)
            item[:3, :3] = [
                [t*x*x+c, t*x*y-s*z, t*x*z+s*y],
                [t*x*y+s*z, t*y*y+c, t*y*z-s*x],
                [t*x*z-s*y, t*y*z+s*x, t*z*z+c],
            ]
        elif kind == "matrix":
            if len(values) != 16:
                raise ColladaImportError("Joint matrix must contain exactly 16 values")
            item = np.asarray(values, dtype=np.float64).reshape(4, 4).T
        else:
            continue
        # COLLADA node transforms are accumulated in document order.
        result = result @ item
    return tuple(result.T.reshape(-1).tolist())


def _parse_skin(
    root: ET.Element,
    vertex_count: int,
    geometry_id: str | None = None,
) -> tuple[Skeleton, SkinWeights, tuple[float, ...] | None] | None:
    controllers = [e for e in root.iter() if _tag(e) == "controller"]
    if not controllers:
        return None
    matching: list[ET.Element] = []
    for controller in controllers:
        skin = _first(controller, "skin")
        if skin is None:
            continue
        source = skin.get("source", "").lstrip("#")
        if geometry_id is None or source == geometry_id:
            matching.append(controller)
    if len(matching) > 1:
        raise ColladaImportError(
            f"Multiple skin controllers target geometry {geometry_id!r}; refusing ambiguous binding"
        )
    if not matching:
        if geometry_id is not None:
            return None
        matching = controllers[:1]
    skin_element = _first(matching[0], "skin")
    if skin_element is None:
        return None

    sources = {e.get("id"): e for e in _children(skin_element, "source")}

    def read_source(source_ref: str, kind: str) -> tuple[list, int]:
        source = sources.get(source_ref.lstrip("#"))
        if source is None:
            raise ColladaImportError(f"Missing skin source {source_ref}")
        array = next((e for e in source if _tag(e) in {"float_array", "Name_array", "IDREF_array"}), None)
        if array is None or array.text is None:
            raise ColladaImportError(f"Skin source {source_ref} has no supported array")
        values = array.text.split() if kind == "name" else _floats(array)
        accessor = next((e for e in source.iter() if _tag(e) == "accessor"), None)
        stride = int(accessor.get("stride", "1")) if accessor is not None else 1
        offset = int(accessor.get("offset", "0")) if accessor is not None else 0
        count = int(accessor.get("count", "0")) if accessor is not None else 0
        if stride < 1 or offset < 0:
            raise ColladaImportError(f"Invalid accessor for skin source {source_ref}")
        if count:
            values = values[offset:offset + count * stride]
        else:
            values = values[offset:]
        if len(values) % stride:
            raise ColladaImportError(f"Invalid accessor data for skin source {source_ref}")
        return values, stride

    joints_element = _first(skin_element, "joints")
    if joints_element is None:
        raise ColladaImportError("Skin controller has no joints element")
    joint_inputs = _children(joints_element, "input")
    joint_input = next((e for e in joint_inputs if e.get("semantic") == "JOINT"), None)
    bind_input = next((e for e in joint_inputs if e.get("semantic") == "INV_BIND_MATRIX"), None)
    if joint_input is None:
        raise ColladaImportError("Skin joints has no JOINT input")
    joint_names_raw, name_stride = read_source(joint_input.get("source", ""), "name")
    if name_stride != 1:
        joint_names_raw = [joint_names_raw[i] for i in range(0, len(joint_names_raw), name_stride)]
    joint_names = [str(x) for x in joint_names_raw]

    inverse_bind_matrices: list[tuple[float, ...] | None] = [None] * len(joint_names)
    if bind_input is not None:
        matrix_values, matrix_stride = read_source(bind_input.get("source", ""), "float")
        if matrix_stride < 16:
            raise ColladaImportError("Inverse bind matrix accessor stride must be at least 16")
        matrix_rows = [matrix_values[i:i + matrix_stride][:16] for i in range(0, len(matrix_values), matrix_stride)]
        if len(matrix_rows) != len(joint_names):
            raise ColladaImportError("Inverse bind matrix count does not match joint count")
        inverse_bind_matrices = [tuple(float(v) for v in row) for row in matrix_rows]

    weight_input = next((e for e in skin_element.iter() if _tag(e) == "input" and e.get("semantic") == "WEIGHT"), None)
    if weight_input is None:
        raise ColladaImportError("Skin controller lacks WEIGHT input")
    weight_source = sources.get(weight_input.get("source", "").lstrip("#"))
    if weight_source is None:
        raise ColladaImportError("Missing weight source")
    weight_array = _first(weight_source, "float_array")
    weight_values = _floats(weight_array)
    weight_accessor = next((e for e in weight_source.iter() if _tag(e) == "accessor"), None)
    weight_offset = int(weight_accessor.get("offset", "0")) if weight_accessor is not None else 0
    weight_stride = int(weight_accessor.get("stride", "1")) if weight_accessor is not None else 1
    weight_count = int(weight_accessor.get("count", "0")) if weight_accessor is not None else 0
    weight_values = weight_values[weight_offset:weight_offset + weight_count * weight_stride if weight_count else None]
    if weight_stride < 1 or len(weight_values) % weight_stride:
        raise ColladaImportError("Invalid weight source accessor")
    weight_values = [float(weight_values[i]) for i in range(0, len(weight_values), weight_stride)]

    weights_element = _first(skin_element, "vertex_weights")
    if weights_element is None:
        raise ColladaImportError("Skin controller has no vertex_weights")
    inputs = _children(weights_element, "input")
    offsets = {e.get("semantic"): int(e.get("offset", "0")) for e in inputs}
    if "JOINT" not in offsets or "WEIGHT" not in offsets:
        raise ColladaImportError("vertex_weights lacks JOINT or WEIGHT input")
    tuple_width = max(offsets.values()) + 1
    vcount_element, v_element = _first(weights_element, "vcount"), _first(weights_element, "v")
    if vcount_element is None or v_element is None:
        raise ColladaImportError("vertex_weights lacks vcount or v")
    vcount = _integers(vcount_element, "vertex_weights/vcount")
    v = _integers(v_element, "vertex_weights/v")
    if any(count < 0 for count in vcount):
        raise ColladaImportError("vertex_weights/vcount cannot contain negative values")
    if len(vcount) != vertex_count:
        raise ColladaImportError(f"Skin vertex count {len(vcount)} != geometry vertices {vertex_count}")
    if sum(vcount) * tuple_width != len(v):
        raise ColladaImportError("Skin index stream length does not match vcount")
    influences, cursor = [], 0
    for count in vcount:
        row = []
        for _ in range(count):
            pair = v[cursor:cursor + tuple_width]
            ji, wi = pair[offsets["JOINT"]], pair[offsets["WEIGHT"]]
            if ji < 0 or ji >= len(joint_names) or wi < 0 or wi >= len(weight_values):
                raise ColladaImportError("Skin joint/weight index out of range")
            row.append((ji, weight_values[wi]))
            cursor += tuple_width
        influences.append(row)

    # Resolve the visual scene referenced by <scene>; do not mix unrelated scenes.
    visual_scenes = [e for e in root.iter() if _tag(e) == "visual_scene"]
    scene_element = next((e for e in root.iter() if _tag(e) == "scene"), None)
    active_scene_url = None
    if scene_element is not None:
        instance_scene = _first(scene_element, "instance_visual_scene")
        if instance_scene is not None:
            active_scene_url = instance_scene.get("url", "").lstrip("#")
    if active_scene_url:
        active_scenes = [e for e in visual_scenes if e.get("id") == active_scene_url]
        if not active_scenes:
            raise ColladaImportError(f"Active visual scene {active_scene_url!r} was not found")
        visual_scenes = active_scenes
    elif visual_scenes:
        visual_scenes = visual_scenes[:1]

    joint_node_by_name: dict[str, ET.Element] = {}
    parent_name_by_name: dict[str, str | None] = {}
    joint_name_set = set(joint_names)

    def walk(node: ET.Element, nearest_joint: str | None) -> None:
        current_parent = nearest_joint
        if _tag(node) == "node":
            node_type = node.get("type", "")
            candidates = [node.get("sid"), node.get("id"), node.get("name")]
            matched = next((str(value) for value in candidates if value and value in joint_name_set), None)
            if matched and (node_type == "JOINT" or matched not in joint_node_by_name):
                joint_node_by_name[matched] = node
                parent_name_by_name[matched] = nearest_joint
                current_parent = matched
        for child in node:
            if _tag(child) in {"node"}:
                walk(child, current_parent)

    for scene in visual_scenes:
        for node in scene:
            if _tag(node) == "node":
                walk(node, None)
    joints = [
        Joint(
            name,
            parent_name_by_name.get(name),
            inverse_bind_matrices[i],
            _joint_bind_transform(joint_node_by_name[name]) if name in joint_node_by_name else tuple(np.eye(4).T.reshape(-1)),
        )
        for i, name in enumerate(joint_names)
    ]
    bind_shape_element = _first(skin_element, "bind_shape_matrix")
    bind_shape_values = _floats(bind_shape_element)
    if bind_shape_values and len(bind_shape_values) != 16:
        raise ColladaImportError("bind_shape_matrix must contain exactly 16 values")
    bind_shape_matrix = tuple(bind_shape_values) if bind_shape_values else None
    return Skeleton(joints), SkinWeights(tuple(joint_names), influences), bind_shape_matrix


def _canonicalize_collada_coordinates(
    root: ET.Element,
    positions: np.ndarray,
    skeleton: Skeleton,
    bind_shape_matrix: tuple[float, ...] | None,
) -> tuple[np.ndarray, Skeleton, tuple[float, ...] | None, str, float]:
    """Convert geometry and skin matrices together into Y_UP meters."""
    from .coordinate_space import (
        collada_to_canonical_matrix,
        convert_column_major_matrix,
        convert_points_to_canonical,
    )

    asset = _first(root, "asset")
    unit = _first(asset, "unit") if asset is not None else None
    axis_element = _first(asset, "up_axis") if asset is not None else None
    source_axis = (axis_element.text or "Y_UP").strip().upper() if axis_element is not None else "Y_UP"
    try:
        source_meter = float(unit.get("meter", "1")) if unit is not None else 1.0
        transform = collada_to_canonical_matrix(source_axis, source_meter)
        converted_positions = convert_points_to_canonical(positions, transform)
        converted_joints = Skeleton([
            Joint(
                name=joint.name,
                parent=joint.parent,
                inverse_bind_matrix=(
                    convert_column_major_matrix(joint.inverse_bind_matrix, transform)
                    if joint.inverse_bind_matrix is not None else None
                ),
                bind_transform=(
                    convert_column_major_matrix(joint.bind_transform, transform)
                    if joint.bind_transform is not None else None
                ),
            )
            for joint in skeleton.joints
        ])
        converted_bind_shape = (
            convert_column_major_matrix(bind_shape_matrix, transform)
            if bind_shape_matrix is not None else None
        )
    except (TypeError, ValueError, np.linalg.LinAlgError) as exc:
        raise ColladaImportError(f"Invalid COLLADA coordinate metadata or transform: {exc}") from exc
    return converted_positions, converted_joints, converted_bind_shape, source_axis, source_meter


def import_dae(path: str | Path) -> MeshAsset:
    """Import the first geometry and its matching skin controller from COLLADA.

    Multi-geometry scene assembly is not yet implemented. When a file contains
    several controllers, only the controller whose skin source references the
    selected geometry is considered; unrelated controllers are never attached.
    """
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, OSError) as exc:
        raise ColladaImportError(f"Cannot read COLLADA file: {exc}") from exc
    if _tag(root) != "COLLADA":
        raise ColladaImportError("File root is not COLLADA")
    name, positions, faces, uvs, face_uv_indices, geometry_count = _parse_geometry(root)
    first_geometry = next((e for e in root.iter() if _tag(e) == "geometry"), None)
    geometry_id = first_geometry.get("id") if first_geometry is not None else None
    parsed_skin = _parse_skin(root, len(positions), geometry_id)
    skeleton, skin, bind_shape_matrix = parsed_skin if parsed_skin else (Skeleton(), None, None)
    positions, skeleton, bind_shape_matrix, source_axis, source_meter = _canonicalize_collada_coordinates(
        root, positions, skeleton, bind_shape_matrix,
    )
    return MeshAsset(name, positions, faces, uvs, skeleton, skin,
                     metadata={"geometry_count": geometry_count, "source_format": "COLLADA",
                               "source_up_axis": source_axis, "source_unit_meter": source_meter,
                               "canonical_up_axis": "Y_UP", "canonical_unit": "meter",
                               "import_scope": "first geometry; triangles/polylist; matching skin controller"},
                     face_uv_indices=face_uv_indices, bind_shape_matrix=bind_shape_matrix)


def import_dae_scene(path: str | Path) -> MeshScene:
    """Import every COLLADA geometry as an independently preserved mesh asset.

    Controllers are matched by their skin source URI. Unrigged geometries remain
    unrigged rather than inheriting another mesh controller.
    """
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, OSError) as exc:
        raise ColladaImportError(f"Cannot read COLLADA file: {exc}") from exc
    if _tag(root) != "COLLADA":
        raise ColladaImportError("File root is not COLLADA")
    geometries = [element for element in root.iter() if _tag(element) == "geometry"]
    if not geometries:
        raise ColladaImportError("No COLLADA geometry found")
    meshes: dict[str, MeshAsset] = {}
    for index, geometry in enumerate(geometries):
        geometry_id = geometry.get("id")
        if not geometry_id:
            raise ColladaImportError(f"Geometry at index {index} has no id")
        if geometry_id in meshes:
            raise ColladaImportError(f"Duplicate geometry id {geometry_id!r}")
        name, positions, faces, uvs, face_uv_indices, _ = _parse_geometry(root, geometry_id)
        parsed_skin = _parse_skin(root, len(positions), geometry_id)
        skeleton, skin, bind_shape_matrix = parsed_skin if parsed_skin else (Skeleton(), None, None)
        positions, skeleton, bind_shape_matrix, source_axis, source_meter = _canonicalize_collada_coordinates(
            root, positions, skeleton, bind_shape_matrix,
        )
        meshes[geometry_id] = MeshAsset(
            name=name, positions=positions, faces=faces, uvs=uvs,
            skeleton=skeleton, skin=skin,
            metadata={"geometry_id": geometry_id, "source_format": "COLLADA",
                      "source_up_axis": source_axis, "source_unit_meter": source_meter,
                      "canonical_up_axis": "Y_UP", "canonical_unit": "meter",
                      "import_scope": "scene geometry; triangles/polylist; matching skin controller",
                      "scene_geometry_index": index, "scene_geometry_count": len(geometries)},
            face_uv_indices=face_uv_indices, bind_shape_matrix=bind_shape_matrix,
        )
    return MeshScene(meshes=meshes, metadata={
        "source_format": "COLLADA",
        "geometry_count": len(geometries),
        "controller_count": sum(1 for element in root.iter() if _tag(element) == "controller"),
    })