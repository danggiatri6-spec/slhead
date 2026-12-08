"""COLLADA 1.4.1 exporter for triangulated rigged SL mesh assets.

The scene exporter keeps mesh geometries/controllers independent while sharing
one validated joint hierarchy across all rigged mesh parts.
"""
from __future__ import annotations

from pathlib import Path
from datetime import datetime, timezone
import tempfile
import xml.etree.ElementTree as ET

import numpy as np

from core.asset.model import MeshAsset
from core.asset.scene import MeshScene
from core.asset.validation import validate_asset


_NS = "http://www.collada.org/2005/11/COLLADASchema"
ET.register_namespace("", _NS)


def _tag(name: str) -> str:
    return f"{{{_NS}}}{name}"


def _add(parent: ET.Element, name: str, attrs: dict | None = None) -> ET.Element:
    return ET.SubElement(parent, _tag(name), attrs or {})


def _numbers(values) -> str:
    return " ".join(format(float(value), ".17g") for value in values)


def _source(parent: ET.Element, source_id: str, array_id: str, values: list,
            count: int, stride: int, array_tag: str = "float_array") -> None:
    source = _add(parent, "source", {"id": source_id})
    array = _add(source, array_tag, {"id": array_id, "count": str(len(values))})
    array.text = " ".join(str(v) for v in values) if array_tag != "float_array" else _numbers(values)
    common = _add(source, "technique_common")
    _add(common, "accessor", {"source": f"#{array_id}", "count": str(count), "stride": str(stride)})


def validate_sl_upload_limits(asset: MeshAsset) -> list[str]:
    """Return known Second Life rigged-mesh uploader constraint violations."""
    errors: list[str] = []
    if asset.skin is None:
        return ["Rigged mesh upload requires skin weights"]
    if len(asset.positions) > 65534:
        errors.append(f"Mesh has {len(asset.positions)} vertices; SL upload face limit is 65534")
    if len(asset.skin.joint_names) > 110:
        errors.append(f"Skin lists {len(asset.skin.joint_names)} joints; SL mesh-object limit is 110")
    for vertex, influences in enumerate(asset.skin.vertex_influences):
        if not influences:
            errors.append(f"Vertex {vertex} has no skin influences; every rigged vertex must be weighted")
        elif len(influences) > 4:
            errors.append(f"Vertex {vertex} has {len(influences)} influences; SL supports at most 4")
        if len(errors) >= 20:
            break
    return errors


def _validate_export_asset(asset: MeshAsset) -> None:
    report = validate_asset(asset)
    if not report.ok:
        raise ValueError("Cannot export invalid asset: " + "; ".join(report.errors))
    upload_errors = validate_sl_upload_limits(asset)
    if upload_errors:
        raise ValueError("Cannot export SL-incompatible rig: " + "; ".join(upload_errors))
    if asset.skin is None or not asset.skeleton.joints:
        raise ValueError("Rigged COLLADA export requires a skeleton and skin weights")
    if asset.uvs is not None and asset.face_uv_indices is None:
        raise ValueError("Cannot export UVs without per-face-corner UV indices")
    if asset.faces.shape[1] != 3:
        raise ValueError("COLLADA exporter currently requires triangulated faces")
    if len(set(asset.skeleton.joint_names)) != len(asset.skeleton.joint_names):
        raise ValueError("Joint names must be unique")
    if tuple(asset.skin.joint_names) != asset.skeleton.joint_names:
        raise ValueError("Skin joint order must exactly match skeleton joint order")
    for joint in asset.skeleton.joints:
        if joint.inverse_bind_matrix is None or len(joint.inverse_bind_matrix) != 16:
            raise ValueError(f"Joint {joint.name!r} is missing a 4x4 inverse bind matrix")
    if asset.bind_shape_matrix is None or len(asset.bind_shape_matrix) != 16:
        raise ValueError("Rigged export requires a 4x4 bind shape matrix")
    errors = asset.skin.validate(len(asset.positions))
    if errors:
        raise ValueError("Invalid skin weights: " + "; ".join(errors))


def export_dae(asset: MeshAsset, path: str | Path) -> Path:
    """Write an interoperable COLLADA 1.4.1 rigged mesh file and return its path."""
    _validate_export_asset(asset)

    root = ET.Element(_tag("COLLADA"), {"version": "1.4.1"})
    asset_node = _add(root, "asset")
    contributor = _add(asset_node, "contributor")
    _add(contributor, "authoring_tool").text = "SLHead Studio"
    timestamp = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    _add(asset_node, "created").text = timestamp
    _add(asset_node, "modified").text = timestamp
    _add(asset_node, "unit", {"name": "meter", "meter": "1"})
    _add(asset_node, "up_axis").text = "Y_UP"

    geometry_id, controller_id = "slhead-geometry", "slhead-skin"
    geometries = _add(root, "library_geometries")
    geometry = _add(geometries, "geometry", {"id": geometry_id, "name": asset.name})
    mesh = _add(geometry, "mesh")
    _source(mesh, "positions", "positions-array", asset.positions.reshape(-1).tolist(), len(asset.positions), 3)
    if asset.uvs is not None:
        _source(mesh, "uvs", "uvs-array", asset.uvs.reshape(-1).tolist(), len(asset.uvs), 2)
    vertices = _add(mesh, "vertices", {"id": "vertices"})
    _add(vertices, "input", {"semantic": "POSITION", "source": "#positions"})
    triangles = _add(mesh, "triangles", {"count": str(len(asset.faces))})
    _add(triangles, "input", {"semantic": "VERTEX", "source": "#vertices", "offset": "0"})
    if asset.uvs is not None:
        _add(triangles, "input", {"semantic": "TEXCOORD", "source": "#uvs", "offset": "1", "set": "0"})
    stream = []
    for face_index, face in enumerate(asset.faces):
        for corner, vertex_index in enumerate(face):
            stream.append(int(vertex_index))
            if asset.uvs is not None:
                stream.append(int(asset.face_uv_indices[face_index, corner]))
    _add(triangles, "p").text = " ".join(map(str, stream))

    controllers = _add(root, "library_controllers")
    controller = _add(controllers, "controller", {"id": controller_id})
    skin = _add(controller, "skin", {"source": f"#{geometry_id}"})
    _add(skin, "bind_shape_matrix").text = _numbers(asset.bind_shape_matrix)
    joint_names = list(asset.skeleton.joint_names)
    _source(skin, "joint-names", "joint-names-array", joint_names, len(joint_names), 1, "Name_array")
    inverse_values = [value for joint in asset.skeleton.joints for value in joint.inverse_bind_matrix]
    _source(skin, "inverse-bind", "inverse-bind-array", inverse_values, len(joint_names), 16)
    weights_flat: list[float] = []
    vcount: list[int] = []
    v_stream: list[int] = []
    for influences in asset.skin.vertex_influences:
        vcount.append(len(influences))
        for joint_index, weight in influences:
            weights_flat.append(float(weight))
            v_stream.extend((int(joint_index), len(weights_flat) - 1))
    _source(skin, "weights", "weights-array", weights_flat, len(weights_flat), 1)
    joints = _add(skin, "joints")
    _add(joints, "input", {"semantic": "JOINT", "source": "#joint-names"})
    _add(joints, "input", {"semantic": "INV_BIND_MATRIX", "source": "#inverse-bind"})
    vertex_weights = _add(skin, "vertex_weights", {"count": str(len(asset.positions))})
    _add(vertex_weights, "input", {"semantic": "JOINT", "source": "#joint-names", "offset": "0"})
    _add(vertex_weights, "input", {"semantic": "WEIGHT", "source": "#weights", "offset": "1"})
    _add(vertex_weights, "vcount").text = " ".join(map(str, vcount))
    _add(vertex_weights, "v").text = " ".join(map(str, v_stream))

    visual_scenes = _add(root, "library_visual_scenes")
    visual_scene = _add(visual_scenes, "visual_scene", {"id": "Scene", "name": "Scene"})
    joint_by_name = {joint.name: joint for joint in asset.skeleton.joints}
    children: dict[str | None, list] = {None: []}
    for joint in asset.skeleton.joints:
        if joint.parent is not None and joint.parent not in joint_by_name:
            raise ValueError(f"Joint {joint.name!r} references unknown parent {joint.parent!r}")
        children.setdefault(joint.parent, []).append(joint)
        children.setdefault(joint.name, [])

    def emit_joint(parent_node: ET.Element, joint) -> None:
        node = _add(parent_node, "node", {"id": joint.name, "sid": joint.name, "name": joint.name, "type": "JOINT"})
        if joint.bind_transform is None or len(joint.bind_transform) != 16:
            raise ValueError(f"Joint {joint.name!r} is missing a 4x4 local bind transform")
        _add(node, "matrix").text = _numbers(joint.bind_transform)
        for child_joint in children[joint.name]:
            emit_joint(node, child_joint)

    roots = children[None]
    if not roots:
        raise ValueError("Skeleton has no root joint")
    for joint in roots:
        emit_joint(visual_scene, joint)
    mesh_node = _add(visual_scene, "node", {"id": "SLHeadMesh", "name": asset.name})
    instance = _add(mesh_node, "instance_controller", {"url": f"#{controller_id}"})
    for joint in roots:
        _add(instance, "skeleton").text = f"#{joint.name}"
    _add(root, "scene")
    _add(root.find(_tag("scene")), "instance_visual_scene", {"url": "#Scene"})
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(output, encoding="utf-8", xml_declaration=True)
    return output


def _remap_ids(element: ET.Element, prefix: str, external_ids: dict[str, str] | None = None) -> None:
    """Prefix local IDs and remap fragment references, including cross-library IDs."""
    id_map = {
        node.get("id"): f"{prefix}-{node.get('id')}"
        for node in element.iter() if node.get("id")
    }
    id_map.update(external_ids or {})
    for node in element.iter():
        old_id = node.get("id")
        if old_id:
            node.set("id", id_map[old_id])
        for key, value in list(node.attrib.items()):
            if value.startswith("#") and value[1:] in id_map:
                node.set(key, "#" + id_map[value[1:]])


def _skeleton_signature(asset: MeshAsset) -> tuple:
    return tuple(
        (joint.name, joint.parent, joint.inverse_bind_matrix, joint.bind_transform)
        for joint in asset.skeleton.joints
    )


def export_dae_scene(scene: MeshScene, path: str | Path) -> Path:
    """Export independent mesh geometries/controllers with one shared joint tree.

    Current scope is deliberately strict: every scene mesh must be rigged, use
    the same ordered skeleton, and be triangulated. Unsupported mixed-rig scenes
    are rejected rather than exported with silently incorrect bindings.
    """
    if not isinstance(scene, MeshScene) or not scene.meshes:
        raise ValueError("export_dae_scene requires a non-empty MeshScene")
    items = list(scene.meshes.items())
    for geometry_id, mesh_asset in items:
        if not geometry_id or not isinstance(mesh_asset, MeshAsset):
            raise ValueError("MeshScene must map non-empty geometry IDs to MeshAsset values")
        _validate_export_asset(mesh_asset)
    signature = _skeleton_signature(items[0][1])
    for geometry_id, mesh_asset in items[1:]:
        if _skeleton_signature(mesh_asset) != signature:
            raise ValueError(
                f"Mesh {geometry_id!r} does not use the same ordered bind-pose skeleton; "
                "shared-skeleton scene export is not safe"
            )

    with tempfile.TemporaryDirectory(prefix="slhead-scene-") as temp_dir:
        base_path = Path(temp_dir) / "base.dae"
        export_dae(items[0][1], base_path)
        merged_root = ET.parse(base_path).getroot()
        geometry_library = next(e for e in merged_root if e.tag == _tag("library_geometries"))
        controller_library = next(e for e in merged_root if e.tag == _tag("library_controllers"))
        visual_scene = next(e for e in merged_root.iter() if e.tag == _tag("visual_scene"))
        for node in list(visual_scene):
            if node.get("id") == "SLHeadMesh":
                visual_scene.remove(node)

        roots = [node for node in visual_scene if node.get("type") == "JOINT"]
        for index, (geometry_id, mesh_asset) in enumerate(items):
            if index == 0:
                source_root = merged_root
            else:
                temp_path = Path(temp_dir) / f"mesh-{index}.dae"
                export_dae(mesh_asset, temp_path)
                source_root = ET.parse(temp_path).getroot()
            source_geometry_lib = next(e for e in source_root if e.tag == _tag("library_geometries"))
            source_controller_lib = next(e for e in source_root if e.tag == _tag("library_controllers"))
            geometry = next(e for e in source_geometry_lib if e.tag == _tag("geometry"))
            controller = next(e for e in source_controller_lib if e.tag == _tag("controller"))
            if index:
                original_geometry_id = geometry.get("id")
                prefixed_geometry_id = f"mesh{index}-{original_geometry_id}"
                _remap_ids(geometry, f"mesh{index}")
                _remap_ids(controller, f"mesh{index}", {original_geometry_id: prefixed_geometry_id})
                geometry_library.append(geometry)
                controller_library.append(controller)
            else:
                geometry_id_export = geometry.get("id")
                controller_id_export = controller.get("id")
            if index:
                geometry_id_export = geometry.get("id")
                controller_id_export = controller.get("id")
            mesh_node = _add(visual_scene, "node", {
                "id": f"SLHeadMesh{index}", "name": mesh_asset.name or geometry_id,
            })
            instance = _add(mesh_node, "instance_controller", {"url": f"#{controller_id_export}"})
            for root_joint in roots:
                _add(instance, "skeleton").text = f"#{root_joint.get('id')}"

        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        ET.ElementTree(merged_root).write(output, encoding="utf-8", xml_declaration=True)
        return output
