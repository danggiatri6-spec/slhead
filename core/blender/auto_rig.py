"""Blender background worker: bind an imported head mesh to bundled Linden skeleton.

Run by SLHead API using: blender -b --python auto_rig.py -- INPUT SKELETON_XML OUTPUT_DAE
The skeleton is always supplied by SLHead's bundled avatar_skeleton.xml.
"""
import bpy
import os
import sys
import xml.etree.ElementTree as ET
from mathutils import Vector

def args():
    values = sys.argv[sys.argv.index("--") + 1:]
    if len(values) != 3:
        raise RuntimeError("Expected INPUT, SKELETON_XML, OUTPUT_DAE after --")
    return values

def load_skeleton(xml_path, armature):
    root = ET.parse(xml_path).getroot()
    elements = []
    def walk(node, parent=None, parent_head=Vector((0, 0, 0))):
        for element in node.findall("bone"):
            name = element.get("name")
            pos = Vector(tuple(float(v) for v in element.get("pos", "0 0 0").split()))
            head = parent_head + pos
            end = Vector(tuple(float(v) for v in element.get("end", "0 0 0").split()))
            tail = head + end
            if (tail-head).length < 1e-5:
                tail = head + Vector((0, 0.01, 0))
            elements.append((name, parent, head, tail, element))
            walk(element, name, head)
    walk(root)
    by_name = {item[0]: item for item in elements}
    if "mNeck" not in by_name or "mHead" not in by_name:
        raise RuntimeError("Bundled Linden skeleton is missing mNeck or mHead")
    # SL rigged mesh uploads cap the skin joint palette. Keep the complete
    # neck-to-head chain and all facial descendants, not unrelated body limbs.
    included = set()
    current = "mNeck"
    while current:
        included.add(current)
        current = by_name[current][1] if current in by_name else None
    for name, parent, head, tail, element in elements:
        current = parent
        while current and current != "mHead":
            current = by_name[current][1] if current in by_name else None
        if current == "mHead":
            included.add(name)
    elements = [item for item in elements if item[0] in included]
    bpy.context.view_layer.objects.active = armature
    bpy.ops.object.mode_set(mode="EDIT")
    edit = armature.data.edit_bones
    for name, parent, head, tail, element in elements:
        bone = edit.new(name)
        bone.head = head
        bone.tail = tail
        if parent and parent in edit:
            bone.parent = edit[parent]
    bpy.ops.object.mode_set(mode="OBJECT")
    return [item[0] for item in elements]

def normalize_vertex_weights(mesh, max_influences=4):
    """Limit each vertex to four influences and normalize to a unit sum."""
    groups = {group.index: group for group in mesh.vertex_groups}
    if not groups:
        raise RuntimeError("No vertex groups available on " + mesh.name)
    fallback = groups.get(next(iter(groups)))
    head_group = next((g for g in groups.values() if g.name == "mHead"), fallback)
    for vertex in mesh.data.vertices:
        influences = []
        for membership in vertex.groups:
            group = groups.get(membership.group)
            if group and membership.weight > 1e-8:
                influences.append((membership.weight, group))
        influences.sort(key=lambda item: item[0], reverse=True)
        kept = influences[:max_influences]
        if not kept:
            head_group.add([vertex.index], 1.0, "REPLACE")
            continue
        total = sum(weight for weight, _ in kept)
        keep_indices = {group.index for _, group in kept}
        for membership in list(vertex.groups):
            group = groups.get(membership.group)
            if group and group.index not in keep_indices:
                group.remove([vertex.index])
        for weight, group in kept:
            group.add([vertex.index], weight / total, "REPLACE")

def assign_rigid_weights(mesh, armature, bone_name):
    """Assign rigid accessory geometry to one semantic Linden face joint."""
    bone_names = {bone.name for bone in armature.data.bones}
    if bone_name not in bone_names:
        raise RuntimeError("Required Linden joint is missing: " + bone_name)
    group = mesh.vertex_groups.get(bone_name) or mesh.vertex_groups.new(name=bone_name)
    all_indices = [vertex.index for vertex in mesh.data.vertices]
    for vertex in mesh.data.vertices:
        for membership in list(vertex.groups):
            existing = mesh.vertex_groups[membership.group]
            if existing.index != group.index:
                existing.remove([vertex.index])
    if all_indices:
        group.add(all_indices, 1.0, "REPLACE")


def accessory_joint(mesh, armature):
    """Choose stable rigid bindings for eyes, teeth and lashes by object name."""
    label = mesh.name.lower().replace("_", " ").replace("-", " ")
    bones = {bone.name for bone in armature.data.bones}
    if "lash" in label or "eyelash" in label:
        return "mHead"
    if "teeth" in label or "tooth" in label:
        if "upper" in label and "mFaceTeethUpper" in bones:
            return "mFaceTeethUpper"
        if "lower" in label and "mFaceTeethLower" in bones:
            return "mFaceTeethLower"
        return "mFaceJaw" if "mFaceJaw" in bones else "mHead"
    if "eye" in label or "eyeball" in label:
        if "left" in label:
            return "mEyeLeft"
        if "right" in label:
            return "mEyeRight"
        # A combined/unnamed eye object may contain both eyeballs. Do not
        # collapse it onto one eye joint; leave it to the weighted path.
        return None
    return None


def main():
    # Blender 5 removed the native COLLADA importer/exporter. The newer
    # community extension does not currently provide equivalent rigged-skin
    # export, so attempting it would not produce a reliable SL-ready DAE.
    version = bpy.app.version
    if version >= (5, 0, 0):
        raise RuntimeError(
            "Blender %d.%d removed native COLLADA rigged export. "
            "Install Blender 4.5 LTS (last native COLLADA release) for SLHead auto-rigging."
            % (version[0], version[1])
        )
    if version < (4, 2, 0):
        raise RuntimeError(
            "SLHead auto-rigging currently requires Blender 4.2 through 4.5 LTS; "
            "older importer APIs are not supported."
        )
    input_path, skeleton_path, output_path = args()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ext = os.path.splitext(input_path)[1].lower()
    importers = {
        ".obj": lambda: bpy.ops.wm.obj_import(filepath=input_path),
        ".fbx": lambda: bpy.ops.import_scene.fbx(filepath=input_path),
        ".glb": lambda: bpy.ops.import_scene.gltf(filepath=input_path),
        ".gltf": lambda: bpy.ops.import_scene.gltf(filepath=input_path),
        ".dae": lambda: bpy.ops.wm.collada_import(filepath=input_path),
        ".ply": lambda: bpy.ops.import_mesh.ply(filepath=input_path),
        ".stl": lambda: bpy.ops.wm.stl_import(filepath=input_path),
        ".blend": lambda: bpy.ops.wm.open_mainfile(filepath=input_path),
    }
    if ext not in importers:
        raise RuntimeError("Unsupported mesh format: " + ext)
    importers[ext]()
    meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    if not meshes:
        raise RuntimeError("No mesh objects found in imported file")
    bpy.ops.object.select_all(action="DESELECT")
    arm_data = bpy.data.armatures.new("LindenSkeleton")
    arm = bpy.data.objects.new("LindenSkeleton", arm_data)
    bpy.context.collection.objects.link(arm)
    names = load_skeleton(skeleton_path, arm)
    for mesh in meshes:
        # Keep the mesh object and material boundaries; bind each object to the
        # same Linden armature using Blender's automatic heat weights.
        bpy.ops.object.select_all(action="DESELECT")
        mesh.select_set(True)
        arm.select_set(True)
        bpy.context.view_layer.objects.active = arm
        joint = accessory_joint(mesh, arm)
        if joint:
            assign_rigid_weights(mesh, arm, joint)
            mesh.parent = arm
            modifier = mesh.modifiers.new(name="LindenArmature", type="ARMATURE")
            modifier.object = arm
            continue
        try:
            bpy.ops.object.parent_set(type="ARMATURE_AUTO")
        except RuntimeError as exc:
            raise RuntimeError("Automatic weights failed for mesh " + mesh.name + ": " + str(exc))
        if not mesh.vertex_groups:
            raise RuntimeError("Automatic weights produced no vertex groups for " + mesh.name)
        normalize_vertex_weights(mesh, max_influences=4)
    bpy.ops.object.select_all(action="DESELECT")
    arm.select_set(True)
    for mesh in meshes:
        mesh.select_set(True)
    bpy.context.view_layer.objects.active = arm
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    if not hasattr(bpy.ops.wm, "collada_export"):
        raise RuntimeError(
            "This Blender build has no native COLLADA exporter. "
            "Use an official Blender 4.5 LTS build with COLLADA I/O enabled."
        )
    exporter = bpy.ops.wm.collada_export
    required_properties = {
        "filepath", "selected", "include_armatures", "include_shapekeys",
        "export_global_forward_selection", "export_global_up_selection",
        "apply_global_orientation", "open_sim", "deform_bones_only",
    }
    available_properties = {item.identifier for item in exporter.get_rna_type().properties}
    missing_properties = sorted(required_properties - available_properties)
    if missing_properties:
        raise RuntimeError(
            "Blender COLLADA exporter is missing required properties: "
            + ", ".join(missing_properties)
        )
    # Match Blender 4.5's COLLADA Second Life rigged export conventions:
    # avatar forward is exported along -X with Z up, orientation is baked into
    # the exported asset, and OpenSim/SL bone-orientation compatibility is on.
    # Keep animations off: this is a static bind-pose rigged mesh export.
    bpy.ops.wm.collada_export(
        filepath=output_path,
        selected=True,
        include_children=True,
        include_armatures=True,
        include_shapekeys=True,
        deform_bones_only=False,
        include_animations=False,
        export_global_forward_selection="-X",
        export_global_up_selection="Z",
        apply_global_orientation=True,
        open_sim=True,
        triangulate=True,
        export_object_transformation_type_selection="matrix",
    )
    if not os.path.isfile(output_path) or os.path.getsize(output_path) < 512:
        raise RuntimeError("COLLADA exporter did not produce a valid output file")
    print("SLHEAD_AUTO_RIG_OK bones=%d meshes=%d" % (len(names), len(meshes)))

if __name__ == "__main__":
    main()
