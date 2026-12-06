"""Reader for the Linden Lab avatar_skeleton.xml format.

Source-space attributes are retained. Collision volumes are attached to their
owning bone, matching the Viewer joint hierarchy; no axis conversion is guessed.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias
import math
import xml.etree.ElementTree as ET

Vector3: TypeAlias = tuple[float, float, float]


def _vector3(value: str | None, *, field: str, default: Vector3 | None = None) -> Vector3:
    if value is None:
        if default is not None:
            return default
        raise ValueError(f"Missing required Linden skeleton attribute: {field}")
    parts = value.split()
    if len(parts) != 3:
        raise ValueError(f"{field} must contain exactly 3 numbers")
    try:
        result = tuple(float(part) for part in parts)
    except ValueError as exc:
        raise ValueError(f"{field} contains a non-numeric value") from exc
    if not all(math.isfinite(item) for item in result):
        raise ValueError(f"{field} contains NaN or infinity")
    return result  # type: ignore[return-value]


@dataclass(frozen=True)
class LindenCollisionVolume:
    name: str
    parent_bone: str
    position: Vector3
    rotation_degrees: Vector3
    scale: Vector3


@dataclass(frozen=True)
class LindenBone:
    """One Linden skeleton bone in source coordinates."""
    name: str
    parent: str | None
    position: Vector3
    rotation_degrees: Vector3
    pivot: Vector3
    end: Vector3
    scale: Vector3
    support: str | None = None
    connected: bool = False
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class LindenSkeletonDefinition:
    version: str
    declared_bone_count: int
    declared_collision_volume_count: int
    bones: tuple[LindenBone, ...]
    collision_volume_names: tuple[str, ...]
    collision_volumes: tuple[LindenCollisionVolume, ...] = ()

    @property
    def bone_names(self) -> tuple[str, ...]:
        return tuple(bone.name for bone in self.bones)

    def validate(self) -> list[str]:
        errors: list[str] = []
        names = set(self.bone_names)
        if len(names) != len(self.bones):
            errors.append("duplicate bone names")
        volume_names = [volume.name for volume in self.collision_volumes]
        if len(set(volume_names)) != len(volume_names):
            errors.append("duplicate collision volume names")
        for volume in self.collision_volumes:
            if volume.parent_bone not in names:
                errors.append(f"{volume.name}: unknown parent bone {volume.parent_bone!r}")
        parent_by_name = {bone.name: bone.parent for bone in self.bones}
        for bone in self.bones:
            if bone.parent is not None and bone.parent not in names:
                errors.append(f"{bone.name}: unknown parent {bone.parent!r}")
            if bone.parent == bone.name:
                errors.append(f"{bone.name}: bone cannot parent itself")
        # Detect indirect cycles even for manually constructed definitions.
        for bone in self.bones:
            visited: set[str] = set()
            current: str | None = bone.name
            while current is not None and current in parent_by_name:
                if current in visited:
                    errors.append(f"skeleton hierarchy contains a cycle involving {current!r}")
                    break
                visited.add(current)
                current = parent_by_name[current]
        if self.declared_bone_count != len(self.bones):
            errors.append(f"declared bone count {self.declared_bone_count} != parsed {len(self.bones)}")
        if self.declared_collision_volume_count != len(self.collision_volume_names):
            errors.append("declared collision volume count "
                          f"{self.declared_collision_volume_count} != parsed {len(self.collision_volume_names)}")
        return errors


def parse_linden_skeleton(source: str | bytes | Path) -> LindenSkeletonDefinition:
    if isinstance(source, Path):
        root = ET.parse(source).getroot()
    elif isinstance(source, bytes):
        root = ET.fromstring(source)
    elif isinstance(source, str) and source.lstrip().startswith("<"):
        root = ET.fromstring(source)
    else:
        root = ET.parse(source).getroot()
    if root.tag != "linden_skeleton":
        raise ValueError(f"Expected <linden_skeleton>, got <{root.tag}>")

    bones: list[LindenBone] = []
    volumes: list[LindenCollisionVolume] = []

    def visit_bone(element: ET.Element, parent: str | None) -> None:
        name = element.get("name")
        if not name:
            raise ValueError("Every <bone> must have a name")
        bones.append(LindenBone(
            name=name, parent=parent,
            position=_vector3(element.get("pos"), field=f"{name}.pos"),
            rotation_degrees=_vector3(element.get("rot"), field=f"{name}.rot", default=(0.0, 0.0, 0.0)),
            pivot=_vector3(element.get("pivot"), field=f"{name}.pivot", default=(0.0, 0.0, 0.0)),
            end=_vector3(element.get("end"), field=f"{name}.end", default=(0.0, 0.0, 0.0)),
            scale=_vector3(element.get("scale"), field=f"{name}.scale", default=(1.0, 1.0, 1.0)),
            support=element.get("support"),
            connected=element.get("connected", "false").lower() == "true",
            aliases=tuple(element.get("aliases", "").split()),
        ))
        for item in element.findall("collision_volume"):
            volume_name = item.get("name")
            if not volume_name:
                raise ValueError(f"Collision volume attached to {name!r} has no name")
            volumes.append(LindenCollisionVolume(
                name=volume_name, parent_bone=name,
                position=_vector3(item.get("pos"), field=f"{volume_name}.pos", default=(0.0, 0.0, 0.0)),
                rotation_degrees=_vector3(item.get("rot"), field=f"{volume_name}.rot", default=(0.0, 0.0, 0.0)),
                scale=_vector3(item.get("scale"), field=f"{volume_name}.scale", default=(1.0, 1.0, 1.0)),
            ))
        for child in element.findall("bone"):
            visit_bone(child, name)

    for item in root.findall("bone"):
        visit_bone(item, None)
    try:
        declared_bones = int(root.get("num_bones", str(len(bones))))
        declared_volumes = int(root.get("num_collision_volumes", str(len(volumes))))
    except ValueError as exc:
        raise ValueError("Skeleton bone and collision-volume counts must be integers") from exc

    definition = LindenSkeletonDefinition(
        version=root.get("version", ""), declared_bone_count=declared_bones,
        declared_collision_volume_count=declared_volumes, bones=tuple(bones),
        collision_volume_names=tuple(item.name for item in volumes),
        collision_volumes=tuple(volumes),
    )
    errors = definition.validate()
    if errors:
        raise ValueError("Invalid Linden skeleton: " + "; ".join(errors))
    return definition
