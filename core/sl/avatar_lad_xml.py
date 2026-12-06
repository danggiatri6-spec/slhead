"""Reader for Linden Lab avatar_lad.xml visual parameters.

This is a source-faithful metadata parser: it records slider ranges, categories,
sex/wearable filters, mesh associations, morph declarations, skeleton params,
and driver links. It does not pretend that a visual parameter has geometry
until the corresponding .llm morph payload has been decoded.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias
import math
import xml.etree.ElementTree as ET


XmlSource: TypeAlias = str | bytes | Path


def _float_attr(element: ET.Element, name: str, default: float) -> float:
    raw = element.get(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"Parameter {element.get('name', '<unnamed>')!r} has invalid {name}") from exc
    if not math.isfinite(value):
        raise ValueError(f"Parameter {element.get('name', '<unnamed>')!r} has non-finite {name}")
    return value


@dataclass(frozen=True)
class LindenDrivenParameter:
    parameter_id: int
    parameter_name: str | None = None
    min1: float | None = None
    max1: float | None = None
    max2: float | None = None
    min2: float | None = None


@dataclass(frozen=True)
class LindenVisualParameter:
    parameter_id: int
    name: str
    label: str
    group: int
    minimum: float
    maximum: float
    default: float
    sex: str
    wearable: str
    edit_group: str
    edit_group_order: float
    label_min: str
    label_max: str
    mesh_file: str | None
    kind: str
    morph_declared: bool
    volume_morphs: tuple[tuple[str, tuple[float, float, float] | None,
                               tuple[float, float, float] | None], ...]
    driven_parameters: tuple[LindenDrivenParameter, ...]
    skeleton_bones: tuple[str, ...]


@dataclass(frozen=True)
class LindenAvatarDefinition:
    version: str
    wearable_definition_version: str
    parameters: tuple[LindenVisualParameter, ...]

    @property
    def by_id(self) -> dict[int, tuple[LindenVisualParameter, ...]]:
        result: dict[int, list[LindenVisualParameter]] = {}
        for parameter in self.parameters:
            result.setdefault(parameter.parameter_id, []).append(parameter)
        return {key: tuple(items) for key, items in result.items()}

    @property
    def tweakable_shape_parameters(self) -> tuple[LindenVisualParameter, ...]:
        return tuple(
            item for item in self.parameters
            if item.group == 0 and item.wearable == "shape"
            and item.kind == "morph"
        )


def _vector3(raw: str | None, *, context: str) -> tuple[float, float, float] | None:
    if raw is None:
        return None
    parts = raw.split()
    if len(parts) != 3:
        raise ValueError(f"{context} must contain exactly 3 numbers")
    try:
        result = tuple(float(part) for part in parts)
    except ValueError as exc:
        raise ValueError(f"{context} contains a non-numeric value") from exc
    if not all(math.isfinite(value) for value in result):
        raise ValueError(f"{context} contains NaN or infinity")
    return result  # type: ignore[return-value]


def _parse_parameter(element: ET.Element, mesh_file: str | None) -> LindenVisualParameter:
    raw_id = element.get("id")
    raw_name = element.get("name")
    if raw_id is None or raw_name is None:
        raise ValueError("Every avatar_lad <param> must have id and name")
    try:
        parameter_id = int(raw_id)
        group = int(element.get("group", "0"))
    except ValueError as exc:
        raise ValueError(f"Parameter {raw_name!r} has invalid integer id/group") from exc

    morph_node = element.find("param_morph")
    driver_node = element.find("param_driver")
    skeleton_node = element.find("param_skeleton")
    if morph_node is not None:
        kind = "morph"
    elif driver_node is not None:
        kind = "driver"
    elif skeleton_node is not None:
        kind = "skeleton"
    else:
        kind = "other"

    volume_morphs = []
    if morph_node is not None:
        for volume in morph_node.findall("volume_morph"):
            volume_morphs.append((
                volume.get("name", ""),
                _vector3(volume.get("scale"), context=f"{raw_name}.volume_morph.scale"),
                _vector3(volume.get("pos"), context=f"{raw_name}.volume_morph.pos"),
            ))

    minimum = _float_attr(element, "value_min", 0.0)
    maximum = _float_attr(element, "value_max", 1.0)
    default = _float_attr(element, "value_default", 0.0)
    if minimum > maximum:
        raise ValueError(f"Parameter {raw_name!r} minimum exceeds maximum")
    if element.get("value_default") is not None and not minimum <= default <= maximum:
        raise ValueError(f"Parameter {raw_name!r} explicit default is outside its range")

    driven = []
    if driver_node is not None:
        for item in driver_node.findall("driven"):
            raw_driven_id = item.get("id")
            if raw_driven_id is None:
                raise ValueError(f"Driver parameter {raw_name!r} has a driven entry without id")
            try:
                driven_id = int(raw_driven_id)
                max1 = _float_attr(item, "max1", maximum)
                driven.append(LindenDrivenParameter(
                    driven_id,
                    item.get("name"),
                    _float_attr(item, "min1", minimum),
                    max1,
                    _float_attr(item, "max2", max1),
                    _float_attr(item, "min2", max1),
                ))
            except ValueError as exc:
                raise ValueError(f"Driver parameter {raw_name!r} has invalid driven mapping") from exc

    skeleton_bones = tuple(
        bone.get("name", "") for bone in skeleton_node.findall("bone")
    ) if skeleton_node is not None else ()

    return LindenVisualParameter(
        parameter_id=parameter_id,
        name=raw_name,
        label=element.get("label", raw_name),
        group=group,
        minimum=minimum,
        maximum=maximum,
        default=default,
        sex=element.get("sex", "both"),
        wearable=element.get("wearable", ""),
        edit_group=element.get("edit_group", ""),
        edit_group_order=_float_attr(element, "edit_group_order", 0.0),
        label_min=element.get("label_min", "Less"),
        label_max=element.get("label_max", "More"),
        mesh_file=mesh_file,
        kind=kind,
        morph_declared=morph_node is not None,
        volume_morphs=tuple(volume_morphs),
        driven_parameters=tuple(driven),
        skeleton_bones=skeleton_bones,
    )


def parse_linden_avatar_lad(source: XmlSource) -> LindenAvatarDefinition:
    """Parse XML text/bytes or a file path; preserve repeated IDs across contexts."""
    if isinstance(source, Path):
        root = ET.parse(source).getroot()
    elif isinstance(source, bytes):
        root = ET.fromstring(source)
    elif isinstance(source, str) and source.lstrip().startswith("<"):
        root = ET.fromstring(source)
    else:
        root = ET.parse(source).getroot()

    if root.tag != "linden_avatar":
        raise ValueError(f"Expected <linden_avatar>, got <{root.tag}>")

    parameters: list[LindenVisualParameter] = []
    skeleton = root.find("skeleton")
    if skeleton is not None:
        for parameter in skeleton.findall("param"):
            parameters.append(_parse_parameter(parameter, None))

    for mesh in root.findall("mesh"):
        mesh_file = mesh.get("file_name")
        for parameter in mesh.findall("param"):
            parameters.append(_parse_parameter(parameter, mesh_file))

    drivers = root.find("driver_parameters")
    if drivers is not None:
        for parameter in drivers.findall("param"):
            parameters.append(_parse_parameter(parameter, None))

    return LindenAvatarDefinition(
        version=root.get("version", ""),
        wearable_definition_version=root.get("wearable_definition_version", ""),
        parameters=tuple(parameters),
    )
