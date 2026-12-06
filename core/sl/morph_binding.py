"""Resolve Linden avatar visual parameters to decoded native mesh Morphs."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Mapping
import math

import numpy as np

from core.asset.model import MeshAsset
from .avatar_lad_xml import LindenAvatarDefinition
from .llm import LlmMesh


@dataclass(frozen=True)
class LindenMorphBinding:
    parameter_id: int
    parameter_name: str
    mesh_file: str
    morph_name: str
    minimum: float
    maximum: float
    default: float
    sex: str
    wearable: str
    edit_group: str


@dataclass(frozen=True)
class LindenMorphResolution:
    bindings: tuple[LindenMorphBinding, ...]
    missing_meshes: tuple[tuple[str, str], ...]
    missing_morphs: tuple[tuple[str, str], ...]

    @property
    def by_mesh(self) -> dict[str, tuple[LindenMorphBinding, ...]]:
        result: dict[str, list[LindenMorphBinding]] = {}
        for binding in self.bindings:
            result.setdefault(binding.mesh_file, []).append(binding)
        return {key: tuple(value) for key, value in result.items()}


def resolve_linden_morph_bindings(
    definition: LindenAvatarDefinition,
    meshes: Mapping[str, LlmMesh],
) -> LindenMorphResolution:
    """Match avatar_lad <param name> values to same-named .llm Morph records.

    Mesh lookup uses the basename of avatar_lad's file_name, case-sensitively.
    This is intentional: silently binding a parameter to a different mesh can
    deform the wrong part of the avatar.
    """
    normalized_meshes = {
        PurePosixPath(key.replace("\\", "/")).name: mesh
        for key, mesh in meshes.items()
    }
    bindings: list[LindenMorphBinding] = []
    missing_meshes: list[tuple[str, str]] = []
    missing_morphs: list[tuple[str, str]] = []
    for parameter in definition.parameters:
        if parameter.kind != "morph" or not parameter.mesh_file:
            continue
        filename = PurePosixPath(parameter.mesh_file.replace("\\", "/")).name
        mesh = normalized_meshes.get(filename)
        if mesh is None:
            missing_meshes.append((parameter.name, filename))
            continue
        available = {morph.name for morph in mesh.morphs}
        if parameter.name not in available:
            missing_morphs.append((filename, parameter.name))
            continue
        bindings.append(LindenMorphBinding(
            parameter_id=parameter.parameter_id,
            parameter_name=parameter.name,
            mesh_file=filename,
            morph_name=parameter.name,
            minimum=parameter.minimum,
            maximum=parameter.maximum,
            default=parameter.default,
            sex=parameter.sex,
            wearable=parameter.wearable,
            edit_group=parameter.edit_group,
        ))
    return LindenMorphResolution(
        bindings=tuple(bindings),
        missing_meshes=tuple(missing_meshes),
        missing_morphs=tuple(missing_morphs),
    )



def apply_linden_morph_parameters(
    asset: MeshAsset,
    bindings: tuple[LindenMorphBinding, ...] | list[LindenMorphBinding],
    values: Mapping[int | str, float],
    *,
    mesh_file: str,
) -> np.ndarray:
    """Evaluate direct Linden visual parameters against one mesh's real Morphs.

    Values may be keyed by visual-parameter ID or parameter name. Omitted
    values use the XML default; supplied values are clamped to the parameter
    range. Driver-parameter curves and volume morphs are intentionally not
    evaluated by this direct-morph function.
    """
    morph_weights: dict[str, float] = {}
    for binding in bindings:
        if binding.mesh_file != mesh_file:
            continue
        raw = values.get(binding.parameter_id, values.get(binding.parameter_name, binding.default))
        amount = float(raw)
        if not math.isfinite(amount):
            raise ValueError(f"Visual parameter {binding.parameter_name!r} is not finite")
        amount = min(binding.maximum, max(binding.minimum, amount))
        if binding.morph_name not in asset.morphs:
            raise KeyError(
                f"Mesh {mesh_file!r} has no Morph {binding.morph_name!r} "
                f"required by visual parameter {binding.parameter_name!r}"
            )
        morph_weights[binding.morph_name] = amount
    return asset.apply_morphs(morph_weights)
