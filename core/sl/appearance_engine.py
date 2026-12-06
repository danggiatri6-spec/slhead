"""Per-mesh unified Linden appearance evaluation for SLHead.

One call resolves Viewer driver values, applies real sparse/dense LLM vertex
Morphs, and evaluates the same parameter state against skeleton and collision
volume transforms. The returned arrays are new; the source MeshAsset is not
mutated.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from core.asset.model import MeshAsset
from .appearance_distortion import (
    LindenAppearanceDistortions,
    resolve_linden_effective_parameter_values,
    evaluate_linden_appearance_distortions,
)
from .avatar_lad_xml import LindenAvatarDefinition
from .morph_binding import LindenMorphBinding, apply_linden_morph_parameters
from .skeleton_xml import LindenSkeletonDefinition


@dataclass(frozen=True)
class LindenMeshAppearanceResult:
    mesh_file: str
    effective_parameter_values: dict[int | str, float]
    positions: np.ndarray
    distortions: LindenAppearanceDistortions


def evaluate_linden_mesh_appearance(
    definition: LindenAvatarDefinition,
    asset: MeshAsset,
    bindings: tuple[LindenMorphBinding, ...] | list[LindenMorphBinding],
    skeleton: LindenSkeletonDefinition,
    values: Mapping[int | str, float],
    *,
    mesh_file: str,
    sex: str = "both",
) -> LindenMeshAppearanceResult:
    """Evaluate one avatar mesh and its global rig/volume state together.

    Bindings must be the resolved avatar_lad-to-LLM bindings for this mesh.
    Driver outputs are resolved before geometry and rig evaluation. The caller
    can invoke this once per loaded SL mesh, sharing the same base skeleton and
    parameter values between desktop and cloud runtimes.
    """
    effective = resolve_linden_effective_parameter_values(definition, values)
    positions = apply_linden_morph_parameters(
        asset, bindings, effective, mesh_file=mesh_file, sex=sex,
    )
    distortions = evaluate_linden_appearance_distortions(
        definition, effective, skeleton=skeleton, mesh_file=mesh_file, sex=sex,
    )
    return LindenMeshAppearanceResult(
        mesh_file=mesh_file,
        effective_parameter_values=effective,
        positions=positions,
        distortions=distortions,
    )
