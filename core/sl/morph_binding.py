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


def _normalize_llm_meshes(meshes: Mapping[str, LlmMesh]) -> dict[str, LlmMesh]:
    """Normalize LLM lookup keys without silently accepting basename collisions."""
    result: dict[str, LlmMesh] = {}
    original_keys: dict[str, str] = {}
    for key, mesh in meshes.items():
        filename = PurePosixPath(str(key).replace("\\", "/")).name
        previous = original_keys.get(filename)
        if previous is not None:
            raise ValueError(
                f"LLM mesh keys {previous!r} and {key!r} both resolve to {filename!r}"
            )
        original_keys[filename] = str(key)
        result[filename] = mesh
    return result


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
    *,
    mesh_files: set[str] | frozenset[str] | None = None,
) -> LindenMorphResolution:
    """Match avatar_lad <param name> values to same-named .llm Morph records.

    Mesh lookup uses the basename of avatar_lad's file_name, case-sensitively.
    This is intentional: silently binding a parameter to a different mesh can
    deform the wrong part of the avatar.
    """
    normalized_meshes = _normalize_llm_meshes(meshes)
    bindings: list[LindenMorphBinding] = []
    missing_meshes: list[tuple[str, str]] = []
    missing_morphs: list[tuple[str, str]] = []
    normalized_filter = (
        {PurePosixPath(name.replace("\\", "/")).name for name in mesh_files}
        if mesh_files is not None else None
    )
    for parameter in definition.parameters:
        if parameter.kind != "morph" or not parameter.mesh_file:
            continue
        filename = PurePosixPath(parameter.mesh_file.replace("\\", "/")).name
        if normalized_filter is not None and filename not in normalized_filter:
            continue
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
    sex: str = "both",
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
        if sex != "both" and binding.sex not in ("both", sex):
            amount = binding.default
        if binding.morph_name not in asset.morphs:
            raise KeyError(
                f"Mesh {mesh_file!r} has no Morph {binding.morph_name!r} "
                f"required by visual parameter {binding.parameter_name!r}"
            )
        morph_weights[binding.morph_name] = amount
    return asset.apply_morphs(morph_weights)



@dataclass(frozen=True)
class LindenMorphAttributeResult:
    """Non-destructive native LLM normal, binormal and UV deformation."""
    normals: np.ndarray
    binormals: np.ndarray
    tex_coords: np.ndarray


def apply_linden_morph_attributes(
    llm_mesh: LlmMesh,
    bindings: tuple[LindenMorphBinding, ...] | list[LindenMorphBinding],
    values: Mapping[int | str, float],
    *,
    definition: LindenAvatarDefinition,
    mesh_file: str,
    sex: str = "both",
) -> LindenMorphAttributeResult:
    """Evaluate native LLM normal/binormal/UV deltas for one avatar mesh.

    Position deltas are evaluated by apply_linden_morph_parameters; this
    companion keeps the other three per-vertex attribute channels in sync.
    Returned arrays are copies and retain source-space values without an
    unverified normalization or coordinate conversion.
    """
    from .appearance_distortion import resolve_linden_effective_parameter_values

    if llm_mesh.normals is None or llm_mesh.binormals is None or llm_mesh.tex_coords is None:
        raise ValueError(f"LLM mesh {mesh_file!r} lacks normal, binormal or UV base data")
    normals = np.asarray(llm_mesh.normals, dtype=np.float64).copy()
    binormals = np.asarray(llm_mesh.binormals, dtype=np.float64).copy()
    tex_coords = np.asarray(llm_mesh.tex_coords, dtype=np.float64).copy()
    vertex_count = len(normals)
    if normals.shape != (vertex_count, 3) or binormals.shape != (vertex_count, 3):
        raise ValueError(f"LLM mesh {mesh_file!r} has invalid normal/binormal shapes")
    if tex_coords.shape != (vertex_count, 2):
        raise ValueError(f"LLM mesh {mesh_file!r} has invalid UV shape")

    effective = resolve_linden_effective_parameter_values(definition, values)
    morph_by_name = {morph.name: morph for morph in llm_mesh.morphs}
    for binding in bindings:
        if binding.mesh_file != mesh_file:
            continue
        raw = effective.get(
            binding.parameter_id,
            effective.get(binding.parameter_name, binding.default),
        )
        amount = float(raw)
        if not math.isfinite(amount):
            raise ValueError(f"Visual parameter {binding.parameter_name!r} is not finite")
        amount = min(binding.maximum, max(binding.minimum, amount))
        if sex != "both" and binding.sex not in ("both", sex):
            amount = binding.default
        morph = morph_by_name.get(binding.morph_name)
        if morph is None:
            raise KeyError(
                f"LLM mesh {mesh_file!r} has no Morph {binding.morph_name!r}"
            )
        for record in morph.vertices:
            index = record.vertex_index
            if index < 0 or index >= vertex_count:
                raise ValueError(
                    f"Morph {binding.morph_name!r} references vertex {index} outside {mesh_file!r}"
                )
            normals[index] += np.asarray(record.normal, dtype=np.float64) * amount
            binormals[index] += np.asarray(record.binormal, dtype=np.float64) * amount
            tex_coords[index] += np.asarray(record.tex_coord, dtype=np.float64) * amount

    if not (np.isfinite(normals).all() and np.isfinite(binormals).all()
            and np.isfinite(tex_coords).all()):
        raise ValueError(f"Morph attribute evaluation produced non-finite values for {mesh_file!r}")
    return LindenMorphAttributeResult(normals, binormals, tex_coords)


def apply_linden_appearance_morphs(
    definition: LindenAvatarDefinition,
    llm_meshes: Mapping[str, LlmMesh],
    assets: Mapping[str, MeshAsset],
    values: Mapping[int | str, float],
    *,
    sex: str = "both",
    mesh_files: set[str] | frozenset[str] | None = None,
) -> dict[str, np.ndarray]:
    """Apply all resolved Linden vertex Morphs to matching MeshAssets.

    Driver outputs are resolved first. Meshes are matched by avatar_lad file
    basename; the function returns fresh deformed position arrays and never
    mutates source MeshAsset positions, topology, UVs, or rig data.
    """
    from .appearance_distortion import resolve_linden_effective_parameter_values

    resolution = resolve_linden_morph_bindings(
        definition, llm_meshes, mesh_files=mesh_files,
    )
    if resolution.missing_meshes:
        details = ", ".join(f"{parameter}->{mesh}" for parameter, mesh in resolution.missing_meshes)
        raise ValueError(f"Missing LLM meshes required by avatar_lad: {details}")
    if resolution.missing_morphs:
        details = ", ".join(f"{mesh}:{morph}" for mesh, morph in resolution.missing_morphs)
        raise ValueError(f"Missing LLM Morph records required by avatar_lad: {details}")

    effective = resolve_linden_effective_parameter_values(definition, values)
    bindings_by_mesh = resolution.by_mesh
    results: dict[str, np.ndarray] = {}
    for mesh_file, bindings in bindings_by_mesh.items():
        asset = assets.get(mesh_file)
        if asset is None:
            raise ValueError(f"No MeshAsset supplied for avatar mesh {mesh_file!r}")
        results[mesh_file] = apply_linden_morph_parameters(
            asset, bindings, effective, mesh_file=mesh_file, sex=sex,
        )
    return results



def deform_linden_mesh_appearance(
    definition: LindenAvatarDefinition,
    llm_meshes: Mapping[str, LlmMesh],
    assets: Mapping[str, MeshAsset],
    values: Mapping[int | str, float],
    joint_world_matrices: Mapping[str, tuple[float, ...] | np.ndarray],
    *,
    mesh_file: str,
    sex: str = "both",
) -> np.ndarray:
    """Run avatar_lad Morphs first, then COLLADA skinning for one mesh.

    The caller supplies current joint world matrices after evaluating the
    Linden skeleton. This keeps parameter evaluation and generic skinning
    separate while providing a single preview/deformation entry point.
    """
    from core.skin.skinning import deform_skinned_positions

    morphed = apply_linden_appearance_morphs(
        definition, llm_meshes, assets, values, sex=sex,
        mesh_files={mesh_file},
    )
    asset = assets.get(mesh_file)
    if asset is None:
        raise ValueError(f"No MeshAsset supplied for avatar mesh {mesh_file!r}")
    positions = morphed.get(mesh_file, asset.positions.copy())
    return deform_skinned_positions(
        asset, joint_world_matrices, positions=positions,
    )


def deform_linden_mesh_appearance_from_skeleton(
    definition: LindenAvatarDefinition,
    skeleton,
    llm_meshes: Mapping[str, LlmMesh],
    assets: Mapping[str, MeshAsset],
    values: Mapping[int | str, float],
    *,
    mesh_file: str,
    sex: str = "both",
) -> np.ndarray:
    """Evaluate avatar_lad, build Viewer joint matrices, Morph, then skin.

    This is the integrated standalone preview path. The skeleton evaluator
    supplies local position/scale overrides, the LLJoint-compatible hierarchy
    evaluator creates current world matrices, and COLLADA LBS applies those
    matrices after vertex Morphs.
    """
    from .appearance_distortion import resolve_linden_effective_parameter_values
    from .skeletal_distortion import evaluate_linden_skeleton_parameters
    from .joint_transforms import evaluate_linden_joint_world_transforms

    effective = resolve_linden_effective_parameter_values(definition, values)
    local = evaluate_linden_skeleton_parameters(
        definition, skeleton, effective, sex=sex, mesh_file=mesh_file,
    )
    world = evaluate_linden_joint_world_transforms(skeleton, local.joints)
    column_major_world = {
        name: np.asarray(transform.world_matrix, dtype=np.float64).T.reshape(-1)
        for name, transform in world.items()
    }
    return deform_linden_mesh_appearance(
        definition, llm_meshes, assets, values, column_major_world,
        mesh_file=mesh_file, sex=sex,
    )


def deform_linden_llm_mesh_appearance(
    definition: LindenAvatarDefinition,
    skeleton,
    llm_meshes: Mapping[str, LlmMesh],
    assets: Mapping[str, MeshAsset],
    values: Mapping[int | str, float],
    *,
    mesh_file: str,
    sex: str = "both",
) -> np.ndarray:
    """Evaluate and skin a native Linden LLM mesh using Viewer pivot rules.

    Unlike the COLLADA path, native LLM files do not provide inverse-bind
    matrices. This path builds Viewer-style final skin matrices from the
    evaluated Linden joint world matrices and cumulative SUPPORT_BASE pivots,
    applies real LLM Morphs, then skins the weighted mesh.
    """
    from core.skin.skinning import deform_with_linden_packed_weights
    from .appearance_distortion import resolve_linden_effective_parameter_values
    from .skeletal_distortion import evaluate_linden_skeleton_parameters
    from .joint_transforms import evaluate_linden_joint_world_transforms
    from .viewer_joint_palette import build_linden_viewer_joint_palette

    asset = assets.get(mesh_file)
    llm_mesh = llm_meshes.get(mesh_file)
    if asset is None:
        raise ValueError(f"No MeshAsset supplied for Linden mesh {mesh_file!r}")
    if llm_mesh is None:
        raise ValueError(f"No decoded LLM supplied for Linden mesh {mesh_file!r}")
    effective = resolve_linden_effective_parameter_values(definition, values)
    local = evaluate_linden_skeleton_parameters(
        definition, skeleton, effective, sex=sex, mesh_file=mesh_file,
    )
    world = evaluate_linden_joint_world_transforms(skeleton, local.joints)
    palette = build_linden_viewer_joint_palette(
        skeleton, world, llm_mesh.skin_joints,
    )
    # Resolve only this mesh's Morph records. A single-mesh preview must not
    # require unrelated avatar_upper/avatar_lower/eyelash assets to be loaded.
    resolution = resolve_linden_morph_bindings(
        definition, {mesh_file: llm_mesh},
    )
    driven_parameter_ids = {
        driven.parameter_id
        for parameter in definition.parameters
        if parameter.kind == "driver"
        for driven in parameter.driven_parameters
    }
    optional_driven_morphs = {
        (parameter.mesh_file, parameter.name)
        for parameter in definition.parameters
        if parameter.kind == "morph" and parameter.parameter_id in driven_parameter_ids
    }
    # Viewer driver targets may be declared in avatar_lad for this mesh even
    # when the base LLM intentionally has no vertex Morph record for them.
    # Such absent driven targets are no-ops; missing directly editable Morphs
    # remain hard errors because silently dropping them would break sliders.
    missing_for_mesh = [
        item for item in resolution.missing_morphs
        if item[0] == mesh_file and (item[0], item[1]) not in optional_driven_morphs
    ]
    if missing_for_mesh:
        details = ", ".join(f"{mesh}:{morph}" for mesh, morph in missing_for_mesh)
        raise ValueError(f"Missing LLM Morph records required by avatar_lad: {details}")
    bindings = resolution.by_mesh.get(mesh_file, ())
    morphed = apply_linden_morph_parameters(
        asset, bindings, effective, mesh_file=mesh_file, sex=sex,
    )
    # Not every official Viewer base mesh is skinned. In particular,
    # avatar_eye.llm is an unweighted rigid attachment; Viewer renders it
    # in its mesh-local transform instead of requiring packed joint weights.
    # Keep its native Morph result and let the scene transform place it.
    if llm_mesh.packed_weights is None or not llm_mesh.has_weights:
        return morphed
    return deform_with_linden_packed_weights(
        morphed,
        llm_mesh.packed_weights,
        [entry.matrix_column_major for entry in palette],
    )

def deform_linden_scene_appearance(
    definition: LindenAvatarDefinition,
    llm_meshes: Mapping[str, LlmMesh],
    scene,
    values: Mapping[int | str, float],
    joint_world_matrices: Mapping[str, tuple[float, ...] | np.ndarray],
    *,
    sex: str = "both",
) -> dict[str, np.ndarray]:
    """Evaluate one appearance state across every rigged mesh in a MeshScene.

    Each mesh receives only the visual parameters bound to its own avatar_lad
    file. All meshes use the same evaluated joint-world matrix palette, while
    their own inverse-bind and bind-shape matrices remain authoritative.
    Source positions and scene topology are never mutated.
    """
    from core.asset.scene import MeshScene
    from core.skin.skinning import deform_skinned_positions

    if not isinstance(scene, MeshScene):
        raise TypeError("scene must be a MeshScene")

    # Resolve all direct vertex Morphs once. Meshes without visual-parameter
    # bindings retain their undeformed base positions but are still skinned.
    assets_by_file: dict[str, MeshAsset] = {}
    for geometry_id, asset in scene.meshes.items():
        mesh_file = PurePosixPath(
            str(asset.metadata.get("mesh_file", asset.name)).replace("\\", "/")
        ).name
        if mesh_file in assets_by_file:
            raise ValueError(f"Multiple scene meshes map to avatar mesh file {mesh_file!r}")
        assets_by_file[mesh_file] = asset

    morphed_by_file = apply_linden_appearance_morphs(
        definition, llm_meshes, assets_by_file, values, sex=sex,
        mesh_files=set(assets_by_file),
    )
    results: dict[str, np.ndarray] = {}
    for geometry_id, asset in scene.meshes.items():
        mesh_file = PurePosixPath(
            str(asset.metadata.get("mesh_file", asset.name)).replace("\\", "/")
        ).name
        positions = morphed_by_file.get(mesh_file, asset.positions)
        if asset.skin is None:
            raise ValueError(
                f"Scene mesh {geometry_id!r} ({asset.name!r}) has no skin weights"
            )
        results[geometry_id] = deform_skinned_positions(
            asset, joint_world_matrices, positions=positions,
        )
    return results

def deform_linden_scene_appearance_from_skeleton(
    definition: LindenAvatarDefinition,
    skeleton,
    llm_meshes: Mapping[str, LlmMesh],
    scene,
    values: Mapping[int | str, float],
    *,
    sex: str = "both",
) -> dict[str, np.ndarray]:
    """Evaluate each scene mesh's complete Linden appearance state and skin it.

    Unlike the low-level scene function, this entry point computes the
    mesh-specific skeleton/collision-volume distortion state from avatar_lad.
    It then applies that mesh's real vertex Morphs and COLLADA skin matrices.
    """
    from core.asset.scene import MeshScene
    from core.sl.appearance_engine import evaluate_linden_mesh_appearance
    from core.skin.skinning import deform_skinned_positions

    if not isinstance(scene, MeshScene):
        raise TypeError("scene must be a MeshScene")
    scene_mesh_files = {
        PurePosixPath(
            str(asset.metadata.get("mesh_file", asset.name)).replace("\\", "/")
        ).name
        for asset in scene.meshes.values()
    }
    resolution = resolve_linden_morph_bindings(
        definition, llm_meshes, mesh_files=scene_mesh_files,
    )
    if resolution.missing_meshes:
        details = ", ".join(
            f"{parameter}->{mesh}" for parameter, mesh in resolution.missing_meshes
        )
        raise ValueError(f"Missing LLM meshes required by avatar_lad: {details}")
    if resolution.missing_morphs:
        details = ", ".join(
            f"{mesh}:{morph}" for mesh, morph in resolution.missing_morphs
        )
        raise ValueError(f"Missing LLM Morph records required by avatar_lad: {details}")

    normalized_llm_meshes = _normalize_llm_meshes(llm_meshes)
    results: dict[str, np.ndarray] = {}
    seen_files: set[str] = set()
    for geometry_id, asset in scene.meshes.items():
        mesh_file = PurePosixPath(
            str(asset.metadata.get("mesh_file", asset.name)).replace("\\", "/")
        ).name
        if mesh_file in seen_files:
            raise ValueError(
                f"Multiple scene meshes map to avatar mesh file {mesh_file!r}"
            )
        seen_files.add(mesh_file)
        llm_mesh = normalized_llm_meshes.get(mesh_file)
        if llm_mesh is None:
            raise ValueError(f"No decoded LLM supplied for scene mesh {mesh_file!r}")
        bindings = resolution.by_mesh.get(mesh_file, ())
        appearance = evaluate_linden_mesh_appearance(
            definition, asset, bindings, skeleton, values,
            mesh_file=mesh_file, sex=sex,
        )
        if asset.skin is None:
            raise ValueError(
                f"Scene mesh {geometry_id!r} ({mesh_file!r}) has no skin weights"
            )
        world_matrices = {
            name: np.asarray(item.world_matrix, dtype=np.float64).T.reshape(-1)
            for name, item in appearance.joint_world_transforms.items()
        }
        results[geometry_id] = deform_skinned_positions(
            asset, world_matrices, positions=appearance.positions,
        )
    return results



def deform_linden_scene_llm_appearance(
    definition: LindenAvatarDefinition,
    skeleton,
    llm_meshes: Mapping[str, LlmMesh],
    scene,
    values: Mapping[int | str, float],
    *,
    sex: str = "both",
) -> dict[str, np.ndarray]:
    """Deform a multi-mesh native LLM scene with the actual Viewer skin path.

    Native LLM meshes use packed scalar weights and the Viewer-expanded joint
    render palette, not COLLADA inverse-bind matrices. Each scene MeshAsset is
    paired with its decoded LLM by normalized mesh filename; Morphs, skeletal
    distortions, base pivots and packed-weight interpolation are evaluated
    independently for every mesh.
    """
    from core.asset.scene import MeshScene

    if not isinstance(scene, MeshScene) or not scene.meshes:
        raise TypeError("scene must be a non-empty MeshScene")
    normalized_llm_meshes = _normalize_llm_meshes(llm_meshes)
    results: dict[str, np.ndarray] = {}
    seen_files: set[str] = set()
    for geometry_id, asset in scene.meshes.items():
        mesh_file = PurePosixPath(
            str(asset.metadata.get("mesh_file", asset.name)).replace("\\", "/")
        ).name
        if mesh_file in seen_files:
            raise ValueError(
                f"Multiple scene meshes map to avatar mesh file {mesh_file!r}"
            )
        seen_files.add(mesh_file)
        llm_mesh = normalized_llm_meshes.get(mesh_file)
        if llm_mesh is None:
            raise ValueError(f"No decoded LLM supplied for scene mesh {mesh_file!r}")
        results[geometry_id] = deform_linden_llm_mesh_appearance(
            definition, skeleton, {mesh_file: llm_mesh}, {mesh_file: asset},
            values, mesh_file=mesh_file, sex=sex,
        )
    return results
