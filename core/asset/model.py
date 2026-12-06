"""Canonical in-memory asset model shared by desktop and cloud runtimes."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping
import numpy as np


@dataclass(frozen=True)
class Joint:
    name: str
    parent: str | None = None
    inverse_bind_matrix: tuple[float, ...] | None = None
    # COLLADA column-major 4x4 local transform in the bind pose.
    bind_transform: tuple[float, ...] | None = None


@dataclass
class Skeleton:
    joints: list[Joint] = field(default_factory=list)

    @property
    def joint_names(self) -> tuple[str, ...]:
        return tuple(j.name for j in self.joints)


@dataclass
class SkinWeights:
    joint_names: tuple[str, ...]
    vertex_influences: list[list[tuple[int, float]]]

    def validate(self, vertex_count: int, tolerance: float = 1e-4) -> list[str]:
        errors: list[str] = []
        if not np.isfinite(tolerance) or tolerance < 0:
            return ["skin validation tolerance must be finite and non-negative"]
        if len(self.vertex_influences) != vertex_count:
            errors.append(f"skin influence rows {len(self.vertex_influences)} != vertices {vertex_count}")
        for vertex, influences in enumerate(self.vertex_influences):
            if not influences:
                continue
            if any(not isinstance(index, (int, np.integer)) or index < 0 or index >= len(self.joint_names)
                   for index, _ in influences):
                errors.append(f"vertex {vertex}: joint index out of range")
            try:
                weights = np.asarray([weight for _, weight in influences], dtype=np.float64)
            except (TypeError, ValueError):
                errors.append(f"vertex {vertex}: skin weights must be numeric")
                continue
            if not np.isfinite(weights).all():
                errors.append(f"vertex {vertex}: skin weights must be finite")
                continue
            if np.any(weights < -tolerance):
                errors.append(f"vertex {vertex}: negative skin weight")
            total = float(weights.sum())
            if abs(total - 1.0) > tolerance:
                errors.append(f"vertex {vertex}: weights sum to {total:.6g}, expected 1")
        return errors


@dataclass
class MorphTarget:
    name: str
    deltas: np.ndarray

    def __post_init__(self) -> None:
        self.deltas = np.asarray(self.deltas, dtype=np.float64)
        if self.deltas.ndim != 2 or self.deltas.shape[1] != 3:
            raise ValueError("Morph deltas must have shape (vertex_count, 3)")
        if not np.isfinite(self.deltas).all():
            raise ValueError("Morph deltas must be finite")


@dataclass(frozen=True)
class SparseMorphTarget:
    """Sparse relative vertex offsets, suitable for large Linden/MakeHuman targets."""
    name: str
    vertex_indices: np.ndarray
    deltas: np.ndarray

    def __post_init__(self) -> None:
        indices = np.asarray(self.vertex_indices, dtype=np.int64)
        deltas = np.asarray(self.deltas, dtype=np.float64)
        if indices.ndim != 1:
            raise ValueError("Sparse Morph vertex indices must be one-dimensional")
        if deltas.shape != (len(indices), 3):
            raise ValueError("Sparse Morph deltas must have shape (index_count, 3)")
        if len(indices) and (np.any(indices < 0) or len(np.unique(indices)) != len(indices)):
            raise ValueError("Sparse Morph indices must be unique non-negative integers")
        if not np.all(np.isfinite(deltas)):
            raise ValueError("Sparse Morph deltas must be finite")
        indices = indices.copy()
        deltas = deltas.copy()
        indices.setflags(write=False)
        deltas.setflags(write=False)
        object.__setattr__(self, "vertex_indices", indices)
        object.__setattr__(self, "deltas", deltas)


@dataclass
class MeshAsset:
    name: str
    positions: np.ndarray
    faces: np.ndarray
    uvs: np.ndarray | None = None
    skeleton: Skeleton = field(default_factory=Skeleton)
    skin: SkinWeights | None = None
    morphs: Mapping[str, MorphTarget | SparseMorphTarget] = field(default_factory=dict)
    metadata: dict[str, object] = field(default_factory=dict)
    # Per-face-corner UV indices preserve seams where one position has multiple UVs.
    face_uv_indices: np.ndarray | None = None
    bind_shape_matrix: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        self.positions = np.asarray(self.positions, dtype=np.float64)
        self.faces = np.asarray(self.faces, dtype=np.int64)
        if self.positions.ndim != 2 or self.positions.shape[1] != 3:
            raise ValueError("Positions must have shape (vertex_count, 3)")
        if not np.isfinite(self.positions).all():
            raise ValueError("Positions must be finite")
        if self.faces.ndim != 2 or self.faces.shape[1] < 3:
            raise ValueError("Faces must have shape (face_count, vertices_per_face>=3)")
        if self.uvs is not None:
            self.uvs = np.asarray(self.uvs, dtype=np.float64)
            if self.uvs.ndim != 2 or self.uvs.shape[1] != 2:
                raise ValueError("UVs must have shape (uv_count, 2)")
            if not np.isfinite(self.uvs).all():
                raise ValueError("UVs must be finite")
        if self.faces.size and (self.faces.min() < 0 or self.faces.max() >= len(self.positions)):
            raise ValueError("Face index out of range")
        if self.face_uv_indices is not None:
            self.face_uv_indices = np.asarray(self.face_uv_indices, dtype=np.int64)
            if self.face_uv_indices.shape != self.faces.shape:
                raise ValueError("Face UV indices must have the same shape as faces")
            if self.uvs is None:
                raise ValueError("Face UV indices require a UV coordinate table")
            if self.face_uv_indices.size and (self.face_uv_indices.min() < 0 or self.face_uv_indices.max() >= len(self.uvs)):
                raise ValueError("Face UV index out of range")
        if self.bind_shape_matrix is not None:
            matrix = np.asarray(self.bind_shape_matrix, dtype=np.float64)
            if matrix.size != 16 or not np.isfinite(matrix).all():
                raise ValueError("Bind Shape Matrix must contain 16 finite values")

    def apply_morphs(self, weights: Mapping[str, float]) -> np.ndarray:
        """Return deformed positions without mutating topology, UVs, rig or base positions."""
        result = self.positions.copy()
        for name, amount in weights.items():
            if name not in self.morphs:
                raise KeyError(f"Unknown morph target: {name}")
            morph = self.morphs[name]
            weight = float(amount)
            if not np.isfinite(weight):
                raise ValueError(f"Morph {name!r} weight must be finite")
            if isinstance(morph, SparseMorphTarget):
                if len(morph.vertex_indices) and morph.vertex_indices.max() >= len(self.positions):
                    raise ValueError(f"Sparse Morph {name!r} vertex index out of range")
                result[morph.vertex_indices] += morph.deltas * weight
            else:
                delta = morph.deltas
                if delta.shape != self.positions.shape:
                    raise ValueError(f"Morph {name!r} vertex count/shape mismatch")
                result += delta * weight
        if not np.isfinite(result).all():
            raise ValueError("Morph deformation produced non-finite positions")
        return result
