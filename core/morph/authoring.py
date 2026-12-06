"""Topology-preserving vertex-mask sculpt primitives for authoring shape morphs."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from core.asset.model import MeshAsset, MorphTarget


@dataclass(frozen=True)
class VertexMask:
    weights: np.ndarray

    def __post_init__(self) -> None:
        values = np.asarray(self.weights, dtype=np.float64)
        if values.ndim != 1:
            raise ValueError("Vertex mask must be a one-dimensional array")
        if not np.all(np.isfinite(values)) or np.any(values < 0) or np.any(values > 1):
            raise ValueError("Vertex mask weights must be finite values in [0, 1]")
        values = values.copy()
        values.setflags(write=False)
        object.__setattr__(self, "weights", values)

    @classmethod
    def from_vertex_indices(cls, vertex_count: int, indices: list[int] | tuple[int, ...],
                            weight: float = 1.0) -> "VertexMask":
        if vertex_count < 0 or not 0 <= weight <= 1:
            raise ValueError("Invalid vertex count or mask weight")
        values = np.zeros(vertex_count, dtype=np.float64)
        for index in indices:
            if index < 0 or index >= vertex_count:
                raise IndexError(f"Vertex index {index} out of range")
            values[index] = weight
        return cls(values)

    @classmethod
    def from_brush(cls, positions: np.ndarray, center: tuple[float, float, float],
                   radius: float, *, falloff: float = 2.0) -> "VertexMask":
        """Build a smooth Gaussian brush mask in object-space coordinates."""
        points = np.asarray(positions, dtype=np.float64)
        origin = np.asarray(center, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("Positions must have shape (vertex_count, 3)")
        if origin.shape != (3,) or not np.all(np.isfinite(origin)):
            raise ValueError("Brush center must contain three finite coordinates")
        if radius <= 0 or falloff <= 0:
            raise ValueError("Brush radius and falloff must be positive")
        distance = np.linalg.norm(points - origin, axis=1)
        weights = np.zeros(len(points), dtype=np.float64)
        inside = distance <= radius
        weights[inside] = np.exp(-0.5 * (distance[inside] / (radius / falloff)) ** 2)
        return cls(weights)

    @classmethod
    def from_half_space(cls, positions: np.ndarray, axis: int, plane: float,
                        *, positive_side: bool = True) -> "VertexMask":
        """Select one side of a configurable anatomical symmetry plane."""
        points = np.asarray(positions, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("Positions must have shape (vertex_count, 3)")
        if axis not in (0, 1, 2) or not np.isfinite(plane):
            raise ValueError("Axis must be 0, 1 or 2 and plane must be finite")
        side = points[:, axis] >= plane if positive_side else points[:, axis] <= plane
        return cls(side.astype(np.float64))

    @classmethod
    def from_symmetric_brush(cls, positions: np.ndarray,
                             center: tuple[float, float, float], radius: float,
                             *, symmetry_axis: int, symmetry_plane: float = 0.0,
                             falloff: float = 2.0) -> "VertexMask":
        """Paint a brush and its mirrored counterpart across a symmetry plane."""
        origin = np.asarray(center, dtype=np.float64)
        if origin.shape != (3,) or symmetry_axis not in (0, 1, 2):
            raise ValueError("Invalid brush center or symmetry axis")
        mirrored = origin.copy()
        mirrored[symmetry_axis] = 2.0 * symmetry_plane - origin[symmetry_axis]
        first = cls.from_brush(positions, tuple(origin), radius, falloff=falloff)
        second = cls.from_brush(positions, tuple(mirrored), radius, falloff=falloff)
        return first.combine(second, "max")

    def combine(self, other: "VertexMask", operation: str = "max") -> "VertexMask":
        if self.weights.shape != other.weights.shape:
            raise ValueError("Cannot combine masks with different vertex counts")
        if operation == "max":
            values = np.maximum(self.weights, other.weights)
        elif operation == "add":
            values = np.clip(self.weights + other.weights, 0.0, 1.0)
        elif operation == "subtract":
            values = np.clip(self.weights - other.weights, 0.0, 1.0)
        elif operation == "intersect":
            values = self.weights * other.weights
        else:
            raise ValueError(f"Unknown mask operation: {operation}")
        return VertexMask(values)


class MorphAuthoringSession:
    """Accumulate sculpt strokes into a non-destructive per-vertex morph delta."""

    def __init__(self, asset: MeshAsset, name: str):
        if not name:
            raise ValueError("Morph target name is required")
        self.asset = asset
        self.name = name
        self._deltas = np.zeros_like(asset.positions, dtype=np.float64)

    def push(self, center: tuple[float, float, float], radius: float,
             direction: tuple[float, float, float], strength: float,
             *, falloff: float = 2.0, mask: VertexMask | None = None,
             symmetry_axis: int | None = None, symmetry_plane: float = 0.0) -> None:
        vector = np.asarray(direction, dtype=np.float64)
        if vector.shape != (3,) or not np.all(np.isfinite(vector)):
            raise ValueError("Sculpt direction must contain three finite values")
        if not np.isfinite(strength):
            raise ValueError("Sculpt strength must be finite")
        if mask is not None and mask.weights.shape != (len(self.asset.positions),):
            raise ValueError("Sculpt mask vertex count does not match the asset")
        if symmetry_axis is None:
            brush = VertexMask.from_brush(self.asset.positions, center, radius, falloff=falloff)
        else:
            brush = VertexMask.from_symmetric_brush(
                self.asset.positions, center, radius, symmetry_axis=symmetry_axis,
                symmetry_plane=symmetry_plane, falloff=falloff
            )
        if mask is not None:
            brush = brush.combine(mask, "intersect")
        directions = np.broadcast_to(vector, self.asset.positions.shape).copy()
        if symmetry_axis is not None and vector[symmetry_axis] != 0:
            original_side = np.sign(float(center[symmetry_axis]) - symmetry_plane)
            if original_side == 0:
                raise ValueError("Symmetric brush center must be off the symmetry plane")
            vertex_side = self.asset.positions[:, symmetry_axis] - symmetry_plane
            flip = np.sign(vertex_side) != original_side
            directions[flip, symmetry_axis] *= -1.0
        self._deltas += brush.weights[:, None] * directions * float(strength)

    def smooth_step(self, factor: float = 0.25) -> None:
        """Relax deltas over mesh adjacency without changing base mesh topology."""
        if not 0 <= factor <= 1:
            raise ValueError("Smoothing factor must be in [0, 1]")
        neighbors = [set() for _ in range(len(self.asset.positions))]
        for face in self.asset.faces:
            for i, vertex in enumerate(face):
                neighbors[int(vertex)].update(int(v) for j, v in enumerate(face) if j != i)
        updated = self._deltas.copy()
        for index, adjacent in enumerate(neighbors):
            if adjacent:
                average = self._deltas[list(adjacent)].mean(axis=0)
                updated[index] = (1.0 - factor) * self._deltas[index] + factor * average
        self._deltas = updated

    def build(self) -> MorphTarget:
        return MorphTarget(self.name, self._deltas.copy())

    def commit(self, *, replace: bool = False) -> MorphTarget:
        if self.name in self.asset.morphs and not replace:
            raise ValueError(f"Morph target {self.name!r} already exists")
        target = self.build()
        morphs = dict(self.asset.morphs)
        morphs[self.name] = target
        self.asset.morphs = morphs
        return target
