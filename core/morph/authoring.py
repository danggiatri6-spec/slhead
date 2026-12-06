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
        object.__setattr__(self, "weights", values.copy())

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
             *, falloff: float = 2.0) -> None:
        vector = np.asarray(direction, dtype=np.float64)
        if vector.shape != (3,) or not np.all(np.isfinite(vector)):
            raise ValueError("Sculpt direction must contain three finite values")
        if not np.isfinite(strength):
            raise ValueError("Sculpt strength must be finite")
        mask = VertexMask.from_brush(self.asset.positions, center, radius, falloff=falloff)
        self._deltas += mask.weights[:, None] * vector[None, :] * float(strength)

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
