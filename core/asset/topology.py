"""Lightweight topology and normal utilities for SLHead's Blender-independent mesh core.

The API operates on indexed polygon faces and deliberately avoids an editable
half-edge/BMesh dependency. Geometry helpers return derived arrays and never
mutate the source MeshAsset.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

import numpy as np

from .model import MeshAsset


@dataclass(frozen=True)
class MeshTopology:
    vertex_neighbors: tuple[tuple[int, ...], ...]
    edge_faces: Mapping[tuple[int, int], tuple[int, ...]]
    boundary_edges: tuple[tuple[int, int], ...]
    non_manifold_edges: tuple[tuple[int, int], ...]

    @classmethod
    def build(cls, asset: MeshAsset) -> "MeshTopology":
        vertex_count = len(asset.positions)
        neighbors = [set() for _ in range(vertex_count)]
        edge_faces: dict[tuple[int, int], list[int]] = defaultdict(list)

        for face_index, face in enumerate(asset.faces):
            indices = [int(v) for v in face]
            if any(v < 0 or v >= vertex_count for v in indices):
                raise ValueError(f"Face {face_index} contains an out-of-range vertex index")
            if len(set(indices)) != len(indices):
                raise ValueError(f"Face {face_index} contains repeated vertex indices")
            for i, vertex in enumerate(indices):
                following = indices[(i + 1) % len(indices)]
                edge = (min(vertex, following), max(vertex, following))
                neighbors[vertex].add(following)
                neighbors[following].add(vertex)
                edge_faces[edge].append(face_index)

        frozen_edges = MappingProxyType(
            {edge: tuple(indices) for edge, indices in edge_faces.items()}
        )
        boundary = tuple(sorted(edge for edge, faces in frozen_edges.items() if len(faces) == 1))
        non_manifold = tuple(sorted(edge for edge, faces in frozen_edges.items() if len(faces) > 2))
        return cls(
            vertex_neighbors=tuple(tuple(sorted(items)) for items in neighbors),
            edge_faces=frozen_edges,
            boundary_edges=boundary,
            non_manifold_edges=non_manifold,
            _faces=tuple(tuple(int(v) for v in face) for face in asset.faces),
        )

    def face_normals(self, positions: np.ndarray) -> np.ndarray:
        """Return unit Newell normals for polygon faces; degenerate faces yield zero."""
        points = np.asarray(positions, dtype=np.float64)
        if points.shape != (len(self.vertex_neighbors), 3):
            raise ValueError("Positions must have shape (vertex_count, 3)")
        if not np.all(np.isfinite(points)):
            raise ValueError("Positions must be finite")
        normals = np.zeros((len(self._faces), 3), dtype=np.float64)
        for face_index, face in enumerate(self._faces):
            polygon = points[list(face)]
            following = np.roll(polygon, -1, axis=0)
            normal = np.array([
                np.sum((polygon[:, 1] - following[:, 1]) * (polygon[:, 2] + following[:, 2])),
                np.sum((polygon[:, 2] - following[:, 2]) * (polygon[:, 0] + following[:, 0])),
                np.sum((polygon[:, 0] - following[:, 0]) * (polygon[:, 1] + following[:, 1])),
            ])
            length = np.linalg.norm(normal)
            if length > 0.0:
                normals[face_index] = normal / length
        return normals

    def vertex_normals(self, positions: np.ndarray) -> np.ndarray:
        """Return area-weighted unit vertex normals; isolated/degenerate vertices are zero."""
        points = np.asarray(positions, dtype=np.float64)
        if points.shape != (len(self.vertex_neighbors), 3):
            raise ValueError("Positions must have shape (vertex_count, 3)")
        if not np.all(np.isfinite(points)):
            raise ValueError("Positions must be finite")
        accumulated = np.zeros_like(points)
        for face in self._faces:
            polygon = points[list(face)]
            following = np.roll(polygon, -1, axis=0)
            raw = np.array([
                np.sum((polygon[:, 1] - following[:, 1]) * (polygon[:, 2] + following[:, 2])),
                np.sum((polygon[:, 2] - following[:, 2]) * (polygon[:, 0] + following[:, 0])),
                np.sum((polygon[:, 0] - following[:, 0]) * (polygon[:, 1] + following[:, 1])),
            ])
            for vertex in face:
                accumulated[vertex] += raw
        lengths = np.linalg.norm(accumulated, axis=1)
        nonzero = lengths > 0.0
        accumulated[nonzero] /= lengths[nonzero, None]
        return accumulated

    def laplacian_smooth(self, values: np.ndarray, factor: float = 0.25,
                         iterations: int = 1, *, preserve_boundary: bool = False) -> np.ndarray:
        """Smooth per-vertex vectors/scalars using uniform neighbor averaging."""
        source = np.asarray(values, dtype=np.float64)
        if source.ndim < 1 or source.shape[0] != len(self.vertex_neighbors):
            raise ValueError("Values first dimension must match topology vertex count")
        if not np.all(np.isfinite(source)):
            raise ValueError("Values must be finite")
        if not 0.0 <= factor <= 1.0 or iterations < 0:
            raise ValueError("Factor must be in [0, 1] and iterations non-negative")

        result = source.copy()
        fixed: set[int] = set()
        if preserve_boundary:
            fixed = {vertex for edge in self.boundary_edges for vertex in edge}

        for _ in range(iterations):
            updated = result.copy()
            for index, adjacent in enumerate(self.vertex_neighbors):
                if index in fixed or not adjacent:
                    continue
                average = result[list(adjacent)].mean(axis=0)
                updated[index] = (1.0 - factor) * result[index] + factor * average
            result = updated
        return result

    def smooth_morph_deltas(self, deltas: np.ndarray, factor: float = 0.25,
                            iterations: int = 1, *, preserve_boundary: bool = False) -> np.ndarray:
        """Convenience wrapper for smoothing (vertex_count, 3) Morph deltas."""
        values = np.asarray(deltas, dtype=np.float64)
        if values.shape != (len(self.vertex_neighbors), 3):
            raise ValueError("Morph deltas must have shape (vertex_count, 3)")
        return self.laplacian_smooth(
            values, factor, iterations, preserve_boundary=preserve_boundary
        )

    _faces: tuple[tuple[int, ...], ...] = ()
