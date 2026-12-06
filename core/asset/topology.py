"""Lightweight topology utilities for SLHead's Blender-independent mesh core.

The API operates on MeshAsset's indexed polygon faces. It intentionally avoids
an editable half-edge/BMesh data structure: SL head authoring is primarily
topology-preserving, so compact adjacency tables are sufficient for the first
runtime implementation.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .model import MeshAsset


@dataclass(frozen=True)
class MeshTopology:
    vertex_neighbors: tuple[tuple[int, ...], ...]
    edge_faces: dict[tuple[int, int], tuple[int, ...]]
    boundary_edges: tuple[tuple[int, int], ...]
    non_manifold_edges: tuple[tuple[int, int], ...]

    @classmethod
    def build(cls, asset: MeshAsset) -> "MeshTopology":
        neighbors = [set() for _ in range(len(asset.positions))]
        edge_faces: dict[tuple[int, int], list[int]] = defaultdict(list)

        for face_index, face in enumerate(asset.faces):
            indices = [int(v) for v in face]
            if len(set(indices)) != len(indices):
                raise ValueError(f"Face {face_index} contains repeated vertex indices")
            for i, vertex in enumerate(indices):
                following = indices[(i + 1) % len(indices)]
                edge = (min(vertex, following), max(vertex, following))
                neighbors[vertex].add(following)
                neighbors[following].add(vertex)
                edge_faces[edge].append(face_index)

        frozen_edges = {edge: tuple(indices) for edge, indices in edge_faces.items()}
        boundary = tuple(sorted(edge for edge, faces in frozen_edges.items() if len(faces) == 1))
        non_manifold = tuple(sorted(edge for edge, faces in frozen_edges.items() if len(faces) > 2))
        return cls(
            vertex_neighbors=tuple(tuple(sorted(items)) for items in neighbors),
            edge_faces=frozen_edges,
            boundary_edges=boundary,
            non_manifold_edges=non_manifold,
        )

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
