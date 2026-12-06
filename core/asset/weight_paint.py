"""Seam-aware skin-weight painting and smoothing without Blender dependencies."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import heapq
from typing import Iterable

import numpy as np

from .model import MeshAsset, SkinWeights


@dataclass(frozen=True)
class WeldedPaintTopology:
    """A paint graph that treats coincident UV-seam vertices as one surface vertex."""
    source_to_welded: tuple[int, ...]
    welded_to_sources: tuple[tuple[int, ...], ...]
    neighbors: tuple[tuple[int, ...], ...]
    positions: np.ndarray

    @classmethod
    def build(cls, asset: MeshAsset, tolerance: float = 1e-6) -> "WeldedPaintTopology":
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("Weld tolerance must be finite and positive")
        points = np.asarray(asset.positions, dtype=np.float64)
        if not np.all(np.isfinite(points)):
            raise ValueError("Mesh positions must be finite")

        parent = list(range(len(points)))

        def find(value: int) -> int:
            while parent[value] != value:
                parent[value] = parent[parent[value]]
                value = parent[value]
            return value

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)

        # Spatial hashing plus neighboring cells avoids an O(n^2) seam search.
        buckets: dict[tuple[int, int, int], list[int]] = defaultdict(list)
        offsets = [(x, y, z) for x in (-1, 0, 1)
                   for y in (-1, 0, 1) for z in (-1, 0, 1)]
        for index, point in enumerate(points):
            cell = tuple(int(np.floor(float(value) / tolerance)) for value in point)
            for offset in offsets:
                key = tuple(cell[axis] + offset[axis] for axis in range(3))
                for other in buckets.get(key, ()):
                    if float(np.linalg.norm(point - points[other])) <= tolerance:
                        union(index, other)
            buckets[cell].append(index)

        roots: dict[int, int] = {}
        groups: list[list[int]] = []
        source_to_welded = []
        for source in range(len(points)):
            root = find(source)
            if root not in roots:
                roots[root] = len(groups)
                groups.append([])
            welded = roots[root]
            groups[welded].append(source)
            source_to_welded.append(welded)

        adjacency = [set() for _ in groups]
        for face_index, face in enumerate(asset.faces):
            indices = [int(v) for v in face]
            if len(set(indices)) != len(indices):
                raise ValueError(f"Face {face_index} contains repeated vertices")
            if any(v < 0 or v >= len(points) for v in indices):
                raise ValueError(f"Face {face_index} contains out-of-range vertex")
            collapsed = [source_to_welded[v] for v in indices]
            for i, vertex in enumerate(collapsed):
                following = collapsed[(i + 1) % len(collapsed)]
                if vertex != following:
                    adjacency[vertex].add(following)
                    adjacency[following].add(vertex)

        welded_positions = np.asarray(
            [points[group].mean(axis=0) for group in groups], dtype=np.float64
        ).reshape((-1, 3))
        welded_positions.setflags(write=False)
        return cls(
            tuple(source_to_welded),
            tuple(tuple(group) for group in groups),
            tuple(tuple(sorted(items)) for items in adjacency),
            welded_positions,
        )

    def validate_vertex_count(self, vertex_count: int) -> None:
        if len(self.source_to_welded) != vertex_count:
            raise ValueError("Paint topology does not match skin-weight vertex count")


def _rows_to_dense(skin: SkinWeights, vertex_count: int) -> np.ndarray:
    if len(skin.vertex_influences) != vertex_count:
        raise ValueError("Skin influence rows do not match paint topology")
    dense = np.zeros((vertex_count, len(skin.joint_names)), dtype=np.float64)
    for vertex, row in enumerate(skin.vertex_influences):
        for joint, weight in row:
            if joint < 0 or joint >= len(skin.joint_names):
                raise ValueError(f"Vertex {vertex} references an invalid joint")
            if not np.isfinite(weight) or weight < 0:
                raise ValueError(f"Vertex {vertex} has an invalid weight")
            dense[vertex, joint] += weight
    return dense


def _normalize_row(values: np.ndarray, max_influences: int, epsilon: float) -> np.ndarray:
    row = np.maximum(np.asarray(values, dtype=np.float64), 0.0)
    if max_influences < 1:
        raise ValueError("max_influences must be positive")
    if len(row) > max_influences:
        keep = np.argsort(row)[-max_influences:]
        filtered = np.zeros_like(row)
        filtered[keep] = row[keep]
        row = filtered
    total = float(row.sum())
    if total <= epsilon:
        raise ValueError("Weight operation produced a vertex with no influences")
    return row / total


def _welded_dense(skin: SkinWeights, topology: WeldedPaintTopology) -> np.ndarray:
    topology.validate_vertex_count(len(skin.vertex_influences))
    dense = _rows_to_dense(skin, len(topology.source_to_welded))
    result = np.zeros((len(topology.welded_to_sources), len(skin.joint_names)))
    for welded, sources in enumerate(topology.welded_to_sources):
        result[welded] = dense[list(sources)].mean(axis=0)
    return result


def _expand_rows(
    skin: SkinWeights, topology: WeldedPaintTopology, welded_values: np.ndarray,
    *, max_influences: int, epsilon: float,
) -> SkinWeights:
    rows = []
    for welded in topology.source_to_welded:
        normalized = _normalize_row(welded_values[welded], max_influences, epsilon)
        rows.append([(int(index), float(normalized[index]))
                     for index in np.flatnonzero(normalized > epsilon)])
    return SkinWeights(skin.joint_names, rows)


def _distances(topology: WeldedPaintTopology, start: int) -> np.ndarray:
    count = len(topology.neighbors)
    if start < 0 or start >= count:
        raise ValueError("Brush center vertex is out of range")
    distances = np.full(count, np.inf, dtype=np.float64)
    distances[start] = 0.0
    queue = [(0.0, start)]
    while queue:
        distance, vertex = heapq.heappop(queue)
        if distance != distances[vertex]:
            continue
        for neighbor in topology.neighbors[vertex]:
            step = float(np.linalg.norm(
                topology.positions[vertex] - topology.positions[neighbor]
            ))
            candidate = distance + step
            if candidate < distances[neighbor]:
                distances[neighbor] = candidate
                heapq.heappush(queue, (candidate, neighbor))
    return distances


def paint_weight_brush(
    skin: SkinWeights,
    topology: WeldedPaintTopology,
    center_vertex: int,
    joint_index: int,
    target_weight: float,
    radius: float,
    strength: float = 1.0,
    *,
    max_influences: int = 4,
    epsilon: float = 1e-8,
) -> SkinWeights:
    """Geodesic brush stroke; seam duplicates receive identical final weights."""
    if joint_index < 0 or joint_index >= len(skin.joint_names):
        raise ValueError("Brush joint index is out of range")
    if not np.isfinite(target_weight) or not 0.0 <= target_weight <= 1.0:
        raise ValueError("Target weight must be in [0, 1]")
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Brush radius must be finite and positive")
    if not np.isfinite(strength) or not 0.0 <= strength <= 1.0:
        raise ValueError("Brush strength must be in [0, 1]")
    values = _welded_dense(skin, topology)
    center = topology.source_to_welded[center_vertex] if 0 <= center_vertex < len(topology.source_to_welded) else -1
    distances = _distances(topology, center)
    for vertex, distance in enumerate(distances):
        if distance > radius:
            continue
        falloff = max(0.0, 1.0 - distance / radius)
        amount = strength * falloff
        old = values[vertex].copy()
        current = float(old[joint_index])
        desired = current + (target_weight - current) * amount
        remaining = float(old.sum() - current)
        values[vertex, joint_index] = desired
        if remaining > epsilon:
            scale = (1.0 - desired) / remaining
            for index in range(len(old)):
                if index != joint_index:
                    values[vertex, index] = old[index] * scale
        elif desired < 1.0:
            values[vertex, joint_index] = 1.0
    return _expand_rows(skin, topology, values, max_influences=max_influences, epsilon=epsilon)


def smooth_skin_weights(
    skin: SkinWeights,
    topology: WeldedPaintTopology,
    factor: float = 0.5,
    iterations: int = 1,
    *,
    max_influences: int = 4,
    epsilon: float = 1e-8,
) -> SkinWeights:
    """Smooth weights over welded surface adjacency, preserving UV seam continuity."""
    if not np.isfinite(factor) or not 0.0 <= factor <= 1.0 or iterations < 0:
        raise ValueError("Factor must be in [0, 1] and iterations non-negative")
    values = _welded_dense(skin, topology)
    for _ in range(iterations):
        updated = values.copy()
        for vertex, neighbors in enumerate(topology.neighbors):
            if not neighbors:
                continue
            average = values[list(neighbors)].mean(axis=0)
            updated[vertex] = (1.0 - factor) * values[vertex] + factor * average
        values = updated
    return _expand_rows(skin, topology, values, max_influences=max_influences, epsilon=epsilon)
