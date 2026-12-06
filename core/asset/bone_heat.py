"""Standalone harmonic bone-weight generation for polygon meshes.

Uses non-negative cotangent edge conductances and a matrix-free conjugate-gradient
Dirichlet solver. This is an independent harmonic-weight implementation, not
Blender's heat method or VATs' tufted-cover algorithm.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence
import numpy as np

from .model import SkinWeights


@dataclass(frozen=True)
class BoneHeatResult:
    joint_names: tuple[str, ...]
    vertex_influences: tuple[tuple[tuple[int, float], ...], ...]
    iterations: tuple[int, ...]
    residuals: tuple[float, ...]

    def as_lists(self) -> list[list[tuple[int, float]]]:
        return [list(row) for row in self.vertex_influences]

    def to_skin_weights(self) -> SkinWeights:
        return SkinWeights(self.joint_names, self.as_lists())


def _cotangent_edge_weights(positions: np.ndarray, faces: np.ndarray, *, epsilon: float):
    weights: dict[tuple[int, int], float] = {}
    for face_index, face in enumerate(faces):
        if len(face) != 3:
            raise ValueError(f"Bone heat requires triangulated faces; face {face_index} is not a triangle")
        a, b, c = (int(v) for v in face)
        if len({a, b, c}) != 3:
            raise ValueError(f"Face {face_index} contains repeated vertices")
        pa, pb, pc = positions[[a, b, c]]
        cross = float(np.linalg.norm(np.cross(pb - pa, pc - pa)))
        if cross <= epsilon:
            continue
        cot_a = float(np.dot(pb - pa, pc - pa) / cross)
        cot_b = float(np.dot(pa - pb, pc - pb) / cross)
        cot_c = float(np.dot(pa - pc, pb - pc) / cross)
        for edge, cot in (((b, c), cot_a), ((a, c), cot_b), ((a, b), cot_c)):
            key = (min(edge), max(edge))
            weights[key] = weights.get(key, 0.0) + max(0.0, cot) * 0.5
    return {edge: weight for edge, weight in weights.items() if weight > epsilon}


def _cg_solve(diagonal, adjacency, free_vertices, rhs, *, tolerance, max_iterations):
    if len(free_vertices) == 0:
        return np.empty(0, dtype=np.float64), 0, 0.0
    local = {int(vertex): index for index, vertex in enumerate(free_vertices)}
    local_diag = diagonal[free_vertices]
    if np.any(local_diag <= 0.0):
        raise ValueError("Unanchored or isolated vertices make the harmonic system singular")

    def multiply(vector):
        result = local_diag * vector
        for global_i, local_i in local.items():
            for global_j, conductance in adjacency[global_i]:
                local_j = local.get(global_j)
                if local_j is not None:
                    result[local_i] -= conductance * vector[local_j]
        return result

    x = np.zeros(len(free_vertices), dtype=np.float64)
    residual = rhs - multiply(x)
    z = residual / local_diag
    direction = z.copy()
    rz = float(np.dot(residual, z))
    initial = float(np.linalg.norm(residual))
    if initial <= tolerance:
        return x, 0, initial
    target = tolerance * max(1.0, initial)
    for iteration in range(1, max_iterations + 1):
        product = multiply(direction)
        denom = float(np.dot(direction, product))
        if denom <= np.finfo(np.float64).eps:
            break
        alpha = rz / denom
        x += alpha * direction
        residual -= alpha * product
        norm = float(np.linalg.norm(residual))
        if norm <= target:
            return x, iteration, norm
        z = residual / local_diag
        next_rz = float(np.dot(residual, z))
        if not np.isfinite(next_rz) or rz <= 0.0:
            break
        direction = z + (next_rz / rz) * direction
        rz = next_rz
    norm = float(np.linalg.norm(residual))
    if norm > target:
        raise RuntimeError(f"Bone heat conjugate-gradient solver did not converge (residual {norm:.3g})")
    return x, iteration, norm


def generate_bone_heat_weights(
    positions: np.ndarray,
    faces: np.ndarray,
    joint_names: Sequence[str],
    seed_weights: Mapping[str, Mapping[int, float]],
    *,
    max_influences: int = 4,
    tolerance: float = 1e-8,
    max_iterations: int = 2000,
    epsilon: float = 1e-12,
) -> BoneHeatResult:
    """Generate normalized harmonic skin weights from per-joint pinned vertices.

    Each seed map contains vertex indices and fixed weights in [0, 1]. Every
    connected component must contain a positive seed. Output rows retain at
    most max_influences positive weights.
    """
    points = np.asarray(positions, dtype=np.float64)
    triangles = np.asarray(faces, dtype=np.int64)
    names = tuple(str(name) for name in joint_names)
    if points.ndim != 2 or points.shape[1] != 3 or not np.all(np.isfinite(points)):
        raise ValueError("Positions must be a finite (vertex_count, 3) array")
    if triangles.ndim != 2 or triangles.shape[1] != 3:
        raise ValueError("Faces must be a triangular (face_count, 3) array")
    if triangles.size and (triangles.min() < 0 or triangles.max() >= len(points)):
        raise ValueError("Face index out of range")
    if not names or len(set(names)) != len(names):
        raise ValueError("Joint names must be non-empty and unique")
    if max_influences < 1 or tolerance <= 0 or max_iterations < 1 or epsilon <= 0:
        raise ValueError("Solver limits must be positive")
    if set(seed_weights) - set(names):
        raise ValueError("Seed weights contain unknown joint names")

    edge_weights = _cotangent_edge_weights(points, triangles, epsilon=epsilon)
    adjacency = [[] for _ in range(len(points))]
    diagonal = np.zeros(len(points), dtype=np.float64)
    for (a, b), weight in edge_weights.items():
        adjacency[a].append((b, weight))
        adjacency[b].append((a, weight))
        diagonal[a] += weight
        diagonal[b] += weight

    pins: dict[str, dict[int, float]] = {}
    pinned_vertices: set[int] = set()
    for name in names:
        values = {int(vertex): float(weight) for vertex, weight in seed_weights.get(name, {}).items()}
        for vertex, weight in values.items():
            if vertex < 0 or vertex >= len(points):
                raise ValueError(f"Joint {name!r} seed vertex {vertex} is out of range")
            if not np.isfinite(weight) or not 0.0 <= weight <= 1.0:
                raise ValueError(f"Joint {name!r} seed weights must be finite and in [0, 1]")
        pins[name] = values
        pinned_vertices.update(vertex for vertex, weight in values.items() if weight > 0.0)

    visited: set[int] = set()
    for start in range(len(points)):
        if start in visited:
            continue
        stack, component = [start], []
        visited.add(start)
        while stack:
            vertex = stack.pop()
            component.append(vertex)
            for neighbor, _ in adjacency[vertex]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    stack.append(neighbor)
        if not any(vertex in pinned_vertices for vertex in component):
            raise ValueError("Every connected mesh component needs at least one positive seed")

    free = np.asarray([i for i in range(len(points)) if i not in pinned_vertices], dtype=np.int64)
    raw = np.zeros((len(names), len(points)), dtype=np.float64)
    counts, residuals = [], []
    local_free = {int(vertex): index for index, vertex in enumerate(free)}
    for joint_index, name in enumerate(names):
        fixed = pins[name]
        for vertex, value in fixed.items():
            raw[joint_index, vertex] = value
        rhs = np.zeros(len(free), dtype=np.float64)
        for vertex, local_index in local_free.items():
            for neighbor, conductance in adjacency[vertex]:
                if neighbor in fixed:
                    rhs[local_index] += conductance * fixed[neighbor]
        solution, count, residual = _cg_solve(
            diagonal, adjacency, free, rhs,
            tolerance=tolerance, max_iterations=max_iterations,
        )
        raw[joint_index, free] = solution
        counts.append(count)
        residuals.append(residual)

    raw = np.maximum(raw, 0.0)
    rows = []
    for vertex in range(len(points)):
        column = raw[:, vertex]
        if not np.any(column > epsilon):
            raise ValueError(f"Vertex {vertex} has no positive influence; add a seed or inspect topology")
        selected = np.argsort(column)[::-1][:max_influences]
        selected = [int(index) for index in selected if column[index] > epsilon]
        total = float(np.sum(column[selected]))
        rows.append(tuple((index, float(column[index] / total)) for index in selected))
    return BoneHeatResult(names, tuple(rows), tuple(counts), tuple(residuals))
