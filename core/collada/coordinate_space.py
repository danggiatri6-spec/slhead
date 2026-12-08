"""Explicit COLLADA source-axis/unit conversion to SLHead's canonical Y-up meters.

The conversion is applied consistently to positions and every skin-space matrix.
Matrices in the asset model are stored as COLLADA column-major 4x4 values.
"""
from __future__ import annotations

import numpy as np


def collada_to_canonical_matrix(up_axis: str = "Y_UP", meter: float = 1.0) -> np.ndarray:
    """Return the homogeneous source-to-Y_UP/meters coordinate transform."""
    axis = str(up_axis).strip().upper()
    if axis not in {"X_UP", "Y_UP", "Z_UP"}:
        raise ValueError(f"Unsupported COLLADA up_axis: {up_axis!r}")
    scale = float(meter)
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("COLLADA unit meter must be finite and greater than zero")

    rotation = {
        "Y_UP": np.eye(3, dtype=np.float64),
        # Right-handed +90 degree rotation around X: source +Z becomes target +Y.
        "Z_UP": np.asarray([[1.0, 0.0, 0.0],
                            [0.0, 0.0, 1.0],
                            [0.0, -1.0, 0.0]], dtype=np.float64),
        # Right-handed +90 degree rotation around Z: source +X becomes target +Y.
        "X_UP": np.asarray([[0.0, -1.0, 0.0],
                            [1.0, 0.0, 0.0],
                            [0.0, 0.0, 1.0]], dtype=np.float64),
    }[axis]
    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = rotation * scale
    return result


def convert_points_to_canonical(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    """Convert row-major point arrays with a homogeneous source-to-target matrix."""
    values = np.asarray(points, dtype=np.float64)
    matrix = np.asarray(transform, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 3:
        raise ValueError("Points must have shape (vertex_count, 3)")
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("Coordinate transform must be a finite 4x4 matrix")
    return values @ matrix[:3, :3].T + matrix[:3, 3]


def convert_column_major_matrix(values, transform: np.ndarray) -> tuple[float, ...]:
    """Conjugate a COLLADA matrix into canonical coordinates: C M C^-1."""
    flat = np.asarray(values, dtype=np.float64)
    coordinate = np.asarray(transform, dtype=np.float64)
    if flat.size != 16 or not np.isfinite(flat).all():
        raise ValueError("COLLADA transform must contain 16 finite values")
    if coordinate.shape != (4, 4) or not np.isfinite(coordinate).all():
        raise ValueError("Coordinate transform must be a finite 4x4 matrix")
    source_matrix = flat.reshape(4, 4).T
    try:
        converted = coordinate @ source_matrix @ np.linalg.inv(coordinate)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Coordinate transform is not invertible") from exc
    return tuple(converted.T.reshape(-1).tolist())
