import numpy as np
import pytest

from core.collada.coordinate_space import (
    collada_to_canonical_matrix,
    convert_column_major_matrix,
    convert_points_to_canonical,
)


def test_z_up_meter_scale_converts_points_to_y_up_meters():
    transform = collada_to_canonical_matrix("Z_UP", 0.01)
    converted = convert_points_to_canonical(
        np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
        transform,
    )
    np.testing.assert_allclose(converted, [
        [0.01, 0.0, 0.0],
        [0.0, 0.0, -0.01],
        [0.0, 0.01, 0.0],
    ])


def test_x_up_converts_source_positive_x_to_canonical_positive_y():
    transform = collada_to_canonical_matrix("X_UP", 1.0)
    converted = convert_points_to_canonical(np.asarray([[1.0, 0.0, 0.0]]), transform)
    np.testing.assert_allclose(converted, [[0.0, 1.0, 0.0]])


def test_skin_space_matrix_translation_is_converted_with_same_basis_and_units():
    source = np.eye(4, dtype=np.float64)
    source[:3, 3] = [0.125, 0.25, 0.5]
    flat_column_major = source.T.reshape(-1)
    converted = np.asarray(convert_column_major_matrix(
        flat_column_major, collada_to_canonical_matrix("Z_UP", 0.01),
    )).reshape(4, 4).T
    np.testing.assert_allclose(converted[:3, 3], [0.00125, 0.005, -0.0025])
    np.testing.assert_allclose(converted[:3, :3], np.eye(3))


@pytest.mark.parametrize("axis", ["BAD", "", "z-up"])
def test_unknown_up_axis_is_rejected(axis):
    with pytest.raises(ValueError, match="Unsupported COLLADA up_axis"):
        collada_to_canonical_matrix(axis, 1.0)


@pytest.mark.parametrize("meter", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_unit_scale_is_rejected(meter):
    with pytest.raises(ValueError, match="unit meter"):
        collada_to_canonical_matrix("Z_UP", meter)
