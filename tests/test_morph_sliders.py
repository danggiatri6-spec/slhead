import numpy as np
import pytest

from core.asset.model import MeshAsset, MorphTarget
from core.morph import DEFAULT_SLIDERS, apply_slider_values, get_slider, slider_weights


def test_default_slider_catalog_has_thirty_unique_controls():
    keys = [slider.key for slider in DEFAULT_SLIDERS]
    assert len(keys) >= 30
    assert len(set(keys)) == len(keys)
    assert all(slider.minimum == 0 and slider.maximum == 100 and slider.default == 50 for slider in DEFAULT_SLIDERS)


def test_slider_normalizes_to_signed_morph_weight():
    slider = get_slider("jaw_width")
    assert slider.normalize(0) == -1
    assert slider.normalize(50) == 0
    assert slider.normalize(100) == 1
    assert slider_weights({"jaw_width": 75}) == {"jaw_width": 0.5}


def test_slider_value_outside_range_is_rejected():
    with pytest.raises(ValueError):
        slider_weights({"eye_size": 101})


def test_slider_applies_morph_without_mutating_base_asset():
    positions = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    delta = np.array([[0., 0., 0.], [0.2, 0., 0.], [0., 0., 0.]])
    mesh = MeshAsset(
        "test-head",
        positions,
        np.array([[0, 1, 2]]),
        morphs={"jaw_width": MorphTarget("jaw_width", delta)},
    )
    result = apply_slider_values(mesh, {"jaw_width": 100})
    assert np.allclose(result[1], [1.2, 0., 0.])
    assert np.array_equal(mesh.positions, positions)


def test_slider_reports_missing_head_morph_data():
    mesh = MeshAsset("head-without-morphs", np.zeros((3, 3)), np.array([[0, 1, 2]]))
    with pytest.raises(ValueError, match="no geometry data"):
        apply_slider_values(mesh, {"face_width": 80})
