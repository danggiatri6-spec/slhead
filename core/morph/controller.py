"""Apply shared facial slider values to a MeshAsset."""
from __future__ import annotations

from typing import Mapping

import numpy as np

from core.asset.model import MeshAsset
from .sliders import slider_weights


def apply_slider_values(asset: MeshAsset, values: Mapping[str, float]) -> np.ndarray:
    """Return slider-deformed positions without mutating the source asset.

    Missing MorphTargets are reported explicitly instead of silently displaying
    controls that cannot affect the current head.
    """
    weights = slider_weights(values)
    missing = sorted(set(weights) - set(asset.morphs))
    if missing:
        raise ValueError(
            "This head has no geometry data for slider MorphTarget(s): "
            + ", ".join(missing)
        )
    return asset.apply_morphs(weights)
