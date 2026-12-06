"""Shared facial slider schema for desktop and cloud clients.

Slider definitions describe controls only. A slider changes geometry only when
the imported/created asset contains the matching MorphTarget.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping


@dataclass(frozen=True)
class SliderDefinition:
    key: str
    label: str
    category: str
    morph_key: str
    minimum: float = 0.0
    maximum: float = 100.0
    default: float = 50.0
    description: str = ""

    def __post_init__(self) -> None:
        if not self.key or not self.morph_key:
            raise ValueError("Slider key and morph key are required")
        if self.minimum >= self.maximum:
            raise ValueError(f"Slider {self.key!r} minimum must be below maximum")
        if not self.minimum <= self.default <= self.maximum:
            raise ValueError(f"Slider {self.key!r} default must be within its range")

    def normalize(self, value: float) -> float:
        """Map UI range to signed morph weight [-1, 1], centered at default."""
        value = float(value)
        if not self.minimum <= value <= self.maximum:
            raise ValueError(
                f"Slider {self.key!r} value {value} outside "
                f"[{self.minimum}, {self.maximum}]"
            )
        if value >= self.default:
            span = self.maximum - self.default
            return 0.0 if span == 0 else (value - self.default) / span
        span = self.default - self.minimum
        return 0.0 if span == 0 else (value - self.default) / span


_DEFINITIONS = (
    ("face_width", "Face Width", "overall", "face_width"),
    ("face_length", "Face Length", "overall", "face_length"),
    ("face_depth", "Face Depth", "overall", "face_depth"),
    ("head_scale", "Head Scale", "overall", "head_scale"),
    ("forehead_height", "Forehead Height", "forehead", "forehead_height"),
    ("forehead_width", "Forehead Width", "forehead", "forehead_width"),
    ("brow_ridge", "Brow Ridge", "forehead", "brow_ridge"),
    ("brow_height", "Brow Height", "eyes", "brow_height"),
    ("brow_spacing", "Brow Spacing", "eyes", "brow_spacing"),
    ("eye_size", "Eye Size", "eyes", "eye_size"),
    ("eye_spacing", "Eye Spacing", "eyes", "eye_spacing"),
    ("eye_depth", "Eye Depth", "eyes", "eye_depth"),
    ("eye_tilt", "Eye Tilt", "eyes", "eye_tilt"),
    ("upper_eyelid", "Upper Eyelid", "eyes", "upper_eyelid"),
    ("lower_eyelid", "Lower Eyelid", "eyes", "lower_eyelid"),
    ("nose_length", "Nose Length", "nose", "nose_length"),
    ("nose_width", "Nose Width", "nose", "nose_width"),
    ("nose_bridge", "Nose Bridge", "nose", "nose_bridge"),
    ("nose_tip", "Nose Tip", "nose", "nose_tip"),
    ("nostril_width", "Nostril Width", "nose", "nostril_width"),
    ("cheek_fullness", "Cheek Fullness", "cheeks", "cheek_fullness"),
    ("cheekbone_width", "Cheekbone Width", "cheeks", "cheekbone_width"),
    ("cheekbone_height", "Cheekbone Height", "cheeks", "cheekbone_height"),
    ("jaw_width", "Jaw Width", "jaw", "jaw_width"),
    ("jaw_angle", "Jaw Angle", "jaw", "jaw_angle"),
    ("chin_width", "Chin Width", "jaw", "chin_width"),
    ("chin_height", "Chin Height", "jaw", "chin_height"),
    ("chin_projection", "Chin Projection", "jaw", "chin_projection"),
    ("mouth_width", "Mouth Width", "mouth", "mouth_width"),
    ("upper_lip_fullness", "Upper Lip Fullness", "mouth", "upper_lip_fullness"),
    ("lower_lip_fullness", "Lower Lip Fullness", "mouth", "lower_lip_fullness"),
)

DEFAULT_SLIDERS: tuple[SliderDefinition, ...] = tuple(
    SliderDefinition(key, label, category, morph_key)
    for key, label, category, morph_key in _DEFINITIONS
)
SLIDERS_BY_KEY: Mapping[str, SliderDefinition] = MappingProxyType(
    {definition.key: definition for definition in DEFAULT_SLIDERS}
)


def get_slider(key: str) -> SliderDefinition:
    try:
        return SLIDERS_BY_KEY[key]
    except KeyError as exc:
        raise KeyError(f"Unknown facial slider: {key}") from exc


def slider_weights(values: Mapping[str, float]) -> dict[str, float]:
    """Convert UI slider values to MorphTarget weights.

    Multiple controls may intentionally target the same morph; their weights
    are summed so the mesh model can apply them in one deterministic pass.
    """
    weights: dict[str, float] = {}
    for key, value in values.items():
        definition = get_slider(key)
        weight = definition.normalize(value)
        if weight:
            weights[definition.morph_key] = weights.get(definition.morph_key, 0.0) + weight
    return weights
