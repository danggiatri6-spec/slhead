"""Faithful evaluator for Linden avatar_lad driver parameters."""
from __future__ import annotations

from dataclasses import dataclass
import math

from .avatar_lad_xml import LindenAvatarDefinition, LindenVisualParameter


@dataclass(frozen=True)
class LindenDrivenValue:
    driver_id: int
    driver_name: str
    target: LindenVisualParameter
    value: float


def evaluate_linden_driver(
    definition: LindenAvatarDefinition,
    driver: LindenVisualParameter,
    input_value: float,
    *,
    ignore_missing_targets: bool = False,
) -> tuple[LindenDrivenValue, ...]:
    """Evaluate one <param_driver> using the Viewer piecewise-linear curve.

    The driver value is clamped to its own min/max. Each <driven> entry maps
    that input through min1/max1/max2/min2 to the target parameter's range.
    """
    if driver.kind != "driver":
        raise ValueError(f"Parameter {driver.name!r} is not a Linden driver")
    value = float(input_value)
    if not math.isfinite(value):
        raise ValueError("Linden driver input must be finite")
    driver_min = driver.minimum
    driver_max = driver.maximum
    value = min(driver_max, max(driver_min, value))

    results: list[LindenDrivenValue] = []
    for entry in driver.driven_parameters:
        min1 = driver_min if entry.min1 is None else entry.min1
        max1 = driver_max if entry.max1 is None else entry.max1
        max2 = max1 if entry.max2 is None else entry.max2
        min2 = max1 if entry.min2 is None else entry.min2
        targets = definition.by_id.get(entry.parameter_id, ())
        if not targets:
            if ignore_missing_targets:
                continue
            raise ValueError(
                f"Driver {driver.name!r} references missing parameter ID {entry.parameter_id}"
            )
        for target in targets:
            driven_min = target.minimum
            driven_max = target.maximum
            if value <= min1:
                if min1 == max1 and min1 <= driver_min:
                    driven_value = driven_max
                else:
                    driven_value = driven_min
            elif value <= max1:
                driven_value = driven_min + (
                    (value - min1) / (max1 - min1)
                ) * (driven_max - driven_min)
            elif value <= max2:
                driven_value = driven_max
            elif value <= min2:
                driven_value = driven_max + (
                    (value - max2) / (min2 - max2)
                ) * (driven_min - driven_max)
            else:
                driven_value = driven_max if max2 >= driver_max else driven_min

            results.append(LindenDrivenValue(
                driver_id=driver.parameter_id,
                driver_name=driver.name,
                target=target,
                value=driven_value,
            ))
    return tuple(results)
