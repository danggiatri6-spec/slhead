"""Non-destructive asset integrity checks."""
from __future__ import annotations
from dataclasses import dataclass, field
from .model import MeshAsset


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def validate_asset(asset: MeshAsset) -> ValidationReport:
    report = ValidationReport()
    if asset.positions.size == 0:
        report.errors.append("Mesh has no vertices")
    if asset.faces.size == 0:
        report.errors.append("Mesh has no faces")
    if asset.uvs is None:
        report.warnings.append("Mesh has no UV set 0")
    elif not asset.uvs.size:
        report.errors.append("UV set 0 is empty")
    elif asset.face_uv_indices is None:
        report.warnings.append("UV coordinates exist but per-face-corner UV indices are missing; seam-safe export is not possible")
    if asset.skin is None:
        report.warnings.append("Mesh has no skin controller; it is not a rigged mesh")
    else:
        report.errors.extend(asset.skin.validate(len(asset.positions)))
        missing = set(asset.skin.joint_names) - set(asset.skeleton.joint_names)
        if missing:
            report.errors.append(f"Skin references joints missing from skeleton: {sorted(missing)}")
    for name, morph in asset.morphs.items():
        if morph.deltas.shape != asset.positions.shape:
            report.errors.append(f"Morph {name!r} does not match base vertex array")
    return report
