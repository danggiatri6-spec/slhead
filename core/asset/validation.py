"""Non-destructive asset integrity checks."""
from __future__ import annotations
from dataclasses import dataclass, field
from .model import MeshAsset, SparseMorphTarget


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
    if asset.bind_shape_matrix is not None and len(asset.bind_shape_matrix) != 16:
        report.errors.append("Bind Shape Matrix must contain 16 values")
    joint_name_list = asset.skeleton.joint_names
    joint_names = set(joint_name_list)
    if len(joint_names) != len(joint_name_list):
        report.errors.append("Skeleton joint names must be unique")
    for joint in asset.skeleton.joints:
        if joint.inverse_bind_matrix is not None and len(joint.inverse_bind_matrix) != 16:
            report.errors.append(f"Joint {joint.name!r} inverse bind matrix must contain 16 values")
        if joint.bind_transform is not None and len(joint.bind_transform) != 16:
            report.errors.append(f"Joint {joint.name!r} bind transform must contain 16 values")
        if joint.parent is not None and joint.parent not in joint_names:
            report.errors.append(f"Joint {joint.name!r} has missing parent {joint.parent!r}")
        if joint.parent == joint.name:
            report.errors.append(f"Joint {joint.name!r} cannot parent itself")
    # Parent links must form a forest; detect indirect cycles before exporter recursion.
    parent_by_name = {joint.name: joint.parent for joint in asset.skeleton.joints}
    for joint in asset.skeleton.joints:
        visited: set[str] = set()
        current = joint.name
        while current is not None and current in parent_by_name:
            if current in visited:
                report.errors.append(f"Skeleton hierarchy contains a cycle involving {current!r}")
                break
            visited.add(current)
            current = parent_by_name[current]
    if asset.skin is None:
        report.warnings.append("Mesh has no skin controller; it is not a rigged mesh")
    else:
        report.errors.extend(asset.skin.validate(len(asset.positions)))
        missing = set(asset.skin.joint_names) - set(asset.skeleton.joint_names)
        if missing:
            report.errors.append(f"Skin references joints missing from skeleton: {sorted(missing)}")
    for name, morph in asset.morphs.items():
        if isinstance(morph, SparseMorphTarget):
            if len(morph.vertex_indices) and morph.vertex_indices.max() >= len(asset.positions):
                report.errors.append(f"Sparse Morph {name!r} has vertex indices outside the base mesh")
        elif morph.deltas.shape != asset.positions.shape:
            report.errors.append(f"Morph {name!r} does not match base vertex array")
    return report
