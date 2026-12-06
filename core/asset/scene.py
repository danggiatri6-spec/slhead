"""Scene-level asset container for multi-geometry COLLADA documents."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

from .model import MeshAsset


@dataclass
class MeshScene:
    """Collection of independent meshes keyed by source COLLADA geometry ID."""
    meshes: Mapping[str, MeshAsset]
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        normalized = dict(self.meshes)
        if not normalized:
            raise ValueError("A MeshScene must contain at least one mesh")
        if any(not key for key in normalized):
            raise ValueError("MeshScene geometry IDs must be non-empty")
        if any(not isinstance(mesh, MeshAsset) for mesh in normalized.values()):
            raise TypeError("MeshScene values must be MeshAsset instances")
        self.meshes = normalized

    def __len__(self) -> int:
        return len(self.meshes)

    def __iter__(self):
        return iter(self.meshes)

    def __getitem__(self, geometry_id: str) -> MeshAsset:
        return self.meshes[geometry_id]

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(mesh.name for mesh in self.meshes.values())