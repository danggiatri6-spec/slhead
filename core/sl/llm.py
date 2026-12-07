"""Strict reader for Linden Binary Mesh (.llm) files.

The reader implements the documented little-endian base-mesh and LOD layouts.
It preserves source-space data and packed SL skin weights; it does not guess
skeleton expansion order or coordinate-system conversions.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math
import struct
from typing import TypeAlias

import numpy as np

from core.asset.model import MeshAsset, SparseMorphTarget, SkinWeights

LlmSource: TypeAlias = bytes | bytearray | memoryview | str | Path
MAGIC = b"Linden Binary Mesh 1.0"
END_MORPHS = b"End Morphs"
MAX_VERTICES = 2_000_000
MAX_FACES = 2_000_000
MAX_MORPH_VERTICES = 2_000_000


class LlmFormatError(ValueError):
    """Malformed, truncated, or unsupported Linden Binary Mesh data."""


@dataclass(frozen=True)
class LlmMorphVertex:
    vertex_index: int
    coord: tuple[float, float, float]
    normal: tuple[float, float, float]
    binormal: tuple[float, float, float]
    tex_coord: tuple[float, float]


@dataclass(frozen=True)
class LlmMorph:
    name: str
    vertices: tuple[LlmMorphVertex, ...]


@dataclass(frozen=True)
class LlmMesh:
    is_lod: bool
    has_weights: bool
    has_detail_tex_coords: bool
    position: tuple[float, float, float]
    rotation_angles: tuple[float, float, float]
    rotation_order: int
    scale: tuple[float, float, float]
    positions: np.ndarray | None
    normals: np.ndarray | None
    binormals: np.ndarray | None
    tex_coords: np.ndarray | None
    detail_tex_coords: np.ndarray | None
    packed_weights: np.ndarray | None
    faces: np.ndarray
    skin_joints: tuple[str, ...]
    morphs: tuple[LlmMorph, ...]
    vertex_remaps: tuple[tuple[int, int], ...]
    trailing_bytes: int = 0

    def to_skin_weights(
        self,
        expanded_joint_pairs: tuple[tuple[str, str | None], ...] | list[tuple[str, str | None]],
    ) -> SkinWeights:
        """Decode Linden's packed scalar weights using an explicit expanded joint table.

        Each float stores a 1-based pair slot in its integer part and an
        interpolation factor in its fractional part. The slot selects a
        primary joint and its following child. This table is deliberately
        supplied by the caller because it depends on the mesh's expanded
        skeleton traversal, not merely on the file's skin-joint name table.
        """
        if self.is_lod or not self.has_weights or self.packed_weights is None:
            raise LlmFormatError("This mesh has no base-mesh skin weights")
        pairs = tuple(expanded_joint_pairs)
        if not pairs:
            raise LlmFormatError("Expanded joint pair table cannot be empty")
        declared = set(self.skin_joints)
        for slot, pair in enumerate(pairs):
            if len(pair) != 2:
                raise LlmFormatError(f"Expanded joint slot {slot} must contain (primary, child)")
            primary, child = pair
            if not primary or primary not in declared:
                raise LlmFormatError(f"Expanded joint slot {slot} has unknown primary joint {primary!r}")
            if child is not None and child not in declared:
                raise LlmFormatError(f"Expanded joint slot {slot} has unknown child joint {child!r}")

        influences: list[list[tuple[int, float]]] = []
        joint_index = {name: index for index, name in enumerate(self.skin_joints)}
        for vertex, raw in enumerate(self.packed_weights.tolist()):
            value = float(raw)
            if not math.isfinite(value) or value < 0:
                raise LlmFormatError(f"Vertex {vertex} has invalid packed weight {value!r}")
            if value == 0.0:
                influences.append([])
                continue
            one_based_slot = math.floor(value)
            fraction = value - one_based_slot
            if one_based_slot < 1 or one_based_slot > len(pairs):
                raise LlmFormatError(
                    f"Vertex {vertex} packed joint slot {one_based_slot} is outside "
                    f"the expanded table of {len(pairs)} slots"
                )
            primary, child = pairs[one_based_slot - 1]
            row = [(joint_index[primary], 1.0 - fraction)]
            if fraction > 1e-7:
                if child is None:
                    raise LlmFormatError(
                        f"Vertex {vertex} interpolates from terminal joint {primary!r}"
                    )
                row.append((joint_index[child], fraction))
            influences.append([(index, weight) for index, weight in row if weight > 1e-7])

        result = SkinWeights(self.skin_joints, influences)
        errors = result.validate(len(self.packed_weights))
        if errors:
            raise LlmFormatError("Decoded skin weights failed validation: " + "; ".join(errors[:5]))
        return result

    def to_skin_weights_from_skeleton(self, skeleton) -> SkinWeights:
        """Decode weights using an expanded pair table built from Linden skeleton XML."""
        from .skin_weights import build_linden_expanded_joint_pairs

        pairs = build_linden_expanded_joint_pairs(skeleton, self.skin_joints)
        return self.to_skin_weights(pairs)

    def to_mesh_asset(
        self,
        name: str = "Linden Mesh",
        *,
        expanded_joint_pairs: tuple[tuple[str, str | None], ...] | list[tuple[str, str | None]] | None = None,
    ) -> MeshAsset:
        if self.is_lod or self.positions is None or self.tex_coords is None:
            raise LlmFormatError("Only a base LLM mesh can be converted to MeshAsset")
        deltas: dict[str, SparseMorphTarget] = {}
        for morph in self.morphs:
            raw_indices = np.asarray(
                [item.vertex_index for item in morph.vertices], dtype=np.int64
            )
            raw_deltas = np.asarray(
                [item.coord for item in morph.vertices], dtype=np.float64
            ).reshape((-1, 3))
            # Coalesce repeated records deterministically before constructing the
            # immutable sparse target.
            indices, inverse = np.unique(raw_indices, return_inverse=True)
            compact = np.zeros((len(indices), 3), dtype=np.float64)
            if len(indices):
                np.add.at(compact, inverse, raw_deltas)
            deltas[morph.name] = SparseMorphTarget(morph.name, indices, compact)
        asset = MeshAsset(
            name=name,
            positions=self.positions.copy(),
            faces=self.faces.copy(),
            uvs=self.tex_coords.copy(),
            morphs=deltas,
        )
        if expanded_joint_pairs is not None:
            asset.skin = self.to_skin_weights(expanded_joint_pairs)
        asset.metadata.update({
            "format": "Linden Binary Mesh 1.0",
            "llm_is_lod": False,
            "llm_position": self.position,
            "llm_rotation_angles": self.rotation_angles,
            "llm_rotation_order": self.rotation_order,
            "llm_scale": self.scale,
            "llm_normals": self.normals.copy() if self.normals is not None else None,
            "llm_binormals": self.binormals.copy() if self.binormals is not None else None,
            "llm_detail_tex_coords": self.detail_tex_coords.copy() if self.detail_tex_coords is not None else None,
            "llm_packed_weights": self.packed_weights.copy() if self.packed_weights is not None else None,
            "llm_skin_joints": self.skin_joints,
            "llm_morph_records": self.morphs,
            "llm_vertex_remaps": self.vertex_remaps,
        })
        return asset


class _Reader:
    def __init__(self, data: bytes):
        self.data = data
        self.offset = 0

    def read(self, size: int, field: str) -> bytes:
        if size < 0 or self.offset + size > len(self.data):
            raise LlmFormatError(
                f"Truncated LLM while reading {field} at byte {self.offset} "
                f"(need {size}, have {len(self.data) - self.offset})"
            )
        value = self.data[self.offset:self.offset + size]
        self.offset += size
        return value

    def unpack(self, fmt: str, field: str):
        size = struct.calcsize(fmt)
        try:
            return struct.unpack(fmt, self.read(size, field))
        except struct.error as exc:
            raise LlmFormatError(f"Invalid {field}") from exc

    def u8(self, field: str) -> int:
        return self.unpack("<B", field)[0]

    def u16(self, field: str) -> int:
        return self.unpack("<H", field)[0]

    def s16_array(self, count: int, field: str) -> np.ndarray:
        raw = self.read(count * 2, field)
        return np.frombuffer(raw, dtype="<i2").astype(np.int64)

    def f32_array(self, count: int, field: str) -> np.ndarray:
        raw = self.read(count * 4, field)
        result = np.frombuffer(raw, dtype="<f4").astype(np.float64)
        if not np.all(np.isfinite(result)):
            raise LlmFormatError(f"{field} contains NaN or infinity")
        return result

    def fixed_string(self, size: int, field: str) -> str:
        raw = self.read(size, field)
        raw = raw.split(bytes((0,)), 1)[0]
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise LlmFormatError(f"{field} is not valid UTF-8") from exc


def _source_bytes(source: LlmSource) -> bytes:
    if isinstance(source, (bytes, bytearray, memoryview)):
        return bytes(source)
    return Path(source).read_bytes()


def _vec3(reader: _Reader, count: int, field: str) -> np.ndarray:
    return reader.f32_array(count * 3, field).reshape(count, 3)


def _read_faces(reader: _Reader, count: int, vertex_count: int | None) -> np.ndarray:
    if count > MAX_FACES:
        raise LlmFormatError(f"Face count exceeds safety limit: {count}")
    values = reader.s16_array(count * 3, "face indices").reshape(count, 3)
    if values.size and values.min() < 0:
        raise LlmFormatError("LLM face contains a negative vertex index")
    if vertex_count is not None and values.size and values.max() >= vertex_count:
        raise LlmFormatError("LLM face references a vertex outside the base mesh")
    return values


def parse_llm(source: LlmSource, *, is_lod: bool = False) -> LlmMesh:
    """Parse a Linden .llm base mesh or LOD mesh.

    LOD files contain only face references and are intentionally not expanded
    into standalone vertex geometry.
    """
    data = _source_bytes(source)
    reader = _Reader(data)
    header = reader.read(24, "magic")
    if header.rstrip(bytes((0, 32))) != MAGIC:
        raise LlmFormatError("Invalid LLM magic/version header")

    has_weights = bool(reader.u8("hasWeights"))
    has_detail = bool(reader.u8("hasDetailTexCoords"))
    position = tuple(reader.f32_array(3, "mesh position").tolist())
    rotation = tuple(reader.f32_array(3, "mesh rotation").tolist())
    rotation_order = reader.u8("rotation order")
    scale = tuple(reader.f32_array(3, "mesh scale").tolist())

    positions = normals = binormals = tex_coords = detail_coords = packed_weights = None
    if not is_lod:
        vertex_count = reader.u16("vertex count")
        if vertex_count > MAX_VERTICES:
            raise LlmFormatError(f"Vertex count exceeds safety limit: {vertex_count}")
        positions = _vec3(reader, vertex_count, "base coordinates")
        normals = _vec3(reader, vertex_count, "base normals")
        binormals = _vec3(reader, vertex_count, "base binormals")
        tex_coords = reader.f32_array(vertex_count * 2, "base texture coordinates").reshape(vertex_count, 2)
        if has_detail:
            detail_coords = reader.f32_array(vertex_count * 2, "detail texture coordinates").reshape(vertex_count, 2)
        if has_weights:
            packed_weights = reader.f32_array(vertex_count, "packed skin weights")
        face_count = reader.u16("face count")
        faces = _read_faces(reader, face_count, vertex_count)
    else:
        face_count = reader.u16("LOD face count")
        faces = _read_faces(reader, face_count, None)

    skin_joints: tuple[str, ...] = ()
    morphs: list[LlmMorph] = []
    remaps: list[tuple[int, int]] = []
    if is_lod and reader.offset < len(data):
        # Official Viewer LOD assets carry a compatibility tail of an empty
        # joint-name count, End Morphs marker and zero remap count. The Viewer
        # itself ignores this tail for LODs, but real distributed files include it.
        remaining = len(data) - reader.offset
        if remaining != 70:
            raise LlmFormatError(
                f"Unexpected LOD trailer size {remaining}; expected 70-byte empty trailer"
            )
        joint_count = reader.u16("LOD compatibility joint count")
        if joint_count != 0:
            raise LlmFormatError("LOD compatibility joint count must be zero")
        sentinel = reader.fixed_string(64, "LOD compatibility Morph sentinel")
        if sentinel != "End Morphs":
            raise LlmFormatError("Invalid LOD compatibility Morph sentinel")
        remap_count = reader.unpack("<i", "LOD compatibility remap count")[0]
        if remap_count != 0:
            raise LlmFormatError("LOD compatibility remap count must be zero")
    if not is_lod:
        if has_weights:
            joint_count = reader.u16("skin joint count")
            if joint_count > 4096:
                raise LlmFormatError(f"Skin joint count exceeds safety limit: {joint_count}")
            skin_joints = tuple(
                reader.fixed_string(64, f"skin joint name {i}")
                for i in range(joint_count)
            )

        while True:
            if len(data) - reader.offset < 64:
                raise LlmFormatError("Missing 64-byte End Morphs sentinel")
            name = reader.fixed_string(64, "morph name")
            if name == "End Morphs":
                break
            count = reader.unpack("<i", f"{name} morph vertex count")[0]
            if count < 0 or count > MAX_MORPH_VERTICES:
                raise LlmFormatError(f"Morph {name!r} has invalid vertex count {count}")
            if positions is None or count > len(positions):
                raise LlmFormatError(f"Morph {name!r} has more records than base vertices")
            records = []
            seen_indices: set[int] = set()
            for _ in range(count):
                index = reader.unpack("<I", f"{name} vertex index")[0]
                if index >= len(positions):
                    raise LlmFormatError(f"Morph {name!r} references vertex {index} outside base mesh")
                if index in seen_indices:
                    raise LlmFormatError(f"Morph {name!r} repeats vertex index {index}")
                seen_indices.add(index)
                coord = tuple(reader.f32_array(3, f"{name} coordinate delta").tolist())
                normal = tuple(reader.f32_array(3, f"{name} normal delta").tolist())
                binormal = tuple(reader.f32_array(3, f"{name} binormal delta").tolist())
                uv = tuple(reader.f32_array(2, f"{name} UV delta").tolist())
                records.append(LlmMorphVertex(index, coord, normal, binormal, uv))
            morphs.append(LlmMorph(name, tuple(records)))

        if len(data) - reader.offset >= 4:
            remap_count = reader.unpack("<i", "vertex remap count")[0]
            if remap_count < 0 or remap_count > MAX_VERTICES * 4:
                raise LlmFormatError(f"Invalid vertex remap count: {remap_count}")
            for _ in range(remap_count):
                source_index, destination_index = reader.unpack("<ii", "vertex remap")
                if source_index < 0 or destination_index < 0:
                    raise LlmFormatError("Vertex remap indices cannot be negative")
                remaps.append((source_index, destination_index))

    trailing = len(data) - reader.offset
    if trailing:
        raise LlmFormatError(f"Unexpected trailing data after LLM payload: {trailing} bytes")
    return LlmMesh(
        is_lod=is_lod,
        has_weights=has_weights,
        has_detail_tex_coords=has_detail,
        position=position,
        rotation_angles=rotation,
        rotation_order=rotation_order,
        scale=scale,
        positions=positions,
        normals=normals,
        binormals=binormals,
        tex_coords=tex_coords,
        detail_tex_coords=detail_coords,
        packed_weights=packed_weights,
        faces=faces,
        skin_joints=skin_joints,
        morphs=tuple(morphs),
        vertex_remaps=tuple(remaps),
        trailing_bytes=trailing,
    )



@dataclass(frozen=True)
class LlmLodBinding:
    """A Viewer-style LOD topology view over one base LLM mesh.

    LOD faces index the base mesh's shared vertex arrays directly. The base
    mesh's remap table is retained separately for UV lookup of shared vertices;
    it is not a general vertex reorder or a remap to apply to triangle indices.
    """

    base_mesh: LlmMesh
    lod_mesh: LlmMesh

    def __post_init__(self) -> None:
        if self.base_mesh.is_lod or self.base_mesh.positions is None:
            raise LlmFormatError("LOD binding requires a base mesh with vertex data")
        if not self.lod_mesh.is_lod:
            raise LlmFormatError("LOD binding requires an LOD face-only mesh")
        vertex_count = len(self.base_mesh.positions)
        if self.lod_mesh.faces.size and int(self.lod_mesh.faces.max()) >= vertex_count:
            raise LlmFormatError(
                f"LOD face references vertex {int(self.lod_mesh.faces.max())} "
                f"outside base mesh vertex count {vertex_count}"
            )
        seen: set[int] = set()
        for source_index, destination_index in self.base_mesh.vertex_remaps:
            if source_index >= vertex_count or destination_index >= vertex_count:
                raise LlmFormatError(
                    f"Shared-vertex remap ({source_index}, {destination_index}) "
                    f"is outside base mesh vertex count {vertex_count}"
                )
            if source_index in seen:
                raise LlmFormatError(
                    f"Base mesh repeats shared-vertex remap source {source_index}"
                )
            seen.add(source_index)

    @property
    def faces(self) -> np.ndarray:
        """LOD triangles in the base mesh's vertex-index space."""
        return self.lod_mesh.faces.copy()

    @property
    def shared_vertex_uv_indices(self) -> dict[int, int]:
        """Viewer getSharedVert mapping: remap source -> base UV destination."""
        return dict(self.base_mesh.vertex_remaps)

    def uv_index_for_vertex(self, vertex_index: int) -> int:
        """Resolve the UV lookup index used by the Viewer for a vertex."""
        if isinstance(vertex_index, bool) or not isinstance(vertex_index, (int, np.integer)):
            raise TypeError("vertex_index must be an integer")
        if vertex_index < 0 or vertex_index >= len(self.base_mesh.tex_coords):
            raise LlmFormatError(
                f"Vertex {vertex_index} is outside base mesh UV array"
            )
        return self.shared_vertex_uv_indices.get(int(vertex_index), int(vertex_index))


def bind_linden_lod_mesh(base_mesh: LlmMesh, lod_mesh: LlmMesh) -> LlmLodBinding:
    """Bind an official LOD face set to its base mesh without duplicating vertices.

    This mirrors LLPolyMeshSharedData::setupLOD/loadMesh: the LOD reuses the
    base mesh's coordinates, normals, binormals, UVs and weights; its faces
    remain indices into those shared arrays. The base mesh's vertex remap table
    is used only for shared-vertex UV lookup (getSharedVert/getUVs).
    """
    return LlmLodBinding(base_mesh=base_mesh, lod_mesh=lod_mesh)
