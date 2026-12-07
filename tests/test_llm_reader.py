import struct

import numpy as np
import pytest

from core.sl.llm import LlmFormatError, bind_linden_lod_mesh, parse_llm
from core.asset.model import SparseMorphTarget


def _fixed(value: str, size: int) -> bytes:
    encoded = value.encode("utf-8")
    assert len(encoded) < size
    return encoded + b"\0" * (size - len(encoded))


def _vecs(values):
    return struct.pack("<" + "f" * len(values), *values)


def make_base_llm(*, has_weights=False, has_detail=False):
    data = bytearray(b"Linden Binary Mesh 1.0".ljust(24, b"\0"))
    data += struct.pack("<BB", int(has_weights), int(has_detail))
    data += _vecs([0, 0, 0, 0, 0, 0])  # position, rotation
    data += struct.pack("<B", 0)
    data += _vecs([1, 1, 1])
    data += struct.pack("<H", 3)
    data += _vecs([0, 0, 0, 1, 0, 0, 0, 1, 0])  # coords
    data += _vecs([0, 0, 1] * 3)  # normals
    data += _vecs([1, 0, 0] * 3)  # binormals
    data += _vecs([0, 0, 1, 0, 0, 1])  # UV
    if has_detail:
        data += _vecs([0.1, 0.1, 0.2, 0.2, 0.3, 0.3])
    if has_weights:
        data += _vecs([0.0, 1.0, 2.0])
    data += struct.pack("<H", 1)
    data += struct.pack("<hhh", 0, 1, 2)
    if has_weights:
        data += struct.pack("<H", 2)
        data += _fixed("mRoot", 64) + _fixed("mHead", 64)
    data += _fixed("Smile_Test", 64)
    data += struct.pack("<i", 1)
    data += struct.pack("<I", 1)
    data += _vecs([0.0, 0.0, 0.25])  # coord delta
    data += _vecs([0.0, 0.0, 0.0])  # normal delta
    data += _vecs([0.0, 0.0, 0.0])  # binormal delta
    data += _vecs([0.0, 0.0])  # uv delta
    data += _fixed("End Morphs", 64)
    data += struct.pack("<i", 1) + struct.pack("<ii", 0, 1)
    return bytes(data)


def make_lod_llm():
    data = bytearray(b"Linden Binary Mesh 1.0".ljust(24, b"\0"))
    data += struct.pack("<BB", 1, 0)
    data += _vecs([0, 0, 0, 0, 0, 0])
    data += struct.pack("<B", 0)
    data += _vecs([1, 1, 1])
    data += struct.pack("<H", 1)
    data += struct.pack("<hhh", 0, 1, 2)
    # Official LOD assets carry a compatibility trailer; the Viewer ignores it.
    data += struct.pack("<H", 0) + _fixed("End Morphs", 64) + struct.pack("<i", 0)
    return bytes(data)


def test_parse_base_mesh_geometry_morph_and_remaps():
    parsed = parse_llm(make_base_llm())
    assert not parsed.is_lod
    assert parsed.positions.shape == (3, 3)
    assert parsed.faces.tolist() == [[0, 1, 2]]
    assert parsed.morphs[0].name == "Smile_Test"
    asset = parsed.to_mesh_asset("head")
    target = asset.morphs["Smile_Test"]
    assert isinstance(target, SparseMorphTarget)
    assert target.vertex_indices.tolist() == [1]
    np.testing.assert_allclose(target.deltas[0], [0, 0, 0.25])
    deformed = asset.apply_morphs({"Smile_Test": 1.0})
    np.testing.assert_allclose(deformed[1], [1, 0, 0.25])
    assert asset.metadata["llm_vertex_remaps"] == ((0, 1),)


def test_parse_optional_weights_and_detail_uv_without_guessing_joint_expansion():
    parsed = parse_llm(make_base_llm(has_weights=True, has_detail=True))
    assert parsed.has_weights
    assert parsed.skin_joints == ("mRoot", "mHead")
    np.testing.assert_allclose(parsed.packed_weights, [0, 1, 2])
    assert parsed.detail_tex_coords.shape == (3, 2)
    assert parsed.to_mesh_asset().metadata["llm_skin_joints"] == ("mRoot", "mHead")


def test_parse_lod_layout_and_reject_standalone_conversion():
    parsed = parse_llm(make_lod_llm(), is_lod=True)
    assert parsed.is_lod
    assert parsed.positions is None
    assert parsed.faces.tolist() == [[0, 1, 2]]
    with pytest.raises(LlmFormatError, match="Only a base"):
        parsed.to_mesh_asset()


def test_reject_bad_magic_truncation_invalid_faces_and_morph_indices():
    with pytest.raises(LlmFormatError, match="magic"):
        parse_llm(b"not a mesh")
    with pytest.raises(LlmFormatError, match="Truncated"):
        parse_llm(make_base_llm()[:-80])
    invalid_face = bytearray(make_base_llm())
    # Header 24+2+12+1+12+2 + geometry arrays (3*3*4*3 + 3*2*4) then face count
    face_count_offset = 24 + 2 + 12 + 12 + 1 + 12 + 2 + (3*3*4*3) + (3*2*4)
    invalid_face[face_count_offset + 2:face_count_offset + 8] = struct.pack("<hhh", 0, 1, 9)
    with pytest.raises(LlmFormatError, match="outside the base"):
        parse_llm(bytes(invalid_face))


def test_reject_non_finite_float_data():
    data = bytearray(make_base_llm())
    position_offset = 24 + 2
    data[position_offset:position_offset + 4] = struct.pack("<f", float("nan"))
    with pytest.raises(LlmFormatError, match="NaN or infinity"):
        parse_llm(bytes(data))



def test_decode_linden_packed_weights_into_two_joint_influences():
    parsed = parse_llm(make_base_llm(has_weights=True))
    # Integer part is a 1-based slot; fraction blends to that slot's child.
    parsed = parsed.__class__(
        **{**parsed.__dict__, "packed_weights": np.array([1.25, 1.5, 2.0])}
    )
    skin = parsed.to_skin_weights((("mRoot", "mHead"), ("mHead", None)))
    assert skin.joint_names == ("mRoot", "mHead")
    assert skin.vertex_influences == [
        [(0, 0.75), (1, 0.25)],
        [(0, 0.5), (1, 0.5)],
        [(1, 1.0)],
    ]
    assert skin.validate(3) == []


def test_reject_linden_weight_interpolation_past_terminal_joint():
    parsed = parse_llm(make_base_llm(has_weights=True))
    parsed = parsed.__class__(
        **{**parsed.__dict__, "packed_weights": np.array([2.25, 2.0, 2.0])}
    )
    with pytest.raises(LlmFormatError, match="terminal joint"):
        parsed.to_skin_weights((("mRoot", "mHead"), ("mHead", None)))


def test_reject_linden_weight_slot_outside_expanded_joint_table():
    parsed = parse_llm(make_base_llm(has_weights=True))
    parsed = parsed.__class__(
        **{**parsed.__dict__, "packed_weights": np.array([3.0, 2.0, 2.0])}
    )
    with pytest.raises(LlmFormatError, match="outside the expanded table"):
        parsed.to_skin_weights((("mRoot", "mHead"), ("mHead", None)))



def test_bind_lod_faces_to_base_vertices_and_resolve_viewer_shared_uv_remaps():
    base = parse_llm(make_base_llm())
    lod = parse_llm(make_lod_llm(), is_lod=True)
    binding = bind_linden_lod_mesh(base, lod)

    np.testing.assert_array_equal(binding.faces, [[0, 1, 2]])
    assert binding.uv_index_for_vertex(0) == 1
    assert binding.uv_index_for_vertex(1) == 1
    assert binding.uv_index_for_vertex(2) == 2
    assert binding.shared_vertex_uv_indices == {0: 1}


def test_lod_binding_rejects_faces_outside_base_vertex_arrays():
    base = parse_llm(make_base_llm())
    raw = bytearray(make_lod_llm())
    raw[-76:-70] = struct.pack("<hhh", 0, 1, 3)
    lod = parse_llm(bytes(raw), is_lod=True)
    from core.sl.llm import bind_linden_lod_mesh

    with pytest.raises(LlmFormatError, match="outside base mesh"):
        bind_linden_lod_mesh(base, lod)
