from types import SimpleNamespace

import numpy as np

from core.sl.avatar_lad_xml import parse_linden_avatar_lad
from core.sl.llm import LlmMorph, LlmMorphVertex
from core.sl.morph_binding import (
    LindenMorphBinding,
    apply_linden_morph_attributes,
)


def _definition():
    return parse_linden_avatar_lad("""
<linden_avatar version="1">
  <mesh file_name="avatar_head.llm">
    <param id="100" name="Test_Face" value_min="0" value_max="1" value_default="0">
      <param_morph />
    </param>
  </mesh>
</linden_avatar>
""")


def test_native_llm_morph_updates_normal_binormal_and_uv_without_mutating_source():
    normals = np.asarray([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    binormals = np.asarray([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    tex_coords = np.asarray([[0.0, 0.0], [0.25, 0.5]])
    originals = (normals.copy(), binormals.copy(), tex_coords.copy())
    mesh = SimpleNamespace(
        normals=normals,
        binormals=binormals,
        tex_coords=tex_coords,
        morphs=(LlmMorph("Test_Face", (
            LlmMorphVertex(
                1, (0.1, 0.2, 0.3), (0.0, 0.5, 0.0),
                (0.0, 0.0, -0.25), (0.125, -0.25),
            ),
        )),),
    )
    binding = LindenMorphBinding(
        parameter_id=100, parameter_name="Test_Face",
        mesh_file="avatar_head.llm", morph_name="Test_Face",
        minimum=0.0, maximum=1.0, default=0.0,
        sex="both", wearable="shape", edit_group="face",
    )

    result = apply_linden_morph_attributes(
        mesh, (binding,), {100: 0.5},
        definition=_definition(), mesh_file="avatar_head.llm",
    )

    np.testing.assert_allclose(result.normals[1], [0.0, 1.25, 0.0])
    np.testing.assert_allclose(result.binormals[1], [1.0, 0.0, -0.125])
    np.testing.assert_allclose(result.tex_coords[1], [0.3125, 0.375])
    for source, original in zip((normals, binormals, tex_coords), originals):
        np.testing.assert_array_equal(source, original)


def test_native_llm_morph_attributes_respect_parameter_range_and_sex():
    mesh = SimpleNamespace(
        normals=np.asarray([[0.0, 0.0, 1.0]]),
        binormals=np.asarray([[1.0, 0.0, 0.0]]),
        tex_coords=np.asarray([[0.0, 0.0]]),
        morphs=(LlmMorph("Test_Face", (
            LlmMorphVertex(0, (0, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1)),
        )),),
    )
    binding = LindenMorphBinding(
        100, "Test_Face", "avatar_head.llm", "Test_Face",
        0.0, 1.0, 0.25, "female", "shape", "face",
    )
    result = apply_linden_morph_attributes(
        mesh, (binding,), {100: 3.0},
        definition=_definition(), mesh_file="avatar_head.llm", sex="male",
    )
    # Sex mismatch restores the declared default (0.25), not the supplied 3.0.
    np.testing.assert_allclose(result.normals[0], [0.0, 0.25, 1.0])
    np.testing.assert_allclose(result.tex_coords[0], [0.25, 0.25])
