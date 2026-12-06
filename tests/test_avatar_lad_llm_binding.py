"""Integration of pinned Linden avatar_lad metadata with native head Morphs."""
import os

import pytest

from core.sl.avatar_lad_xml import parse_linden_avatar_lad
from core.sl.llm import parse_llm
from core.sl.morph_binding import resolve_linden_morph_bindings


def test_official_avatar_lad_parameters_resolve_to_official_head_morphs():
    lad_path = os.environ.get("SLHEAD_OFFICIAL_AVATAR_LAD")
    llm_path = os.environ.get("SLHEAD_OFFICIAL_HEAD_LLM")
    if not lad_path or not llm_path:
        pytest.skip("Pinned official Viewer assets are not configured")

    definition = parse_linden_avatar_lad(lad_path)
    head = parse_llm(llm_path)
    resolution = resolve_linden_morph_bindings(
        definition, {"avatar_head.llm": head}
    )

    names = {binding.parameter_name for binding in resolution.bindings}
    assert "Big_Brow" in names
    assert "Big_Ears" in names
    assert len(resolution.bindings) >= 50
    assert all(binding.mesh_file == "avatar_head.llm" for binding in resolution.bindings)
    assert all(binding.morph_name in {m.name for m in head.morphs}
               for binding in resolution.bindings)
