"""Integration coverage for Linden Lab's Bento Angel Collada sample."""
import os
from pathlib import Path

import pytest

from core.collada import import_dae

ASSET_PATH = os.environ.get("SLHEAD_BENTO_DAE")
SKELETON_PATH = os.environ.get("SLHEAD_OFFICIAL_SKELETON")
pytestmark = pytest.mark.skipif(
    not ASSET_PATH or not SKELETON_PATH,
    reason="Bento DAE and official Linden skeleton integration assets are required",
)


def test_bento_collada_import_and_viewer_palette():
    from core.sl.joint_transforms import evaluate_linden_joint_world_transforms
    from core.sl.skeleton_xml import parse_linden_skeleton
    from core.sl.viewer_joint_palette import build_linden_viewer_joint_palette

    source = Path(ASSET_PATH)
    skeleton_source = Path(SKELETON_PATH)
    assert source.is_file()
    assert skeleton_source.is_file()

    asset = import_dae(source)
    assert asset.metadata["source_up_axis"] == "Z_UP"
    assert asset.metadata["canonical_up_axis"] == "Y_UP"
    assert asset.metadata["canonical_unit"] == "meter"
    assert asset.positions.ndim == 2 and asset.positions.shape[1] == 3
    assert asset.faces.ndim == 2 and asset.faces.shape[1] == 3
    assert asset.skin is not None
    assert asset.skin.validate(len(asset.positions)) == []
    assert asset.skeleton is not None

    weighted_names = set(asset.skin.joint_names)
    bento_names = {
        name for name in weighted_names
        if name.startswith(("mFace", "mHand", "mTail", "mWing", "mWings", "mHindLimb"))
    }
    assert bento_names, "sample must exercise at least one Bento extended joint"
    assert "mFaceJawShaper" in weighted_names or any(
        name.startswith(("mHand", "mTail", "mWing", "mWings", "mHindLimb"))
        for name in weighted_names
    ), "sample must contain weights for an extended Bento joint"

    # The DAE controller's skeleton is a partial joint list, not a complete
    # Linden hierarchy. Viewer palette construction requires the full official
    # avatar_skeleton.xml hierarchy and its base/extended support annotations.
    linden_skeleton = parse_linden_skeleton(skeleton_source)
    world = evaluate_linden_joint_world_transforms(linden_skeleton)
    palette = build_linden_viewer_joint_palette(
        linden_skeleton, world, tuple(asset.skin.joint_names),
    )
    palette_names = {entry.joint_name for entry in palette}
    assert weighted_names <= palette_names
    assert len(palette) >= len(weighted_names)
