"""Integration coverage for Linden Lab's historical Bento Collada sample.

The source is downloaded by CI from the Project Bento resources page; it is
not redistributed in this repository.
"""
import os
from pathlib import Path

import pytest

from core.collada import import_dae


ASSET_PATH = os.environ.get("SLHEAD_BENTO_DAE")
pytestmark = pytest.mark.skipif(
    not ASSET_PATH,
    reason="Project Bento Collada integration asset not supplied",
)


def test_bento_collada_import_and_viewer_palette():
    from core.sl.joint_transforms import evaluate_linden_joint_world_transforms
    from core.sl.viewer_joint_palette import build_linden_viewer_joint_palette

    source = Path(ASSET_PATH)
    assert source.is_file()
    asset = import_dae(source)

    assert asset.positions.ndim == 2 and asset.positions.shape[1] == 3
    assert asset.faces.ndim == 2 and asset.faces.shape[1] == 3
    assert asset.skin is not None
    assert asset.skin.validate(len(asset.positions)) == []
    assert asset.skeleton is not None

    joint_names = set(asset.skeleton.joint_names)
    weighted_names = set(asset.skin.joint_names)
    bento_names = {
        name for name in joint_names | weighted_names
        if name.startswith(("mFace", "mHand", "mTail", "mWing", "mWings", "mHindLimb"))
    }
    assert bento_names, "sample must exercise at least one Bento extended joint"
    assert "mFaceJawShaper" in weighted_names or any(
        name.startswith(("mHand", "mTail", "mWing", "mWings", "mHindLimb"))
        for name in weighted_names
    ), "sample must contain weights for an extended Bento joint"

    world = evaluate_linden_joint_world_transforms(asset.skeleton)
    palette = build_linden_viewer_joint_palette(
        asset.skeleton, world, asset.skin.joint_names,
    )
    palette_names = {entry.joint_name for entry in palette}
    assert weighted_names <= palette_names
    assert len(palette) >= len(weighted_names)
