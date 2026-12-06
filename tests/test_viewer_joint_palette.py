import numpy as np

from core.sl.joint_transforms import evaluate_linden_joint_world_transforms
from core.sl.skeleton_xml import parse_linden_skeleton
from core.sl.viewer_joint_palette import build_linden_viewer_joint_palette


def test_viewer_palette_inserts_base_ancestor_and_reuses_adjacent_parent():
    skeleton = parse_linden_skeleton("""<linden_skeleton num_bones="5">
      <bone name="root" pos="0 0 1" pivot="0 0 1" support="base">
        <bone name="chest" pos="0 0 1" pivot="0 0 0.2" support="base">
          <bone name="helper" pos="0 0 0.3" pivot="0 0 0.3" support="extended">
            <bone name="head" pos="0 0 0.4" pivot="0 0 0.4" support="extended"/>
          </bone>
        </bone>
      </bone>
    </linden_skeleton>""")
    world = evaluate_linden_joint_world_transforms(skeleton)
    palette = build_linden_viewer_joint_palette(
        skeleton, world, ("chest", "helper", "head")
    )

    assert [(item.joint_name, item.skin_joint_name) for item in palette] == [
        ("root", None),
        ("chest", "chest"),
        ("helper", "helper"),
        ("chest", None),
        ("head", "head"),
    ]
    # Extended helper/head pivots are excluded from the cumulative base pivot.
    expected_z = [0.0, 0.8, 1.1, 0.8, 1.5]
    for item, expected in zip(palette, expected_z):
        matrix = np.asarray(item.matrix_column_major).reshape(4, 4).T
        assert np.isfinite(matrix).all()
        np.testing.assert_allclose(matrix[:3, 3], [0.0, 0.0, expected])


def test_viewer_palette_reinserts_ancestor_after_switching_extended_branch():
    skeleton = parse_linden_skeleton("""<linden_skeleton num_bones="4">
      <bone name="root" pos="0 0 0" support="base">
        <bone name="base" pos="0 0 1" pivot="0 0 0.1" support="base">
          <bone name="left" pos="1 0 0" support="extended"/>
          <bone name="right" pos="-1 0 0" support="extended"/>
        </bone>
      </bone>
    </linden_skeleton>""")
    world = evaluate_linden_joint_world_transforms(skeleton)
    palette = build_linden_viewer_joint_palette(
        skeleton, world, ("left", "right")
    )

    assert [(item.joint_name, item.skin_joint_name) for item in palette] == [
        ("base", None),
        ("left", "left"),
        ("base", None),
        ("right", "right"),
    ]
