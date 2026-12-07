import pytest

from core.sl.skeleton_xml import parse_linden_skeleton
from core.sl.rest_transforms import (
    build_rest_transforms, collada_matrix_values, inverse, local_transform, multiply,
)


def _close_matrix(actual, expected, eps=1e-8):
    for row in range(4):
        for column in range(4):
            assert actual[row][column] == pytest.approx(expected[row][column], abs=eps)


def test_parent_child_positions_accumulate_in_avatar_space():
    skeleton = parse_linden_skeleton("""<linden_skeleton num_bones="2" num_collision_volumes="0">
      <bone name="root" pos="1 2 3"><bone name="head" pos="0 0 4"/></bone>
    </linden_skeleton>""")
    transforms = build_rest_transforms(skeleton)
    assert tuple(row[3] for row in transforms.bone_world["head"][:3]) == pytest.approx((1, 2, 7))


def test_rotation_and_nonuniform_scale_are_included():
    matrix = local_transform((0, 0, 0), (0, 0, 90), (2, 3, 4))
    # T * Rz * S maps local X to positive Y with magnitude 2.
    assert tuple(matrix[row][0] for row in range(3)) == pytest.approx((0, 2, 0), abs=1e-8)
    assert tuple(matrix[row][1] for row in range(3)) == pytest.approx((-3, 0, 0), abs=1e-8)


def test_collision_volume_is_child_transform_including_its_scale():
    skeleton = parse_linden_skeleton("""<linden_skeleton num_bones="1" num_collision_volumes="1">
      <bone name="mHead" pos="1 0 0">
        <collision_volume name="HEAD" pos="0 2 0" rot="0 0 90" scale="0.1 0.2 0.3"/>
      </bone>
    </linden_skeleton>""")
    transforms = build_rest_transforms(skeleton)
    volume = transforms.collision_world["HEAD"]
    assert tuple(row[3] for row in volume[:3]) == pytest.approx((1, 2, 0))
    assert volume[0][0] == pytest.approx(0, abs=1e-8)
    assert volume[1][1] == pytest.approx(0, abs=1e-8)
    assert volume[2][2] == pytest.approx(0.3)
    assert abs(volume[0][1]) == pytest.approx(0.2)
    assert abs(volume[1][0]) == pytest.approx(0.1)


def test_inverse_bind_multiplies_to_identity():
    matrix = local_transform((1.25, -2, 0.5), (15, -20, 35), (1.2, 0.8, 1.1))
    _close_matrix(multiply(matrix, inverse(matrix)), (
        (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1),
    ))


def test_collada_serialization_is_column_major():
    matrix = ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16))
    assert collada_matrix_values(matrix) == tuple(range(1, 17, 4)) + tuple(range(2, 18, 4)) + tuple(range(3, 19, 4)) + tuple(range(4, 20, 4))


def test_xml_pivot_is_not_used_as_joint_translation():
    skeleton = parse_linden_skeleton("""<linden_skeleton num_bones="1" num_collision_volumes="0">
      <bone name="mHead" pos="1 2 3" pivot="9 8 7"/>
    </linden_skeleton>""")
    transforms = build_rest_transforms(skeleton)
    assert tuple(row[3] for row in transforms.bone_world["mHead"][:3]) == pytest.approx((1, 2, 3))


def test_viewer_skin_offset_pivot_is_preserved_separately_from_joint_position():
    skeleton = parse_linden_skeleton("""<linden_skeleton num_bones="1" num_collision_volumes="0">
      <bone name="mHead" pos="1 2 3" pivot="9 8 7"/>
    </linden_skeleton>""")
    transforms = build_rest_transforms(skeleton)
    assert transforms.bone_skin_offsets["mHead"] == pytest.approx((9, 8, 7))
    assert tuple(row[3] for row in transforms.bone_world["mHead"][:3]) == pytest.approx((1, 2, 3))


def test_viewer_total_skin_offset_sums_only_base_joint_pivots():
    skeleton = parse_linden_skeleton("""<linden_skeleton num_bones="3" num_collision_volumes="0">
      <bone name="root" pos="0 0 0" pivot="1 0 0" support="base">
        <bone name="neck" pos="0 1 0" pivot="0 2 0" support="base">
          <bone name="face" pos="0 0 1" pivot="0 0 3" support="extended"/>
        </bone>
      </bone>
    </linden_skeleton>""")
    transforms = build_rest_transforms(skeleton)
    assert transforms.bone_total_skin_offsets["face"] == pytest.approx((1, 2, 0))


def test_bundled_linden_skeleton_resolves_all_joint_inverse_matrices():
    from pathlib import Path
    asset = Path(__file__).parents[1] / "apps/desktop/assets/default-avatar/avatar_skeleton.xml"
    skeleton = parse_linden_skeleton(asset)
    transforms = build_rest_transforms(skeleton)
    assert len(transforms.bone_world) == 133
    assert len(transforms.bone_inverse) == 133
    assert len(transforms.collision_world) == 26
    assert "mHead" in transforms.bone_total_skin_offsets
    for name, matrix in transforms.bone_world.items():
        _close_matrix(multiply(matrix, transforms.bone_inverse[name]), (
            (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1),
        ), eps=1e-6)
