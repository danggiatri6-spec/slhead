"""Second Life source-format readers independent of Blender."""
from .skeleton_xml import LindenBone, LindenSkeletonDefinition, parse_linden_skeleton

__all__ = ["LindenBone", "LindenSkeletonDefinition", "parse_linden_skeleton"]
