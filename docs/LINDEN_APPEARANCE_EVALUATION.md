# Linden Appearance Evaluation

This document records the standalone appearance pipeline and the Viewer behavior
used as its reference. The runtime does not import Blender or Viewer binaries.

## Reference implementation

Pinned Second Life Viewer source revision:
`dafb28b207a4c0f96235a3789f289d5c843025a2`

- `indra/llappearance/llpolyskeletaldistortion.cpp`
  - Parses each `param_skeleton/bone` scale and optional offset.
  - Stores the direct joint scale deformation.
  - Applies it incrementally by the change in visual parameter weight.
  - Applies position deformation by the same weight delta.
  - Adds scale deformation to immediate children only when their
    `inheritScale()` returns true.
- `indra/llappearance/llavatarjoint.h`
  - `LLAvatarJointCollisionVolume::inheritScale()` returns true.
  - Ordinary avatar joints default to false.
- `indra/llappearance/llpolymorph.cpp`
  - Vertex Morphs apply sparse coordinate deltas by parameter weight delta.
  - Volume morphs add scale and position deltas to named collision volumes.

Useful source links:

- https://github.com/secondlife/viewer/blob/dafb28b207a4c0f96235a3789f289d5c843025a2/indra/llappearance/llpolyskeletaldistortion.cpp
- https://github.com/secondlife/viewer/blob/dafb28b207a4c0f96235a3789f289d5c843025a2/indra/llappearance/llavatarjoint.h
- https://github.com/secondlife/viewer/blob/dafb28b207a4c0f96235a3789f289d5c843025a2/indra/llappearance/llpolymorph.cpp

## Implemented standalone behavior

- `core/sl/skeleton_xml.py` preserves collision-volume name, parent bone,
  local position, rotation and scale.
- `core/sl/skeletal_distortion.py` evaluates absolute joint transforms from
  the immutable skeleton base pose. It applies parameter weight, sex defaults,
  skeleton scale/offset deltas, parent-to-collision-volume inherited scaling,
  and volume morph deltas.
- `core/sl/appearance_distortion.py` resolves driver outputs before delegating
  to the skeleton evaluator.
- `core/sl/morph_binding.py` resolves avatar_lad parameters to actual decoded
  LLM Morph records and applies the driver-resolved sparse/dense vertex deltas
  to MeshAsset positions without mutating the base mesh.

The collision-volume inheritance rule is intentionally narrow: only the
immediate parent bone contributes, because that is how the Viewer calls
`inheritScale()` for collision-volume joints. It does not recursively apply a
parent's deformation to every descendant bone.

## Current boundary

This is not yet a complete avatar runtime. The evaluator currently produces
source-space local joint transforms and collision-volume transforms. It does
not yet compose the full Viewer joint world matrices, evaluate animation,
generate SL joint world matrices from the source skeleton hierarchy, evaluate
animation, or serialize every Viewer-specific bind/axis convention. Generic
COLLADA skinning is implemented once those world matrices are supplied. Those are separate next steps and must
be validated against reference outputs before being called SL-compatible.
