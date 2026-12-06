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

This is not yet a complete avatar runtime. The standalone engine now composes
base-pose Linden joint world matrices and feeds them into generic COLLADA linear
blend skinning after vertex Morph application. Animation, complete collision
volume world-transform/render behavior, SL-specific bind/axis serialization,
and validation against Viewer-produced posed mesh output remain future work.


## Viewer joint world-matrix composition

The implementation in `core/sl/joint_transforms.py` is based on the pinned
Viewer sources:

- `indra/llcharacter/lljoint.cpp`: `LLJoint::init()` enables
  `scaleChildOffset`; `LLJoint::setRotation()` stores the local quaternion;
  `updateWorldMatrix()` delegates to `LLXformMatrix::updateMatrix()`.
- `indra/llmath/xform.cpp`: child world position is parent world position plus
  the parent-rotated child local position, with the child offset first
  component-wise multiplied by parent scale; world rotation is local rotation
  multiplied by parent world rotation; the matrix uses this joint's local
  scale, world rotation and world position.
- `indra/llappearance/llavatarappearance.cpp`: XML rotations are initialized
  with `mayaQ(rot.x, rot.y, rot.z, LLQuaternion::XYZ)`; XML pivot is stored as
  skin offset, not added to the joint's local position.
- `indra/llmath/llquaternion.cpp`: `mayaQ(..., XYZ)` is exactly
  `xQ * yQ * zQ`.

Source links:

- https://github.com/secondlife/viewer/blob/dafb28b207a4c0f96235a3789f289d5c843025a2/indra/llcharacter/lljoint.cpp
- https://github.com/secondlife/viewer/blob/dafb28b207a4c0f96235a3789f289d5c843025a2/indra/llmath/xform.cpp
- https://github.com/secondlife/viewer/blob/dafb28b207a4c0f96235a3789f289d5c843025a2/indra/llappearance/llavatarappearance.cpp
- https://github.com/secondlife/viewer/blob/dafb28b207a4c0f96235a3789f289d5c843025a2/indra/llmath/llquaternion.cpp

The matrix output is kept in Linden source coordinates. Conversion to a
particular COLLADA asset's coordinate system and bind-space conventions is
deliberately not guessed.

## Integrated appearance path

`deform_linden_mesh_appearance_from_skeleton()` now connects the stages:

1. Resolve avatar_lad driver parameters.
2. Evaluate local skeleton parameter offsets/scales from the immutable base.
3. Compose Viewer-compatible base-pose joint world matrices.
4. Apply LLM vertex Morphs to fresh mesh positions.
5. Run COLLADA linear blend skinning with the current joint matrices.

The integrated path is covered by a synthetic end-to-end test. The pinned
Viewer integration workflow also downloads the official head LLM, skeleton,
avatar_lad and Ruth2 v4 DAE fixtures. Passing those tests verifies parsing and
the covered integration contracts; it is not a claim that an uploaded mesh has
been visually accepted by Second Life.


## Collision-volume world transforms

`evaluate_linden_collision_volume_world_transforms()` now composes each
collision volume as an actual child joint of its owning bone, matching
`LLAvatarAppearance::setupBone()` and the same `LLXformMatrix::update()`
hierarchy rule:

- local volume position is component-wise scaled by the owning bone's local
  scale, rotated by the owning bone's world rotation, then added to its world
  position;
- local volume rotation is composed before the parent's world rotation;
- the collision volume's evaluated local scale is used for its world matrix;
- parent skeletal scale inheritance and `volume_morph` deltas are evaluated
  first by `evaluate_linden_skeleton_parameters()`.

The unified `LindenMeshAppearanceResult` now exposes both bone and collision
volume world transforms. Tests cover parent translation, rotation, scale,
volume morph position, and inherited local volume scale. This remains a
base-pose hierarchy evaluator; collision-volume debug rendering and Viewer
animation parity are not yet implemented.


## Native LLM pivot skinning

The Viewer does not skin native LLM vertices using a generic COLLADA inverse
bind table. `LLAvatarJointMesh::totalSkinOffset()` sums `pivot` values for
`SUPPORT_BASE` joints along the ancestry; `LLSkinJoint::setupSkinJoint()`
stores the negative cumulative offset. `LLViewerJointMesh::uploadJointMatrices()`
rotates that offset by the current joint matrix and adds it to the joint matrix
translation.

The standalone implementation now provides:

- `core/sl/skin_matrices.py`: builds the pivot-adjusted final skin matrices
  for the native LLM base-skeleton convention.
- `core/skin/skinning.py::deform_with_skin_matrices()`: applies final matrices
  directly without incorrectly requiring COLLADA inverse-bind matrices.
- `core/sl/morph_binding.py::deform_linden_llm_mesh_appearance()`: resolves
  drivers, evaluates skeleton offsets, builds Viewer-style pivot matrices,
  applies actual LLM vertex Morphs, then skins the mesh.

The implementation explicitly counts only `support="base"` pivots. Extended
skeleton render-pair insertion and complete shader parity still require
separate validation; the helper does not claim to solve arbitrary Bento
extended-skeleton weighting yet.

Pinned Viewer references:

- https://github.com/secondlife/viewer/blob/dafb28b207a4c0f96235a3789f289d5c843025a2/indra/llappearance/llavatarjointmesh.cpp
- https://github.com/secondlife/viewer/blob/dafb28b207a4c0f96235a3789f289d5c843025a2/indra/newview/llviewerjointmesh.cpp


The pinned classic avatar shader `avatarSkinV.glsl` linearly interpolates the
two adjacent palette matrices using the fractional part of the packed LLM
weight. For position transforms, that is equivalent to blending the two
transformed positions with the same two scalar weights decoded by
`LlmMesh.to_skin_weights()`. The official head integration test now parses
the real Viewer skeleton and LLM, constructs the expanded weight pairs,
builds pivot-adjusted matrices for `mNeck`/`mHead`, and deforms the actual
head vertex array.

Additional reference:

- https://github.com/secondlife/viewer/blob/dafb28b207a4c0f96235a3789f289d5c843025a2/indra/newview/app_settings/shaders/class1/avatar/avatarSkinV.glsl

Latest full CI run before the Bento render-palette work: 101 passed.


The native `deform_linden_llm_mesh_appearance()` entry point is per-mesh:
it resolves only the requested mesh's Morph records and does not require
unrelated avatar_upper/avatar_lower/eye meshes to be loaded for a head-only
preview. Missing Morph records for the requested mesh remain hard errors.
A regression test covers this isolated head-preview use case.


## Bento extended-skeleton render palette (in progress)

The pinned Viewer source contains a Bento-specific render-palette insertion
algorithm in `LLAvatarJointMesh::setupJoint()`:

1. Traverse the full avatar joint hierarchy depth-first.
2. For each weighted joint, call `getBaseSkeletonAncestor()`. That helper
   starts at the direct parent and walks upward while the candidate has a
   parent and is not `SUPPORT_BASE`.
3. If the last render-data matrix is already that ancestor's world matrix,
   append only the weighted joint.
4. Otherwise append the ancestor matrix without a skin-joint record, followed
   by the weighted joint matrix.
5. During matrix upload, the weighted joint contributes its parent and child
   cumulative base-skeleton pivots unless the previous palette entry already
   supplied the parent side. Each pivot is rotated by its corresponding world
   matrix before being added to the matrix translation.

The new `core/sl/viewer_joint_palette.py` mirrors the render-entry ordering,
ancestor reinsertion on branch changes, and pivot-adjusted matrix construction.
It deliberately returns explicit palette entries, including inserted
non-weighted ancestors.

Important boundary: this is not yet wired into `LlmMesh.to_skin_weights()`
or the native LLM deformation path. Packed-weight slot mapping and the shader's
adjacent-palette interpolation must be validated against official Bento
weighted meshes before claiming full extended-skeleton rendering support.
Current tests cover synthetic extended chains and branch changes; official
head integration remains the base-head regression fixture.

Pinned Viewer source:

- https://github.com/secondlife/viewer/blob/dafb28b207a4c0f96235a3789f289d5c843025a2/indra/llappearance/llavatarjointmesh.cpp
- https://github.com/secondlife/viewer/blob/dafb28b207a4c0f96235a3789f289d5c843025a2/indra/newview/llviewerjointmesh.cpp


## Native packed-weight palette execution

The first Viewer palette implementation only described matrix entries and was
not yet connected to native vertex deformation. That gap is now addressed by
`deform_with_linden_packed_weights()` and
`deform_linden_llm_mesh_appearance()`:

- The native path builds the render palette in Viewer depth-first order,
  including the inserted base-skeleton ancestor entries.
- It reads the original per-vertex packed scalar directly from the LLM file.
- The integer part is used as the zero-based matrix index, exactly as the
  Viewer CPU path does with `floorf(weights[index])`.
- The fractional part linearly interpolates that matrix with the next palette
  matrix. A packed value of zero is a valid reference to palette slot zero,
  not an unweighted vertex.
- The native path no longer requires converting the packed scalar into
  conventional named `SkinWeights` before deformation.

The generic `LlmMesh.to_skin_weights()` API remains a convenience conversion
for explicit caller-supplied named joint-pair tables. It is not used by the
native Viewer-compatible deformation entry point.

The official-head CI integration now constructs the actual Viewer palette
from the pinned official skeleton and the official head LLM joint-name list,
checks every packed weight index/interpolation neighbor against that palette,
and deforms the complete official head vertex array. This verifies the
palette bounds and execution path against the official head asset; it does
not yet verify extended Bento branches with an official Bento-weighted mesh
or compare pixel/vertex output against a running Viewer.
