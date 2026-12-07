# Linden Binary Mesh (.llm) reader audit

## Source format

The reader follows the published Second Life Viewer binary layout and was checked against the Viewer implementation in `indra/llappearance/llpolymesh.cpp` and `llpolymorph.cpp`.

Reference documentation:
- https://wiki.secondlife.com/wiki/Avatar_Appearance#Linden_binary_mesh_file
- https://github.com/secondlife/viewer/blob/dafb28b207a4c0f96235a3789f289d5c843025a2/indra/llappearance/llpolymesh.cpp
- https://github.com/secondlife/viewer/blob/dafb28b207a4c0f96235a3789f289d5c843025a2/indra/llappearance/llpolymorph.cpp

All numeric fields are read as little-endian. The 24-byte signature accepts NUL or space padding.

## Implemented

- Base mesh header, transform metadata, vertex count, positions, normals, binormals, primary UVs, optional detail UVs, optional packed per-vertex weights, triangle faces.
- Optional skin-joint name table.
- Sparse Morph records: name, vertex index, coordinate delta, normal delta, binormal delta, UV delta.
- `End Morphs` sentinel and optional vertex remap table.
- Viewer LOD face-only layout plus the official 70-byte empty compatibility trailer (zero joint count, `End Morphs`, zero remap count). Viewer ignores this trailer for LODs; the reader validates it when present.
- Bounds checks, finite-number checks, truncation checks, duplicate Morph index rejection, invalid face and remap checks.
- Conversion of base geometry and coordinate Morph deltas into the canonical `MeshAsset`; source-space normals, binormals, detail UVs, packed weights, joint names and full Morph records are retained in metadata.

## Verified official asset

CI downloads the official Viewer `avatar_head.llm` at pinned Viewer commit `dafb28b207a4c0f96235a3789f289d5c843025a2` and runs the parser integration test. The inspected asset contains 1,132 base vertices, 1,844 faces, 2 skin-joint names and 95 Morph records.

The test fetches the asset during CI; the binary asset is not copied into this repository or bundled into the application.

## Deliberate limitations

- Packed LLM weights use a 1-based expanded joint-pair slot in the integer part and a fractional interpolation between the primary joint and its following child. The reader now decodes these into canonical `SkinWeights` when the caller supplies the explicit mesh-specific expanded joint-pair table. The official head integration test validates its `mNeck -> mHead` chain and normalized influences. `build_linden_expanded_joint_pairs` now constructs the depth-first, branch-expanded table from `avatar_skeleton.xml` and the mesh's declared skin-joint subset. The official head integration test exercises this path using the pinned Viewer skeleton.
- `bind_linden_lod_mesh(base, lod)` binds the LOD face list to the base mesh without duplicating geometry. This follows `LLPolyMeshSharedData::setupLOD` and `LLPolyMesh` construction: coordinates, normals, binormals, UVs and weights are shared from the base mesh, while LOD faces remain in base-vertex index space. The base mesh's remap table is a separate source-to-destination lookup used by Viewer `getSharedVert()` when resolving UVs; it must not be applied as a blanket face-index reorder. CI checks all four official head LODs, all four hair/upper/lower/skirt LODs, and the official eye LOD against their corresponding base meshes.
- Source transform metadata is preserved without applying an unverified coordinate-system conversion.
- Morph coordinate deltas are exposed as dense canonical deltas for the current mesh model. Normal, binormal and UV deltas remain available in the original sparse Morph records and are not yet evaluated by the preview pipeline.
- The official `avatar_eye_1.llm` file is not currently accepted by the shared LOD binder: its face stream contains negative signed 16-bit indices, while the corresponding Viewer loader stores those values without an explicit non-negative check. We have deliberately excluded this asset from generic LOD binding rather than reinterpret negative indices as unsigned. Its exact runtime meaning and whether the asset is malformed or follows an eye-specific convention remain unresolved.
- This is a reader for Linden's built-in avatar mesh format, not an importer for user-uploaded COLLADA rigged attachments.

## Next engineering steps

1. Verify packed weight semantics and expanded joint-name construction from the current Viewer source.
2. Extend official LOD coverage from head to body, hair, skirt and eye meshes (now included in CI).
3. Add normal/binormal/UV Morph evaluation to the mesh evaluation model.
4. Connect `avatar_lad.xml` parameter IDs and driver curves to these real Morph records.
5. Validate the resulting deformed head and exported DAE in Second Life.


## Avatar parameter to real Morph evaluation

`core/sl/morph_binding.py` resolves each `<param name>` in the official `avatar_lad.xml` to a same-named sparse Morph record in the declared `file_name` mesh. It exposes the Linden parameter ID, range, default, sex, wearable and edit group. `apply_linden_morph_parameters` applies direct visual-parameter values to canonical `MeshAsset` Morphs, clamps values to the XML range, uses defaults for omitted parameters, and returns deformed positions without mutating the base mesh. Driver curves and volume morphs remain explicitly outside this direct-morph evaluator.

CI now downloads the pinned official `avatar_lad.xml` alongside `avatar_head.llm`, verifies that real head parameters such as `Big_Brow` and `Big_Ears` resolve to native Morph records, and verifies that changing `Big_Brow` changes actual head vertex positions.


## Driver parameter curves

The `avatar_lad.xml` parser now preserves each `<driven>` entry's optional `min1`, `max1`, `max2`, and `min2` control points. `evaluate_linden_driver` reproduces the Viewer piecewise-linear driven-parameter mapping, including rising segments, plateaus and falling segments, and resolves target parameter IDs across mesh/skeleton contexts. Official integration tests validate `Wide_Nose` driving both the `20517` mesh Morph parameter and `30517` skeleton parameter. Skeleton parameter application itself remains a separate transform-evaluation task.
