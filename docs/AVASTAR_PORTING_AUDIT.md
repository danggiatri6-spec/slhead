# Avastar-to-SLHead porting audit

Date: 2026-12-06

## Repository and license findings

Research target: https://github.com/jackmeeple/avastar (default branch `master`).

- GitHub repository metadata declares **GPL-3.0** for the add-on source.
- The repository's `lib/LICENSE.txt` separately says artwork in that folder comes from the Second Life Viewer and is licensed **CC BY-SA 3.0** by Linden Lab.
- Therefore the add-on source and bundled viewer-derived assets must not be treated as a single license. Preserve notices and share-alike obligations for any viewer-derived material that is redistributed.
- This project currently does not vendor Avastar source, `.blend` files, `.llm` meshes, textures, or Linden XML assets. We are implementing independent readers and data models and documenting source attribution.

## Useful source modules

| Avastar path | Useful capability | Porting assessment |
|---|---|---|
| `lib/avatar_skeleton.xml` | Linden skeleton hierarchy, base/extended support, local positions, rotations, pivots, ends, scales, collision volumes | High value. It is a data format and can be parsed without Blender. |
| `lib/avatar_lad.xml` | Appearance parameter definitions and reference to the skeleton | High value. Next candidate for a standalone slider-definition importer; verify every referenced morph asset and its license. |
| `lib/avatar_head.llm` and related `.llm` files | Base mesh, UVs, skin data and sparse morph data | Technically valuable, but bundled assets are separately licensed CC BY-SA 3.0. Do not redistribute without attribution and share-alike compliance. |
| `data.py` | LLM reader, shape driver loading, skeleton construction and metadata | Mixed. Some parsing/data logic is separable; it currently imports Blender and `mathutils`. |
| `shape.py` | Shape parameter normalization, driver definitions, mesh-shape/morph assembly | Mixed. The parameter and sparse-delta logic is reusable in principle; property registration, object access, handlers and shape-key operations are Blender-specific. |
| `rig.py` | SL joint offsets, hierarchy adjustment, bind and inverse-bind matrix calculations | High-value reference, but strongly coupled to Blender armatures, pose bones and `mathutils`. Reimplement against SLHead's own vector/matrix types and validate numerically. |
| `bind.py` | Bind pose storage, rest-pose conversion and joint position editing | Mixed. The math can be ported; operators, text blocks and armature mutation cannot. |
| `mesh.py` | Mesh validation, weight operations, Collada export UI and UV operations | Mixed. Weight algorithms and Collada rules can inform the independent engine; Blender operators, BMesh and UV operators must be replaced. |

## Confirmed Blender coupling

The inspected module headers and call sites show direct dependencies on:

- `bpy` / `bpy.props` / `bpy.types`: Blender data model, UI, operators, registration and handlers.
- `mathutils`: Vector and Matrix types.
- `bmesh`: Blender's editable mesh API.
- `bpy_extras.io_utils`: Blender file-dialog/export integration.

Consequently, importing Avastar modules directly into SLHead would not produce a Blender-free program. The viable route is to port data formats and isolated algorithms, not to embed Avastar's add-on modules.

## Work completed in SLHead

Implemented `core/sl/skeleton_xml.py` as a standard-library-only parser for Linden `avatar_skeleton.xml`:

- Reads nested `<bone>` elements and reconstructs parent relationships.
- Preserves source-space `pos`, `rot`, `pivot`, `end`, and `scale` values.
- Preserves support category, connected flag and aliases.
- Collects collision-volume names.
- Validates duplicate names, parent references and declared element counts.
- Has no Blender or third-party runtime dependency.

The parser intentionally does **not** guess axis conversion, Euler rotation order, bind-matrix conventions or SL uploader behavior. Those require a separately tested conversion layer.

## Next porting sequence

1. Add a pinned, license-compliant test input for Linden skeleton XML and verify real Bento face-joint coverage.
2. Build a coordinate-conversion and matrix-construction module with explicit conventions and numerical tests against known SL/DAE fixtures.
3. Parse `avatar_lad.xml` into a neutral appearance-parameter catalog; preserve parameter IDs, labels, ranges, defaults, sex filters and parameter-to-morph relationships.
4. Inspect the LLM binary layout and sparse morph encoding. Keep viewer-derived assets outside the repository until CC BY-SA attribution/share-alike handling is decided.
5. Port the sparse morph application and weight mapping into the existing `MeshAsset` / `MorphTarget` model.
6. Port and validate SL bind/inverse-bind calculations against real Rigged Collada round trips.
7. Only then build the independent editor UI and desktop/cloud shells.

## Non-goals

- No Blender runtime dependency.
- No claim that the existing 31 generic sliders are already mapped to real Avastar/Linden morph deltas.
- No claim of SL upload acceptance until a generated DAE is uploaded and checked in-world.
