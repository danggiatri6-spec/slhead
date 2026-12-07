# SLHead Studio

Independent Second Life rigged-mesh head creator. This repository is the shared engine foundation for a native desktop application and a browser/cloud application. It is **not** a Blender add-on and Blender is not a runtime dependency.

## Current milestone: Rigged DAE round-trip + facial slider schema

- A Python asset model for mesh topology, UVs, skin weights, skeleton joints and morph deltas.
- A COLLADA/DAE inspection importer for geometry, UVs, skin controllers, joint names, inverse bind matrices and vertex weights.
- Integrity checks for topology, UV preservation, normalized skin weights and morph compatibility.
- A shared 31-control facial slider catalog and a controller that maps UI values to morph weights.
- A Blender-independent Linden Lab `avatar_skeleton.xml` reader that preserves bone hierarchy, source-space position/rotation/pivot/end/scale, support flags, aliases and collision-volume names.
- A Linden `avatar_lad.xml` reader for appearance parameter IDs, names/labels, value ranges/defaults, wearable/sex/edit groups, mesh-file associations, morph declarations, volume morphs, skeleton parameters and driver-to-driven parameter links. It preserves repeated IDs across mesh/LOD contexts and does not claim that XML metadata alone supplies morph geometry.
- Non-destructive morph authoring primitives: Gaussian vertex brushes, composable vertex masks, sculpt strokes and topology-aware delta smoothing. These author per-vertex MorphTargets; the slider catalog alone does not fabricate head-specific facial shapes.
- Automated tests using synthetic COLLADA fixtures plus an opt-in integration test against the upstream Ruth2 v4 head DAE. CI downloads a pinned upstream revision temporarily, imports it, exports it, reimports it and compares geometry, UV corners, skeleton transforms and skin weights.

The COLLADA scene pipeline now imports and exports multiple independently rigged geometries with per-controller skin bindings and one shared skeleton; regression coverage verifies round-trip vertex data, skin influences and per-corner UV seams across separate mesh parts. The current importer/exporter still supports a deliberately limited rigged-mesh COLLADA subset. The native Linden pipeline decodes real binary .llm Morph records and packed skin weights, resolves avatar_lad visual parameters and driver curves, evaluates skeleton and collision-volume distortions, builds the Viewer-expanded joint render palette (including the synthetic avatar root), and applies Morphs before native packed-weight skinning. A scene-level native LLM path now evaluates multiple loaded meshes independently with their own Morphs and Viewer palettes. Native LLM Morph evaluation also applies sparse normal, binormal and UV deltas alongside vertex-position deltas without mutating source attributes. CI downloads pinned official Viewer head, eye, eyelash, hair, upper-body, lower-body and skirt meshes plus skeleton and avatar_lad data; it validates parsing, palette indices, skinning and multi-mesh appearance deformation. The pinned Ruth2 v4 head also passes this subset's import/export/reimport test (1,529 vertices, 2,968 triangles and 46 joints). Remaining work includes complete Viewer-equivalent coordinate/bind-matrix conversion, expanded Bento and multi-mesh validation, full COLLADA scene/material coverage, and SL Viewer upload/in-world acceptance. The browser editor now accepts multiple base Linden `.llm` parts in one session. Its FastAPI bridge evaluates the existing native appearance pipeline per selected mesh: avatar_lad skeleton distortions, actual LLM vertex Morphs, Viewer-expanded joint palette construction and packed-weight skinning. Morph-driven UV deltas are forwarded to Three.js; surface normals are recalculated after deformation. Only real Morph bindings become sliders. The Windows desktop bundle now packages the local FastAPI process and compiled Three.js editor together; CI smoke-tests the executable and publishes a downloadable ZIP artifact. Mesh-part transforms/material fidelity and full Viewer visual parity remain under validation, and SL Viewer upload/in-world acceptance is still pending.

## Architecture

```
apps/
  desktop/       # planned: standalone Windows desktop shell
  web/           # planned: shared Three.js interface
  api/           # planned: FastAPI cloud service
core/
  asset/         # canonical in-memory mesh/rig/morph model
  collada/       # DAE parsing, validation and later export
  morph/         # morph application and slider definitions
tests/
  fixtures/
```

The desktop and cloud applications will call the same `core` package. Blender may be used manually as an optional development diagnostic, never as a user-facing runtime requirement.

## Run the MVP

### Windows desktop build

The repository vendors the pinned official Viewer avatar assets and the Windows CI job builds a self-contained `SLHeadStudio` folder containing the Python API, compiled Three.js editor, and default avatar resources. Download the `SLHeadStudio-Windows-x64` workflow artifact, extract it, and run `SLHeadStudio.exe`. No Node.js or Python installation is required on the target PC. The desktop package now includes a pinned official Second Life Viewer default avatar set (`avatar_head.llm`, `avatar_eye.llm`, `avatar_eyelashes.llm`, `avatar_lad.xml`, and `avatar_skeleton.xml`). The editor loads this set automatically on startup; custom matching files remain available as an override. A preview skin texture is optional and is not bundled in this build.

### Run from source

Python 3.11+ and Node.js 20+. The pinned official Viewer head, eye, eyelash, `avatar_lad.xml` and skeleton are committed under `apps/desktop/assets/default-avatar`, so source checkouts load the built-in Head offline. No first-run asset download is required.

```bash
python -m pip install -e ".[dev,api]"
python -m uvicorn apps.api.main:app --host 127.0.0.1 --port 8000
```

In another terminal:

```bash
cd apps/web
npm install
npm run dev
```

## Blender engine migration research

SLHead does not embed Blender or require Blender at runtime. We have audited Blender's Shape Key, armature deformation, mesh validation, Laplacian smoothing, matrix math and BMesh source areas. The implementation plan and licensing notes are in [BLENDER_ENGINE_PORT_AUDIT.md](docs/BLENDER_ENGINE_PORT_AUDIT.md). The first standalone topology utilities are in `core/asset/topology.py` and provide adjacency, edge-face incidence, boundary/non-manifold detection and Morph-delta smoothing.

## Avastar migration research

The public `jackmeeple/avastar` source repository declares GPL-3.0 for its Python add-on. Its `lib/LICENSE.txt` separately identifies the bundled Second Life Viewer artwork/data as CC BY-SA 3.0. Do not treat the entire repository as one license, and do not copy Avastar `.blend`, `.llm`, XML or artwork assets into this project without preserving the applicable attribution/share-alike terms. Our first independent port is a clean-room format reader for Linden `avatar_skeleton.xml`; Avastar's `data.py`, `shape.py`, `rig.py` and `mesh.py` remain research references, not runtime dependencies. See [AVASTAR_PORTING_AUDIT.md](docs/AVASTAR_PORTING_AUDIT.md).

## Bundled default Linden avatar assets\n\nThe default Head, eyes, eyelashes, `avatar_lad.xml` and `avatar_skeleton.xml` are vendored from the Second Life Viewer repository at pinned commit `dafb28b207a4c0f96235a3789f289d5c843025a2`, under `indra/newview/character/`. The files are kept in `apps/desktop/assets/default-avatar` and are included in both source checkouts and desktop builds. See `apps/desktop/assets/default-avatar/ASSET_SOURCE.md` for provenance; retain upstream asset notices and applicable terms when redistributing.\n\n## Candidate source assets

The Ruth2 v4 head DAE is used as an external integration-test asset from pinned upstream revision `aab3faf9ddb2d5c69cd5746f4bc4233c9d990270`:
https://github.com/RuthAndRoth/Ruth2/tree/master/Mesh/Ruth2_v4

It is **not bundled** in this repository. The upstream `LICENSE.md` states that avatar mesh parts are AGPL and identifies separate CC-BY obligations for the UV map and rig components. Review the full upstream license files and attribution obligations before redistribution, derivative distribution or commercial use. CI downloads the DAE temporarily only for testing. A successful automated round-trip is not equivalent to SL uploader acceptance or in-world validation.

## Non-negotiable data invariants

1. Morphs change vertex positions only; they do not change topology, UVs, joints or skin weights.
2. UV coordinates and face/index topology remain stable through morph application.
3. Skin weights are non-negative and normalized per vertex when present.
4. Import validation reports unsupported or ambiguous DAE constructs instead of silently claiming lossless support.
5. Export compatibility must ultimately be tested by uploading to Second Life and inspecting the result in-world.


### Linden Binary Mesh reader

The independent core now includes a strict reader for Linden `.llm` base meshes and LOD face data. It reads base geometry, UVs, optional packed weights and joint names, sparse Morph records, and vertex remaps. CI validates the reader against a pinned official Second Life Viewer `avatar_head.llm` asset. Packed skin weights are decoded and evaluated through the Viewer-compatible expanded joint render palette; the implementation and remaining format constraints are documented in [LLM format audit](docs/LLM_FORMAT_AUDIT.md).


### Native avatar Morph and Bento weight binding

The LLM reader decodes Linden's packed scalar skin weights using a skeleton-derived Viewer-expanded joint-pair table. The `avatar_lad.xml` resolver binds visual parameters to real Morph records in their declared mesh files, retaining ranges/defaults and mesh context. CI validates the generated palette and native skinning against official Viewer head and auxiliary avatar meshes, and verifies real parameter-driven deformation across a multi-mesh scene.


### Native Linden slider and driver evaluation

The native appearance pipeline now resolves `avatar_lad.xml` visual parameters to actual `.llm` Morph records, evaluates direct Morph sliders, decodes packed head weights using a skeleton-derived expanded joint table, and evaluates Linden's `min1/max1/max2/min2` driver curves. Official Viewer head, skeleton and appearance assets are downloaded at a pinned source revision in CI; the integration suite verifies real vertex deformation and driver links. Skeleton-driven bone transforms and volume morph evaluation are the remaining appearance-evaluation layers.
