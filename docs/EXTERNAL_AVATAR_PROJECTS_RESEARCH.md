# External Avatar Editor and Mesh Engine Research

Research date: 2026-12-06

This audit focuses on reusable engineering patterns and source-level implementations, not on adopting another application's complete runtime. SLHead remains an independent application with a native Linden asset pipeline.

## Projects examined

### 1. VRM Avatar Maker — ffunch/vrm-avatar-maker

Repository: https://github.com/ffunch/vrm-avatar-maker

Inspected source:
- `web/lib/avatar-core.js`
- `web/lib/preview.js`
- `web/editor/editor.js`
- `web/lib/photo-fit.js`
- `README.md`

Important implementation patterns:

1. **Sparse morph targets.** The asset pipeline stores changed vertex indices as gap-encoded unsigned 16-bit values and per-vertex XYZ deltas as signed 16-bit values. The runtime reconstructs the absolute indices and accumulates only affected vertices. This is much more compact than storing a dense XYZ delta for every vertex.
2. **Quantized binary asset packs.** A JSON layout describes offsets, counts and typed-array formats in binary files. Byte-plane encoding is reversed at load time. This gives fast, low-overhead loading from a static web host.
3. **Relative morph targets.** The editor creates Three.js morph attributes with `morphTargetsRelative = true`; each target is a delta from the same base geometry. The slider stack composes multiple targets by multiplying deltas by weights and accumulating them into a fresh output buffer.
4. **Macro target interpolation.** A high-level body setting is resolved to low/high target pairs and interpolated weights. Face modifiers similarly resolve to one or more positive/negative targets. The UI slider is therefore a semantic control, not necessarily a one-target-to-one-slider mapping.
5. **Photo fitting as bounded optimization.** The photo pipeline uses detected face landmarks/blendshape measurements, weighted alignment and a bounded damped least-squares solver. Variables are constrained to slider ranges; variables that hit bounds are pinned and the remaining system is re-solved.
6. **Fitted clothing.** The item fitter stores references to three base-mesh vertices plus barycentric weights and an offset. Each worn item's vertices can be refitted against the deformed base body; skin weights and face shapes are transferred from the base.
7. **Live preview and export validation.** The preview loads the actual exported VRM through the same runtime loader, normalizes/combines skeletons, applies a known pose and updates spring bones. This is a useful pattern: preview the export artifact, not only an in-memory approximation.

SLHead adaptation:
- Keep Linden `.llm` decoding as the source of truth, but add a generic sparse Morph storage/codec for authored custom Morphs and cache formats.
- Add a `MorphStack` evaluator that starts from immutable basis positions and accumulates sparse deltas, returning a reusable output buffer.
- Separate semantic slider definitions from Morph records. A slider can resolve to multiple targets with weights/curves.
- Reuse bounded least-squares concepts for photo-to-SL-slider fitting after a calibrated landmark-to-slider Jacobian exists.
- Add an export-preview parity test: import the exported DAE back and compare geometry, UVs, skeleton, bind matrices and weights.

### 2. CharacterStudio — M3-org/CharacterStudio

Repository: https://github.com/M3-org/CharacterStudio

Inspected source:
- `src/library/characterManager.js`
- `src/library/load-utils.js`
- `docs/docs/Developers/Managers/character-manager.md`

Important patterns:
- A central manager owns a root scene object, character object, loaded trait state and separate services for animation, screenshots, blinking, expressions, look-at, textures and manifest data.
- Trait groups are loaded independently and tracked as replaceable units, rather than baking every asset into one monolithic model.
- VRM morph target names are restored from glTF primitive extras (`targetNames`) and numeric fallback dictionary keys are removed.
- VRM 0.x and 1.0 differences are normalized at the loader boundary.
- The architecture explicitly separates the 3D model from selection/manifest metadata.

SLHead adaptation:
- Use a thin `HeadStudioSession` / `AvatarDocument` as orchestration, with dedicated services for asset loading, morphs, skinning, texture projection, validation, preview and export.
- Keep face/head/teeth/eyes/eyelashes as independently replaceable mesh parts where topology and UV requirements permit.
- Normalize DAE source conventions once in importers; keep the core model format version-neutral.

### 3. Ruth2 / Roth2 — RuthAndRoth

Repositories:
- https://github.com/RuthAndRoth/Ruth2
- https://github.com/RuthAndRoth/Roth2

Inspected source: README and repository layout.

Important patterns:
- Real OpenSim/Second Life-compatible mesh avatars, standard SL UV usage, Blender development kits and pre-exported DAE artifacts are maintained together.
- The project provides a useful real-world compatibility reference for UV layouts, mesh construction, rigging and upload-oriented exports.
- It is an asset/mesh reference, not a standalone facial morph editor. Do not mistake its Blender kit for a runtime editing engine.

SLHead adaptation:
- Maintain a curated compatibility fixture set: head, body, hands, UVs, rigged DAE, and known upload-ready exports.
- Validate against multiple real SL-compatible meshes, not only one official viewer mesh.
- Compare UV seams and per-corner UVs explicitly; never assume a single UV per position vertex.

### 4. Viewport Avatar Toolset — squeedledorf/viewport-avatar-toolset

Project page: https://opendeer.net/en/repo/squeedledorf/viewport-avatar-toolset
Repository: https://github.com/squeedledorf/viewport-avatar-toolset

The project description advertises native Second Life Bento posing/animation, IK/FK, retargeting, facial blendshapes, live facial capture, rigging and rigged COLLADA export. It is the closest discovered adjacent SL-specific desktop application. The repository source tree was not successfully retrieved in this pass, so its internal implementation has not yet been audited. Treat the feature description as a lead, not as verified code behavior.

Next source audit should prioritize its COLLADA exporter, skeleton mapping, skin-weight writer, rigging UI and facial blendshape handling. If its implementation is available, compare it with SLHead's exporter before writing another exporter path.

### 5. MakeHuman / MakeTarget

References:
- https://www.makehumancommunity.org/assets/creatingassets/maketarget/targets.html
- https://static.makehumancommunity.org/oldsite/faq/what_is_a_target.html

The target model is a fixed-topology basis mesh plus relative vertex offsets. Multiple targets can be combined; one semantic slider may select one or more targets, including inverse targets for negative values. This is a strong conceptual match for SL's `.llm` Morph records, although MakeHuman's target format and SL's Morph encoding are not interchangeable.

## Recommended SLHead engineering changes

### A. Build a generic sparse Morph stack

Proposed interface:

```python
MorphTarget(
    name: str,
    vertex_indices: ndarray[int],
    position_deltas: ndarray[float32],  # (K, 3)
)
MorphStack.evaluate(
    basis_positions,
    target_weights: Mapping[str, float],
    out=None,
)
```

Requirements:
- Immutable basis positions.
- Sparse deltas in canonical vertex-index space.
- Deterministic accumulation order.
- Range validation and finite-value checks.
- Reusable output buffers.
- No changes to topology, UVs, skeleton or weights.
- Optional dense cache for GPU/Three.js upload.

### B. Separate control graph from geometry

Represent a control as:
- stable parameter ID and name,
- allowed range/default,
- input normalization,
- direct Morph target mappings,
- optional piecewise driver curve,
- optional skeleton transform mapping,
- mesh/LOD context.

This avoids the current trap of assuming every visual parameter directly corresponds to exactly one Morph.

### C. Split the application into stable layers

- `core/sl`: Linden source formats and appearance semantics.
- `core/mesh`: topology, sparse Morph stack, normals, smoothing and spatial queries.
- `core/rig`: skeleton transforms, bind matrices, LBS and joint parameter evaluation.
- `core/collada`: strict DAE import/export and round-trip tests.
- `core/texture`: UV-aware face photo projection and texture composition.
- `app/desktop`: PySide6 application shell.
- `app/web`: Three.js preview and Web UI.
- Both apps call the same Python domain engine through local service/API boundaries; browser preview consumes canonical mesh/morph data.

### D. Priority order

1. Audit VATs source and verify if it can contribute a tested SL rigged DAE writer or skeleton/weight algorithms.
2. Implement generic sparse Morph stack and multi-target slider mapping using the patterns observed in VRM Avatar Maker / MakeHuman.
3. Implement `param_skeleton` transform evaluation from official Viewer behavior, including transform order and coordinate-space tests.
4. Add full export/import round-trip tests against real SL-compatible DAE fixtures.
5. Build a thin desktop/web preview shell only after the same session can load, deform, validate and export a real head.

## Scope and cautions

This research does not claim that the external projects are interchangeable with SL's appearance system. VRM uses glTF morph targets and humanoid conventions; MakeHuman uses its own target/asset format; Ruth2 provides SL-compatible assets; VATs is SL-focused but its source needs a separate inspection. Reuse engineering ideas and verify every format conversion against Linden's viewer behavior.


### Sparse Morph implementation landed in SLHead

SLHead now has `SparseMorphTarget` in `core/asset/model.py`. It stores unique vertex indices and compact per-index XYZ deltas, validates finite values and index shape, and applies deltas only to affected vertices. The Linden `.llm` importer now coalesces sparse records and creates these sparse targets instead of allocating one dense XYZ array per Morph. This follows the sparse-target pattern observed in VRM Avatar Maker while preserving Linden's original vertex index space. Tests cover sparse deformation, non-mutation, invalid indices and non-finite weights.


## VATs source and architecture findings

The VATs repository is a standalone C++20 application. Its own documentation separates:
- `core/`: plain C++ animation/rigging engine with no UI or renderer dependency.
- `ui/`: Dear ImGui panels that call the host through an interface.
- `app/`: SDL3 host and OpenGL scene renderer.

It supports Second Life Bento animation, face controls, model rigging and rigged COLLADA export. Its public build instructions also expose a core-only test build (`VATS_BUILD_APP=OFF`), which is a useful architecture pattern for SLHead: keep the domain engine testable without a desktop window.

Source: https://github.com/squeedledorf/viewport-avatar-toolset
Repository overview and build layout were inspected on 2026-12-06. VATs is LGPL-2.1-only. The project is a reference and candidate for isolated module reuse; do not copy files into SLHead without retaining the applicable notices and meeting LGPL source/linking obligations.

## Viewer-backed skeleton parameter behavior

The Viewer implementation in `LLPolySkeletalDistortionInfo::parseXml` reads each `param_skeleton/bone` entry as a required scale deformation and an optional position offset. During initialization it resolves the named joint, stores its scale deformation, and propagates a derived scale deformation only to immediate child joints whose `inheritScale()` returns true. The default `LLAvatarJoint::inheritScale()` is false; collision-volume joints override it to true.

At evaluation time, the Viewer applies the difference between the new effective parameter weight and the previously applied weight to the joint's scale and position. Therefore the runtime is differential/stateful, not a one-shot absolute replacement of a joint transform. SLHead's first evaluator computes deterministic transforms from the XML base pose and summed parameter contributions; it deliberately does not yet claim exact differential runtime parity or collision-volume inheritance. Those require explicit state and collision-volume modeling.

Sources:
- https://megapahit.org/viewer.git/tree/indra/llappearance/llpolyskeletaldistortion.cpp
- https://megapahit.org/viewer.git/tree/indra/llappearance/llavatarjoint.h
- https://wiki.secondlife.com/wiki/Avatar_lad.xml

## SLHead implementation update

- `avatar_lad_xml.py` preserves each skeleton bone's scale and optional offset vector in `LindenSkeletonBoneDelta`.
- `core/sl/skeletal_distortion.py` evaluates direct skeleton parameters into local joint scale/position values, with finite-value validation, range clamping, missing-bone detection and sex filtering.
- This is an initial deterministic evaluator. It does not yet implement collision-volume inheritance, the Viewer's incremental last-weight state, or the complete driver-to-skeleton-to-volume evaluation order.


## Viewer-verified collision-volume behavior (2026-12-06)

Pinned Viewer source inspected:
- `indra/llappearance/llpolyskeletaldistortion.cpp`
- `indra/llappearance/llavatarjoint.h`
- `indra/llappearance/llpolymorph.cpp`
- `indra/newview/character/avatar_skeleton.xml`

Observed behavior:
- `LLPolySkeletalDistortion::apply` uses the effective sex-aware weight and applies only the difference from `mLastWeight`; scale and offset are accumulated on the current joint transform.
- `LLAvatarJoint::inheritScale()` defaults to false. `LLAvatarJointCollisionVolume::inheritScale()` returns true.
- During skeletal distortion setup, only immediate child joints that opt into `inheritScale()` receive a derived scale deformation. In the avatar skeleton, collision volumes are represented as children of bones.
- `LLPolyMorphTarget::apply` applies `volume_morph` scale and position deltas using the Morph's differential weight, separately from the skeletal inheritance path.

SLHead now parses collision-volume parent, position, rotation and scale, validates duplicate names and parent references, and evaluates:
- direct bone scale/offset parameter contributions;
- inherited scale deformation on immediate collision-volume children only;
- direct `param_morph/volume_morph` scale/position contributions;
- sex mismatch using the parameter's default weight.

The evaluator computes an absolute result from immutable XML base transforms. This is mathematically equivalent for independent additive parameter deltas, while avoiding repeated-update drift. It does not yet model Viewer animation blending, attachment position overrides, collision-volume rotation changes, or the full avatar update lifecycle. The evaluator returns source-space local transforms and does not claim final world-space matrices.

Primary pinned source: https://github.com/secondlife/viewer/tree/dafb28b207a4c0f96235a3789f289d5c843025a2


## Deeper VATs rigging/export source audit

Inspected VATs' actual implementation files (not only its README):
- `core/src/bone_heat.cpp`: robust cotangent Laplacian built over a tufted cover, intrinsic-Delaunay edge flips, area mass and sparse Cholesky solve. This is substantially more robust on open/non-manifold avatar meshes than naïve uniform Laplacian smoothing.
- `core/src/auto_rig.cpp`: marker-guided rig generation from cross-sections of the mesh. It samples cuts through the surface, rasterizes section contours into a grid, finds filled connected regions, then uses SL skeleton proportions as low-confidence priors. It is not a black-box AI auto-rigger.
- `core/src/weight_paint.cpp`: welds duplicated seam vertices into a shared paint topology, builds graph adjacency, supports connected-surface brush traversal, and redistributes remaining influence weights to neighboring-weight votes or a parent joint.
- `core/src/shape.cpp`: parses avatar_lad visual parameters, evaluates chained driver parameters recursively, applies sex-specific defaults, and maps volume morphs into collision-volume joint scale/offsets. This is a strong reference for our unified appearance engine.
- `core/src/dae.cpp`: COLLADA parsing is a dedicated core module, separate from the UI.
- `core/src/rig_export.cpp`: validates uploader-specific joint/vertex/face limits, joint offsets, bind pose consistency, and checks the emitted rigged DAE against the uploader's interpretation.

Architecture takeaway: VATs is not just an animation GUI; its core already contains independent rigging, heat-weight, paint, SL shape, DAE and rig-export subsystems. Its core-only build and test target are an excellent model for our separation of domain engine and desktop/web shells.

SLHead implementation based on the audit:
- Added a first SL uploader preflight for the documented 110 skin-joint and 65,534 per-face vertex limits, plus the four-influence limit.
- The exporter currently emits one geometry/one triangles primitive, so its material-face partition limit is not yet relevant. This must be revisited when multi-material face export is added.
- Added unit tests for the joint and influence constraints.

VATs source is LGPL-2.1-only. We are using its implementation as a technical reference and are not copying its C++ files into SLHead. The algorithmic concepts are being reimplemented in our own Python domain layer; any future direct source reuse must retain required notices and comply with LGPL terms.


## Current SLHead validation scope

The latest tests exercise real pinned Viewer head/skeleton/appearance assets, Ruth2 v4 DAE import, sparse Linden Morph decoding, driver evaluation, skeleton transforms, collision-volume inheritance, volume morphs, and SL uploader preflight limits. A previous CI run exposed a stale expected-value assertion for a 0.5-weight volume morph; the expected result is now corrected to the Viewer differential-weight calculation (base volume scale + inherited parent deformation + 0.5 × volume-morph delta). A fresh CI run is required to confirm the corrected branch state.


Mesh-context handling is also explicit in the unified evaluator: volume morph entries are filtered by the selected .llm mesh file, so repeated avatar_lad parameter IDs on head/eyelash or other mesh contexts cannot accidentally stack unrelated volume deltas.


SLHead now exposes evaluate_linden_mesh_appearance as a per-mesh orchestration entry point: it resolves driver values once, applies the bound native vertex Morphs to a fresh position array, and returns the matching skeleton and collision-volume transforms for the same mesh context. It is the first shared domain-engine entry point suitable for both desktop and cloud front ends; UI integration and real Viewer parity tests remain separate work.


The unified engine's regression fixture uses a half-weight skeleton scale and half-weight volume morph. Its expected collision-volume scale therefore includes half of each contribution, not the full slider deltas.
