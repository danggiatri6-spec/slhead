# Blender engine capability audit for SLHead

Date: 2026-12-06  
Reference repository: https://github.com/blender/blender (official GitHub mirror, branch `main`)

## Decision

**Do not embed Blender or import its runtime modules.** Implement a small domain-specific geometry engine for rigged SL heads. Read Blender's source as an algorithm reference and only copy source code when there is a concrete need and the applicable GPL obligations are accepted.

Blender is a large C/C++ application with internal data structures and build dependencies. BMesh, dependency graph, RNA, armature evaluation and viewport code are not isolated drop-in libraries. Reimplementing the small subset needed by a topology-preserving head editor is likely cheaper to package, test and maintain.

## Source-level findings

The following official source files were inspected:

| Blender source | Responsibility | SLHead decision |
|---|---|---|
| `source/blender/blenkernel/intern/key.cc` | Shape-key data and evaluation | Reimplement relative morph blending on the existing `MorphTarget` model. Preserve basis-relative vertex deltas and deterministic weights. |
| `source/blender/blenkernel/intern/armature_deform.cc` | Armature deformation / vertex skinning | Reimplement linear blend skinning with explicit matrix convention and fixtures. Do not import Blender pose-channel machinery. |
| `source/blender/blenkernel/intern/mesh_validate.cc` | Mesh and deform-weight validation | Extend `MeshAsset.validate` with topology, finite-number, index, and weight checks. |
| `source/blender/bmesh/operators/bmo_smooth_laplacian.cc` | Laplacian mesh smoothing | Implement a compact adjacency-based smoothing utility for Morph deltas. |
| `source/blender/blenlib/intern/math_matrix.cc` | Matrix math primitives | Use NumPy initially; define row/column-major conversion only at COLLADA boundaries. |
| `source/blender/bmesh/intern/*` | Editable BMesh topology and operators | Do not port BMesh wholesale. SLHead primarily preserves topology and needs adjacency, edge-face incidence, boundary detection and local smoothing. |

Each inspected Blender C/C++ source file declares `SPDX-License-Identifier: GPL-2.0-or-later`. The repository's `COPYING` file identifies the GNU GPL. Check each file's SPDX header and bundled dependency licenses before copying any code; the repository-wide label alone is not enough for third-party assets or libraries.

## Capability split

### Implement in SLHead (core requirements)

- Indexed mesh storage, polygon faces, UV table and per-corner UV indices.
- Vertex and edge adjacency, edge-to-face incidence, boundary/non-manifold detection.
- Face/vertex normal calculation and topology validation.
- Basis-relative and sparse Morph targets with deterministic blending.
- Bento skeleton hierarchy, bind pose, inverse bind matrices and vertex weights.
- Linear blend skinning with explicit, tested transform conventions.
- Brush masks, symmetry, region masks and Morph authoring.
- COLLADA import/export for the SL-supported subset.

### Use third-party libraries instead of porting Blender

- NumPy for dense vector and matrix operations.
- SciPy only where spatial indexing or sparse solvers materially help.
- PySide6 for desktop widgets.
- Three.js for browser visualization.
- Optional C++/Eigen acceleration only after profiling identifies a bottleneck.

### Do not implement in the first SLHead release

- General-purpose modifier stack.
- Full BMesh editable half-edge model.
- Dependency graph / node graph.
- Cycles/Eevee rendering.
- General animation system, video, compositing or Blender file compatibility.

## First independent implementation

Added `core/asset/topology.py`:

- Builds deterministic vertex-neighbor lists.
- Builds edge-to-face incidence.
- Identifies boundary and non-manifold edges.
- Smooths per-vertex vectors/scalars and Morph deltas using uniform Laplacian averaging.
- Can preserve boundary vertices.
- Does not alter positions, faces, UVs, skeleton or skin data.

This is a compact domain-specific utility inspired by the problem class addressed by BMesh/Laplacian smoothing; it is a new SLHead implementation, not copied Blender source.

## Next engineering steps

1. Add face/vertex normal computation and topology validation.
2. Add a sparse Morph representation and relative-target blending tests.
3. Implement linear blend skinning against explicit 4x4 matrix fixtures.
4. Add Bento-specific matrix/axis conversion tests using known SL assets.
5. Benchmark dense NumPy vs sparse Morph data on real head meshes before choosing an optimization.
6. Build the independent viewport and GUI only after the geometry core has stable fixtures.

## Important limitations

- This audit is not a complete review of every Blender subsystem or every dependency license.
- The current SLHead importer/exporter still supports a limited COLLADA subset.
- The current 31 sliders are not yet connected to a complete real-world SL Morph library.
- No SL uploader acceptance is claimed.
