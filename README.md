# SLHead Studio

Independent Second Life rigged-mesh head creator. This repository is the shared engine foundation for a native desktop application and a browser/cloud application. It is **not** a Blender add-on and Blender is not a runtime dependency.

## Current milestone: Core foundation

- A Python asset model for mesh topology, UVs, skin weights, skeleton joints and morph deltas.
- A COLLADA/DAE inspection importer for geometry, UVs, skin controllers, joint names, inverse bind matrices and vertex weights.
- Integrity checks for topology, UV preservation, normalized skin weights and morph compatibility.
- Automated tests using small synthetic COLLADA fixtures.

The importer is deliberately an inspection-first foundation. Full COLLADA scene/material support, lossless round-trip export, live Three.js preview, desktop packaging, cloud API and synchronization are subsequent milestones. Do not treat a successful parse as proof of Second Life upload compatibility.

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

## Development

Python 3.11+:

```bash
python -m pip install -e ".[dev]"
pytest
```

## Candidate source assets

The Ruth2 v4 head DAE is being evaluated as a possible optional starter asset:
https://github.com/RuthAndRoth/Ruth2/tree/master/Mesh/Ruth2_v4

It is **not bundled** in this repository. Review the upstream license and attribution obligations before redistribution or commercial use. A DAE containing a skin controller and Bento-named joints still requires deeper skeleton, weight, UV and in-world upload validation.

## Non-negotiable data invariants

1. Morphs change vertex positions only; they do not change topology, UVs, joints or skin weights.
2. UV coordinates and face/index topology remain stable through morph application.
3. Skin weights are non-negative and normalized per vertex when present.
4. Import validation reports unsupported or ambiguous DAE constructs instead of silently claiming lossless support.
5. Export compatibility must ultimately be tested by uploading to Second Life and inspecting the result in-world.
