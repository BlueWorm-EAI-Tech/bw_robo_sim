# Conformal gripper pads / 2026-12-02

All four fingers now carry a nominal 4 mm conformal layer on the largest connected inward-facing contact patch of their original CAD STL. The metal CAD visuals and original body inertials remain unchanged. The tapered footprint and curved contact surface are preserved; this replaces the former left-only box pads. Each pad has 26 convex triangle-prism collision pieces rather than a single convex hull that would flatten the curve. Black meshes are visible; collision pieces are hidden.

## Geometry and closure

- Normal thickness: 3.999747 to 4.000262 mm (all four source patches).
- Contact patch area: approximately 2435 square mm per finger.
- Padded open gap: 91.33 mm, approximately 8 mm less than the bare CAD gap.
- Symmetric position-target maximum: approximately 45.665 mm per finger. Bare URDF joint ranges are retained, while actuator/action ranges reflect the pads.
- Empty closure uses a fixed-tendon sum-of-slide-travel limit at the geometric gap. Gripper position-servo velocity damping is increased from 8 to 80 N s/m to prevent closure overshoot with the padded target range. The tendon stop uses no extra activation margin. These are numerical control/stop settings, not identified pad stiffness or damping.
- Opposing pad-to-pad collision is disabled to avoid thin, tiled contact normals flipping after tunnelling. Pad-object and pad-scene collisions remain enabled. This is an approximate empty-closure stop, not a deformable rubber model.
- Metallic finger backing still has no separate collision model. Contact outside the padded region is not validated.

## Material and identification status

By user choice, friction `2 .02 .002`, contact `solref .008 1`, and `solimp .95 .99 .001` remain inherited and **uncalibrated**. Density, pad mass, hardness and compressibility are unknown; no pad mass was invented or added. This geometry update does not establish real grasp force, slip resistance, or payload capacity.

`realdata_v1` arm-response parameters and `baseline` remain unchanged. Historical identification metrics and their original provenance describe the earlier scene. They must not be read as new-geometry identification results. The new checks establish geometric consistency, numerical closure, rendering and simulated pick/place only.

## Reproduction and evidence

From project root:

```bash
.venv/bin/python scripts/build_assets.py
MUJOCO_GL=egl .venv/bin/python -m pytest -q
./scripts/demo.sh --output evidence/gripper_padding/realdata_final
./scripts/demo.sh --dynamics-profile baseline --output evidence/gripper_padding/baseline_final
```

`gripper_padding.json` records source transforms, contact faces, hashes, thickness and derived closure limits. `meshes/padding/*_construction.npz` stores source patches and normal-offset construction certificates. Tests verify asset hashes, source-face coincidence, normal thickness, watertightness and both grippers' maximum closure at each physics step.

Evidence: `evidence/gripper_padding/pytest.txt`, both demo output directories, `left_closeup.png`, `right_closeup.png`, and `closure_probe_final.json` (paths relative to project root).

Final validation: 13 tests passed (6 expected Gymnasium API warnings); both profile demos succeeded. Default-profile maximum cube center height: 0.567683703 m. Both grippers' maximum and final slide sums match 91.33 mm within numerical precision, checked at each 2 ms physics step for both profiles.
