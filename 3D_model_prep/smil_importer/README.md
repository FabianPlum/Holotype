# SMIL Model Importer — Blender add-on

Import, configure and export SMPL / SMIL parametric models from Blender.

This is the installable, modular successor to the old single-file
`SMIL_processing_addon.py` (kept under `3D_model_prep/legacy/` for reference).
The logic is split into focused modules:

| module | responsibility |
| --- | --- |
| `dependencies.py` | Detect `scipy` / `scikit-learn`; one-click installer in preferences |
| `state.py` | Shared Transformation-PCA components |
| `unpickler.py` | Legacy chumpy-aware `.pkl` loader |
| `core_mesh.py` | Leaf geometry / export utilities (uses `scipy`, lazily) |
| `pca.py` | PCA shape-space construction (uses `scikit-learn`, lazily) |
| `model_build.py` | Build Blender mesh / armature / shape-keys, export model |
| `measurements.py` | Joint distances, mesh measurements, SMPL data store |
| `properties.py` | Add-on `PropertyGroup` |
| `operators.py` | Import / export / generate / animation operators |
| `ui.py` | N-panel UI |

## Installing

1. Build the installable zip (from `3D_model_prep/`):

   ```bash
   python build_addon.py
   ```

   This produces `smil_importer.zip`.

2. In Blender: **Edit > Preferences > Add-ons > Install from Disk…**, pick
   `smil_importer.zip`, and enable **SMIL Model Importer**.

## Dependencies (scipy, scikit-learn)

These are **not** bundled with Blender. The add-on still registers without
them — the panels load, but shape-space (PCA) and joint-regressor features are
disabled until the packages are present.

To install them, open **Edit > Preferences > Add-ons > SMIL Model Importer**,
expand the add-on, and click **Install dependencies (scipy, scikit-learn)**.
This pip-installs them into Blender's bundled Python. **Restart Blender** once
it finishes. The panel shows a green check once both packages are importable.

## Usage

Open the 3D viewport sidebar (press **N**) and use the **SMIL** and
**Morphometry** tabs.

## Import options

- **Import Joint Limits** (default: on) — recreates a `.pkl`'s `joint_limits`
  as local-space **Limit Rotation** constraints (the exact inverse of the
  export remap), so the constraint panel, the overlay and a re-export match the
  file. Without it, an unchanged import → export opens every joint to ±180°
  (issue #116). **Generate SMIL model from unposed meshes** applies the same
  option to its base `.pkl`. Axes at the wide-open **Default Joint Limit
  Range** stay unticked. **Import Inference Animation** mutes these
  constraints on the rig so playback shows the predicted rotations unclamped;
  unmute them before exporting the model from that scene.
- **Shapekey names and slider ranges** (always on) — **Import SMIL Model**
  with a `.pkl` and no `.npz` restores the names and slider ranges of the
  shapekeys when the file has them (`shape_names`, `shape_slider_ranges`, see
  Export options). A `.pkl` without them imports with `Shape_<i>` names and
  sliders from -10 to 10.

## Export options

The export section of the **SMIL** panel exposes, among others:

- **Export Joint Limits** (default: on) — reads per-bone rotation limits and
  stores them in the exported `.pkl` under the `joint_limits` key
  (shape `(J, 3, 2)`, radians, model frame). For each bone the limits come
  from an enabled (non-muted), local-space **Limit Rotation** bone constraint
  if present, otherwise from the bone's IK rotation limits/locks. Bones whose
  Limit Rotation constraints are all muted or at influence 0 (e.g. after
  **Import Inference Animation**) fall back the same way, and the export shows
  a warning. See the
  [Joint Limits User Guide](../../docs/joint_limits_user_guide.md).
- **Shapekey names and slider ranges** (always on) — the export stores each
  shapekey's name and slider range in the `.pkl`: `shape_names` (one name per
  column of `shapedirs`) and `shape_slider_ranges` (shape `(K, 2)`, min and
  max). Importing that `.pkl` on its own gives the shapekeys back under these
  names and ranges: a model with one shapekey per registered mesh keeps the
  mesh labels and its 0 to 1 sliders, and a PCA model keeps `PC_<i>` and the
  slider ranges of its build (one standard deviation by default; Blender caps
  a range at ±10). What to know:
  - Blender clamps a weight to the slider range, as in the scene the model was
    built in. **Export mesh measurements** and **Export joint distances** set
    each shapekey to 1.0, so a PCA shapekey with a range below 1 is measured at
    the end of its range, not at weight 1 as after importing an older `.pkl`.
  - **Import Inference Animation** widens a slider when a predicted weight
    lies outside it (up to Blender's limit of ±10; weights beyond that are
    clamped). An export from that scene writes the ranges the sliders had
    before and shows a warning.
  - Predicted weights go to the shapekeys by position (weight *i* to the
    *i*-th shapekey after the basis), which is the order of the columns of
    `shapedirs`; names do not matter.
  - Older add-on versions import such a `.pkl` with `Shape_<i>` names and
    sliders from -10 to 10, and export the two keys unchanged. After adding,
    removing or reordering shapekeys in an older version, export the model
    again with this version before relying on the names.
- **Default Joint Limit Range** — half-range used for axes with no explicit
  limit; such axes export as `[-value, +value]`. Displayed in degrees (like
  the Limit Rotation constraint fields), stored/exported in radians. The
  default (180°) is effectively unconstrained, so the fitter's limit prior
  stays inactive until real limits are authored.

## Visualization

The **Visualization** box of the SMIL panel has a **Show Joint Limit
Overlay** toggle that draws a translucent wedge per constrained axis of each
bone's Limit Rotation constraint — a faithful preview of what will be
exported. Also available as a standalone script:
`3D_model_prep/joint_rot_limit_vis.py`.

## Recommended Blender version

Export `.pkl` files with **Blender 4.2 LTS**. Blender versions that bundle
numpy >= 2 (4.5+/5.x) write pickles that environments running numpy < 2 —
including the Holotype `pytorch3d` environment — cannot load
(`ModuleNotFoundError: No module named 'numpy._core...'`). Importing and
editing models works on any Blender >= 4.2.
