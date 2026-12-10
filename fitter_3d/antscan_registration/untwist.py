"""Lever UT (`--untwist`, untwist-0.2 of regpipe-2.1-exp, ported into regpipe-2.2-cand): a second unposed bundle next to
the run's own.

With the option the status step writes, IN ADDITION to every file it writes otherwise, OUT/export_untwist/
(README.txt, untwist_summary.json and) uc1_bundle.npz (+ .json) and uc1_bundle_model_grade.npz: the unposed bundle with
twist-free unposing. Off by default. Nothing else changes: classes, grade, status, morphometrics and OUT/export/ are
computed from the run's own UC1 bundle as before.

The rule (parts/uc1_unpose.py untwist_rotations): the bone's rotation relative to its parent is replaced by its swing
part about the bone's own rest axis (twist := 0); the leaf child turns with its parent. Covered: ti (basitarsus), ta
(tarsus rest, leaf pt), an_2 (funiculus, leaf an_3); the scape an_1 keeps UC1's rotation. Every decision of the bundle
(kept / gated / stuck / filled vertices and the fill source) is the run's own; population-filled parts come from
data/rest_population_untwist.json (the shipped reference rebuilt with the untwist unposing from the same 78 scans).
Why: for these thin round tubes the scan does not fix the spin about the bone axis and UC1's vertex fit is decided by
the tube's bend, so the sections end up turned by a different angle in every specimen and averaging them shrinks the
tubes. Cost: the rule lines up the sections, not the bends, so a mean mesh keeps less of the bends.
(regpipe-2.1-exp also had `--untwist-stage`, a stage file with swing-only ta; it was not recommended and is not ported.)
"""

import json
import os

import numpy as np

DIRNAME = "export_untwist"


def write_bundle_files(out, bundle, cls_b, labels):
    """the untwist bundle with the specimen class (as export/uc1_bundle.npz is written) and its model-grade subset"""
    d = os.path.join(out, DIRNAME)
    os.makedirs(d, exist_ok=True)
    np.savez_compressed(os.path.join(d, "uc1_bundle.npz"), **bundle, specimen_class=cls_b)
    mg = cls_b == "model_grade"
    mp = os.path.join(d, "uc1_bundle_model_grade.npz")
    if mg.any():
        sub = {
            k: (v[mg] if (isinstance(v, np.ndarray) and v.ndim > 0 and v.shape[0] == len(labels)) else v)
            for k, v in bundle.items()
        }
        np.savez_compressed(mp, **sub, specimen_class=cls_b[mg])
    elif os.path.isfile(mp):
        os.remove(mp)


README = """Export of {tree}, written by the option --untwist (lever UT) of the pipeline's run ({ver}); a candidate option,
regpipe-1.1 stays the reported method. Classes, status, morphometrics and ../export/ are this run's own; the option
changes none of them, only this folder is added.

The unposing (UC1) of the bone types ti (basitarsus), ta (tarsus rest) and an_2 (funiculus): their rotation relative
to the parent is the swing part about the bone's own rest axis (twist about the bone axis = 0); the leaf children pt
and an_3 follow their parent rigidly; the scape an_1 and every other bone keep UC1's rotation. Every decision is the
run's own: vertex_status, valid, measurable, filled, gated and stuck equal ../export/uc1_bundle.npz. Positions are the
untwist unposing's, population-filled parts from the untwist population reference (data/rest_population_untwist.json
of fitter_3d/antscan_registration). fallback, um_per_model_unit, roundtrip and the edge QA in uc1_bundle.json describe
this mesh. Cost: the sections of the covered tubes line up across specimens, their bends do not, so the mean mesh keeps
less of the bends (the mean tarsus loses most of its curl).
  uc1_bundle.npz (+ .json)        unposed rest meshes of all specimens (keys of ../export/uc1_bundle.npz plus
                                  untwist_version, untwist_bones); model units; the add-on reads verts and labels
  uc1_bundle_model_grade.npz      the model-grade specimens only (classes of this run = ../export/'s)
  untwist_summary.json            counts (bundle QA)
Blender add-on: as for ../export/ (Auto Clean-up Mesh OFF; NPZ Filepath = uc1_bundle_model_grade.npz of THIS folder).
"""


def write_readme(out, tree, ver):
    d = os.path.join(out, DIRNAME)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "README.txt"), "w") as f:
        f.write(README.format(tree=tree, ver=ver))


def summary(ver, ordered, DEC, qa, errors, **more):
    """the content of untwist_summary.json"""
    out = dict(
        version=ver,
        bundle=True,
        n_rows=len(ordered),
        classes={
            c: sum(1 for n in ordered if DEC[n]["specimen"]["specimen_class"] == c)
            for c in sorted({DEC[n]["specimen"]["specimen_class"] for n in ordered})
        },
        errors=errors,
        **more,
    )
    out["bundle_qa"] = {
        q["name"]: dict(
            n_fallback=q["n_fallback"],
            n_stuck=q["n_stuck"],
            n_stuck_untwist_unfixed=q.get("n_stuck_untwist_unfixed"),
            um_per_model_unit=q["um_per_model_unit"],
        )
        for q in qa
    }
    return out


def write_summary(out, info):
    d = os.path.join(out, DIRNAME)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "untwist_summary.json"), "w") as f:
        json.dump(info, f, indent=1, default=str)
