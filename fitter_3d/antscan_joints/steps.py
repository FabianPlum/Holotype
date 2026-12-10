"""Post-stage steps of the joint method for one specimen and one grid state, and the ensemble over the states (each call
in its own interpreter, started by run.py):

  python steps.py thin     NAME --sd SD --mesh M [--marker F]
        THIN (method/thin/thin.py run_extend): mesh-native extension of the leg / antenna polylines of every PATHS
        product + discovery of limbs no approach found. Reads SD/trunk, SD/paths_{A,B,C}; writes SD/thin/paths_{A,B,C},
        links SD/thin/trunk. An approach whose extension failed (or the whole step) falls back to the unchanged stage
        product (symlink), so a THIN failure never removes an approach.
  python steps.py folds    NAME --sd SD --src thin --dst final --mesh M [--grid frame|scan] [--marker F]
        FOLDS (method/folds/s7folds.py run): folded knees, farthest leg tip, distal extension from another approach,
        antennal elbow, on the assembled product in SD/<src> (trunk, limbs, proposals, paths_X); writes
        SD/<dst>/{limbs,proposals} and links SD/<dst>/trunk. On failure the <src> product is copied unchanged (flag
        s7_folds_failed). --grid frame (default, the shipped method; patched in memory, method files unchanged): FOLDS'
        local voxel boxes (s7geom.Box: knee and claw geodesics) are built axis-aligned in the specimen's TRUNK working
        frame (trunk.json frame, intrinsic to the shape) instead of the scan frame, whose axes depend on how the scan
        lies ('scan': the decisions of the knee / claw search change under a rigid rotation of the input).
        Lazy knee search (default; --no-lazy-knee = run it on every leg; same joints and polylines, faster): a leg's
        knee-search context (local grid + geodesics, ~20 s per leg) is built only when the round-6 femur placement is
        uncertain (s7folds.s6_fe_uncertain, unchanged); only the evidence record of non-applied knee candidates is
        missing then.
        --base-route (OFF by default; method/assemble/base_route.py): after FOLDS, the coxa bases of the written
        product are re-placed at the neck on the medial route tr -> mesosoma trunk path (front legs only where
        ALONG's co is grossly off; --base-route-opts '{"front": "gross|always|never", "mid_hind": "neck|never"}');
        the step record and the product carry a `base_route` block. Without the flag nothing changes.
  python steps.py ensemble --names a,b | --names-file F --work W --states s0,s1,s2,s3 --sub final --out OUT
        ENSEMBLE (method/ensemble/ensemble.py): the per-state products W/states/<k>/<sub> -> one product (state vote
        per limb, joint medoid over agreeing states, spread confidence) in OUT/{proposals,limbs}.
        Options (off by default = the shipped method):
          --trunk-midplane split|mesosoma   before the ensemble, the neck (b_t = b_h) and b_a_1 of every kept state
                    are projected onto the mirror plane of that state's mesosoma core when they lie off it, the states'
                    planes agree and (split, recommended) the states lie on both sides of the plane
                    (method/trunk/midplane.py project_states). The input state products are never written: the
                    ensemble uses the projected products in memory, and OUT/states_midplane/<k>/<sub>/proposals/<name>/
                    holds a copy of every state product of the specimen (projected ones with the plane and the original
                    positions in `trunk_midplane`, the others byte for byte): the registration reads it
                    (--joint-states OUT/states_midplane; its intake check of the picked positions then holds). A copy
                    whose real path is not under the real path of OUT, or lies in an input state folder, is refused
                    (the specimen fails). The ensemble product records the pass in ensemble.trunk_midplane.
          --trunk-pool-neck   a neck placed two against two by ONE TRUNK rule along one narrow tube of the trunk
                    path is pooled at the median arc (ensemble.POOL_NECK, pool_trunk); the pooled joints are marked
                    joint_detail.<j>.ens.pooled.
        The product records the options in `ensemble_options` (only when one is set; run.py runs an ensemble made with
        other options again). Every run first removes the specimen's copies of an earlier run (OUT/states_midplane),
        and a state product rewritten in place by trunk-midplane-1.0 (the code before this change) is restored in
        memory, so a run without the options reproduces the shipped ensemble.
Nothing here reads annotations or specimen names other than as file keys.
"""

import argparse
import json
import os
import shutil
import sys
import time
import traceback

try:  # imported as fitter_3d.antscan_joints.steps (run.py) or run as a script next to stage.py
    from .stage import setup_env
except ImportError:
    from stage import setup_env

HERE = os.path.dirname(os.path.abspath(__file__))
V = os.path.join(HERE, "method")


def _link(src, dst):
    """dst becomes a relative symlink to src, so that the output folder can be moved (an existing link or folder at dst
    is removed first; a link is never followed)."""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.lexists(dst):
        if os.path.islink(dst):
            os.remove(dst)
        else:
            shutil.rmtree(dst)
    os.symlink(os.path.relpath(os.path.realpath(src), os.path.realpath(os.path.dirname(dst))), dst)


def _ok(f):
    """True when the json file f exists and has status 'ok'."""
    try:
        return json.load(open(f)).get("status") == "ok"
    except Exception:
        return False


def thin_step(name, sd, mesh):
    out = os.path.join(sd, "thin")
    rec = {"step": "thin", "name": name, "status": "ok", "error": None, "fallback": []}
    t0 = time.time()
    try:
        sys.path.insert(0, os.path.join(V, "thin"))
        import thin

        s = thin.run_extend(name, sd, mesh, out)
        rec["summary"] = {
            a: {k: v for k, v in (x or {}).items() if k in ("extended", "restatus", "error", "s6_status")}
            for a, x in (s.get("approaches") or {}).items()
        }
        rec["discovery"] = {
            k: v
            for k, v in (s.get("discovery") or {}).items()
            if k in ("missing_before", "named", "inserted_into", "error")
        }
    except Exception as e:
        rec.update(status="failed", error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-2000:])
    # fallbacks: the trunk link, and every approach whose stage product is ok but whose extension is not
    if not os.path.lexists(os.path.join(out, "trunk", name)):
        _link(os.path.join(sd, "trunk", name), os.path.join(out, "trunk", name))
    for a in "ABC":
        src = os.path.join(sd, f"paths_{a}", name)
        dst = os.path.join(out, f"paths_{a}", name)
        if _ok(os.path.join(src, "stage_done.json")) and not _ok(os.path.join(dst, "stage_done.json")):
            _link(src, dst)
            rec["fallback"].append(a)
        elif not os.path.lexists(dst) and os.path.lexists(src):
            _link(src, dst)
    rec["seconds"] = round(time.time() - t0, 2)
    return rec


def frame_box(G, R, o):
    """s7geom.Box built in the frame x_f = R (x - o): the box is axis-aligned in that frame; ijk() / xyz() take and
    return scan coordinates, so every caller is unchanged."""
    import numpy as np

    R, o = np.asarray(R, float), np.asarray(o, float)

    class FrameBox(G.Box):
        frame = {"rotation_scan_to_frame": R.tolist(), "origin_scan": o.tolist()}

        def __init__(self, tri, pts, margin, pitch, max_vox=60e6):
            super().__init__((np.asarray(tri, float) - o) @ R.T, (np.atleast_2d(pts) - o) @ R.T, margin, pitch, max_vox)

        def ijk(self, P):
            return super().ijk((np.atleast_2d(P) - o) @ R.T)

        def xyz(self, ijk):
            return super().xyz(ijk) @ R + o

    return FrameBox


def lazy_knees(F):
    """Patch s7folds (module F) so that a leg's knee-search context is only built when the round-6 femur is uncertain."""
    Orig, orig_fc = F.LegContext, F.fold_correction

    class LazyLegContext:
        def __init__(self, ch, *args, **kw):
            self.ch = ch
            self._a, self._kw, self._real = (ch,) + args, kw, None

        def __getattr__(self, k):  # only for attributes not set above: build the real context on first use
            if k.startswith("__"):
                raise AttributeError(k)
            if self.__dict__.get("_real") is None:
                self.__dict__["_real"] = Orig(*self.__dict__["_a"], **self.__dict__["_kw"])
            return getattr(self.__dict__["_real"], k)

    def fold_correction(ctx, prop, cfg=F.FOLD):
        unc, _ = F.s6_fe_uncertain(prop, ctx.ch, cfg)
        if not unc:
            return None
        return orig_fc(ctx, prop, cfg)

    F.LegContext, F.fold_correction = LazyLegContext, fold_correction


def folds_step(name, sd, src, dst, mesh, grid="frame", lazy=True, base_route=None):
    """base_route: None (the shipped method) or a BASE-ROUTE options dict (method/assemble/base_route.py)."""
    s, d = os.path.join(sd, src), os.path.join(sd, dst)
    rec = {"step": f"folds:{src}->{dst}", "name": name, "status": "ok", "error": None, "grid": grid, "lazy_knee": lazy}
    t0 = time.time()
    try:
        sys.path.insert(0, os.path.join(V, "folds"))
        if grid == "frame":
            import s7geom

            fr = json.load(open(os.path.join(s, "trunk", name, "trunk.json")))["frame"]
            s7geom.Box = frame_box(s7geom, fr["rotation_scan_to_canonical"], fr["origin_scan"])
        import s7folds

        if lazy:
            lazy_knees(s7folds)
        r = s7folds.run(name, s, mesh, d, loso=False)
        if grid == "frame":
            f = os.path.join(d, "proposals", name, f"{name}_joints.json")
            P = json.load(open(f))
            P.setdefault("s7", {})["folds_grid"] = "TRUNK working frame"
            P["method"] = P.get("method", "") + " [FOLDS local grids in the TRUNK working frame]"
            json.dump(P, open(f, "w"), indent=1, default=float)
        rec["changes"] = {
            k: v.get("corrected")
            for k, v in (r.get("changes") or {}).items()
            if isinstance(v, dict) and v.get("corrected")
        }
        rec["errors"] = (r.get("changes") or {}).get("errors")
    except Exception as e:
        rec.update(status="failed", error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-2000:])
        for sub in ("limbs", "proposals"):
            a, b = os.path.join(s, sub, name), os.path.join(d, sub, name)
            if os.path.isdir(a):
                if os.path.lexists(b):
                    shutil.rmtree(b)
                shutil.copytree(a, b)
        f = os.path.join(d, "proposals", name, f"{name}_joints.json")
        if os.path.isfile(f):
            P = json.load(open(f))
            if P.get("status") == "ok":
                P.setdefault("completeness", {}).setdefault("flags", []).append(
                    f"s7_folds_failed({rec['error'][:200]})"
                )
                json.dump(P, open(f, "w"), indent=1, default=float)
    _link(os.path.join(s, "trunk", name), os.path.join(d, "trunk", name))
    if base_route is not None:
        base_route_step(name, s, d, base_route, rec)
    rec["seconds"] = round(time.time() - t0, 2)
    return rec


def base_route_step(name, s, d, options, rec):
    """BASE-ROUTE on the product the folds step wrote (d/proposals); trunk grid from s/trunk, limbs from d/limbs. A
    failure leaves the product as FOLDS wrote it (flag base_route_failed) and does not fail the step."""
    f = os.path.join(d, "proposals", name, f"{name}_joints.json")
    try:
        sys.path.insert(0, os.path.join(V, "assemble"))
        import base_route

        if not os.path.isfile(f):
            raise FileNotFoundError(f)
        rep = base_route.apply_file(f, os.path.join(s, "trunk"), os.path.join(d, "limbs"), name, options)
        rec["base_route"] = {"status": "ok", "report": rep}
    except Exception as e:
        rec["base_route"] = {
            "status": "failed",
            "error": f"{type(e).__name__}: {e}",
            "trace": traceback.format_exc()[-2000:],
        }
        if os.path.isfile(f):
            P = json.load(open(f))
            if P.get("status") == "ok":
                P.setdefault("completeness", {}).setdefault("flags", []).append(
                    f"base_route_failed({rec['base_route']['error'][:200]})"
                )
                P["base_route"] = {"failed": rec["base_route"]["error"][:200], "options": options}
                json.dump(P, open(f, "w"), indent=1, default=float)


# OUT/<MIDPLANE_DIR>: the per-state copies of the midplane pass (the registration's --joint-states)
MIDPLANE_DIR = "states_midplane"


def ensemble_options(midplane="off", pool_neck=False):
    """{option: value} of the ensemble options that are set ({} = the shipped method)"""
    o = {}
    if midplane and midplane != "off":
        o["trunk_midplane"] = midplane
    if pool_neck:
        o["trunk_pool_neck"] = True
    return o


def ensemble_step(names, work, states, sub, out, midplane="off", pool_neck=False):
    sys.path.insert(0, os.path.join(V, "ensemble"))
    import ensemble as EN

    st = [(k, os.path.normpath(os.path.join(work, "states", k, sub))) for k in states]
    opts = ensemble_options(midplane, pool_neck)
    res = []
    for n in names:
        t0 = time.time()
        try:
            mrec = None
            if os.path.isdir(os.path.join(out, MIDPLANE_DIR)):  # no copies of an earlier run are left behind
                _midplane().clear_copies(n, st, os.path.join(out, MIDPLANE_DIR), out)
            if opts.get("trunk_midplane"):
                mrec, prods = midplane_pass(EN, n, st, midplane, out)
            else:
                prods = restored_in_memory(n, st)
            o, lj, arr = EN.ensemble(n, st, s3_dir=None, pool=EN.POOL_NECK if pool_neck else None, prods=prods or None)
            if mrec is not None and isinstance(o.get("ensemble"), dict):
                o["ensemble"]["trunk_midplane"] = mrec
        except Exception as e:
            o, lj, arr = (
                {
                    "name": n,
                    "status": "failed",
                    "error": f"{type(e).__name__}: {e}",
                    "trace": traceback.format_exc(),
                    "joints_scan": {},
                },
                None,
                None,
            )
        if opts:
            o["ensemble_options"] = opts
        EN.write(out, n, o, lj, arr)
        res.append(
            {"name": n, "status": o.get("status"), "error": o.get("error"), "seconds": round(time.time() - t0, 2)}
        )
    return res


def _midplane():
    sys.path.insert(0, os.path.join(V, "trunk"))
    import midplane as MPL

    return MPL


def restored_in_memory(name, st):
    """{state: product} of the state products that an in-place pass of trunk-midplane-1.0 (the code before the
    per-state copies) rewrote, restored in memory (the files stay as they are); {} otherwise (every product written
    since: the inputs are never rewritten)"""
    out = {}
    for k, d in st:
        try:
            P = json.load(open(os.path.join(d, "proposals", name, f"{name}_joints.json")))
        except (OSError, ValueError):
            continue
        if isinstance(P, dict) and P.get("trunk_midplane"):
            _midplane().restore(P)
            out[k] = P
    return out


def midplane_pass(EN, name, st, mode, out):
    """--trunk-midplane: the projection pass over the kept states (method/trunk/midplane.py) before the ensemble, and
    the per-state copies in OUT/states_midplane. Returns (record, {state: projected product}). A failure of the pass
    leaves the products as they are (and says why in the record); a refused copy target fails the specimen."""
    MPL = _midplane()
    if mode not in MPL.MODES:
        raise ValueError(f"--trunk-midplane {mode!r}: one of {MPL.MODES}")
    try:
        rec, prods = MPL.project_states(name, st, EN.kept_states(name, st), mode=mode)
    except Exception as e:
        rec = {
            "version": MPL.VERSION,
            "moved_any": False,
            "error": f"{type(e).__name__}: {e}",
            "trace": traceback.format_exc()[-1500:],
        }
        prods = restored_in_memory(name, st)
    rec["copies"] = MIDPLANE_DIR
    MPL.write_copies(name, st, prods, os.path.join(out, MIDPLANE_DIR), out)
    return rec, prods


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["thin", "folds", "ensemble"])
    ap.add_argument("name", nargs="?")
    ap.add_argument("--sd")
    ap.add_argument("--mesh")
    ap.add_argument("--src", default="thin")
    ap.add_argument("--dst", default="final")
    ap.add_argument("--names-file")
    ap.add_argument("--names")
    ap.add_argument("--work")
    ap.add_argument("--states", default="s0,s1,s2,s3")
    ap.add_argument("--sub", default="final")
    ap.add_argument("--out")
    ap.add_argument("--marker", default=None, help="write the step record here (json)")
    ap.add_argument("--grid", default="frame", choices=["scan", "frame"], help="FOLDS local grid frame (see docstring)")
    ap.add_argument(
        "--no-lazy-knee",
        dest="lazy_knee",
        action="store_false",
        help="run the knee search on every leg (default: lazy, skipped where the round-6 femur is certain)",
    )
    ap.add_argument(
        "--trunk-midplane", default="off", choices=["off", "split", "mesosoma"], help="ensemble option (see above)"
    )
    ap.add_argument("--trunk-pool-neck", action="store_true", help="ensemble option (see above)")
    ap.add_argument(
        "--base-route",
        action="store_true",
        help="folds: re-place the coxa bases at the neck of the medial route tr -> mesosoma (BASE-ROUTE; default off)",
    )
    ap.add_argument(
        "--base-route-opts", default=None, help='folds: BASE-ROUTE options (JSON), e.g. \'{"front": "gross"}\''
    )
    a = ap.parse_args()
    setup_env()
    if a.step == "ensemble":
        names = a.names.split(",") if a.names else [x.strip() for x in open(a.names_file) if x.strip()]
        res = ensemble_step(names, a.work, a.states.split(","), a.sub, a.out, a.trunk_midplane, a.trunk_pool_neck)
        nf = sum(1 for r in res if r["status"] != "ok")
        print(f"ensemble {a.states} sub={a.sub}: {len(names)} specimens, {nf} failed -> {a.out}", flush=True)
        if a.marker:
            json.dump(res, open(a.marker, "w"), indent=1)
        sys.exit(0)
    if a.step == "thin":
        rec = thin_step(a.name, a.sd, a.mesh)
    else:
        br = None
        if a.base_route:
            sys.path.insert(0, os.path.join(V, "assemble"))
            import base_route

            try:
                br = base_route.check_options(json.loads(a.base_route_opts) if a.base_route_opts else {})
            except ValueError as e:
                ap.error(str(e))
        elif a.base_route_opts:
            ap.error("--base-route-opts needs --base-route")
        rec = folds_step(a.name, a.sd, a.src, a.dst, a.mesh, a.grid, a.lazy_knee, br)
    if a.marker:
        os.makedirs(os.path.dirname(a.marker), exist_ok=True)
        json.dump(rec, open(a.marker, "w"), indent=1, default=str)
    print(json.dumps({k: rec.get(k) for k in ("step", "name", "status", "error", "seconds")}), flush=True)
    sys.exit(0 if rec["status"] == "ok" else 3)


if __name__ == "__main__":
    main()
