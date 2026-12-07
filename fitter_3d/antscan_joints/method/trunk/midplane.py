"""TRUNK MIDPLANE (option of the joint method, off by default; steps.py ensemble --trunk-midplane mesosoma): the neck and
the propodeum-petiole joint of every kept grid state are projected onto the mirror plane of the specimen's mesosoma,
estimated from the scan itself in each state, before the ensemble combines the states.

Why. TRUNK places its articulations ON the medial trunk path (trunk.point_at at the constriction's arc); the path
follows the largest inscribed radius (cost 1 / D^2). Where the cross-section of an articulation has its largest
inscribed radius off the midline (a hollow contact ring between two touching shells, or a contact plate thinner on
the midline than at its sides) the path runs through one side wall and the joint lands 1.3-3.4 % BL to the side. On a
mirror-symmetric body the side is a sub-voxel tie, so the grid states split two against two (the ensemble's spread
confidence collapses; a trunk joint has no recovery) or agree on one side (the joint is used laterally, silently).
An articulation of the body axis lies on the mirror plane of a bilateral body whatever its cross-section looks like.

Plane, per kept state (from that state's TRUNK product only; nothing reads the scan frame, names, truth or limbs).
  points     the outer-surface voxels of TRUNK's ball-opened trunk core (trunk.npz tpart; a core voxel with a
             6-neighbour outside the core) of the MESOSOMA only (tpart == 1): the rigid part both projected joints
             articulate with. Legs and antennae are not in the opened core; a bent gaster, a turned head or a curled
             body therefore do not enter the fit (a whole-core plane is biased on real scans with a bent gaster).
             At most MAX_PTS points (fixed-seed subsample).
  fit        plane n . x = d around TRUNK's own left-right axis n0 (trunk.json anatomical_frame_final row 1):
             n = normalise(n0 + a u + b v), d = n . centroid + c; objective = mean of the smallest TRIM share of the
             distances from the mirrored points to the point set (trimmed: asymmetric legs stumps, damage); Nelder-Mead
             from (0, 0, 0), restarted once.
  guards     residual (the objective) <= RES_MAX_PCT of BL; normal within ANGLE_MAX_DEG of n0; >= MIN_POINTS points.
Uncertainty. The four grid states are four independent voxelisations of the same scan, so their planes evaluated at
  the joint give the plane's uncertainty there: agreement = max - min of the kept states' signed plane offsets at the
  raw medoid joint (% BL). Reported per joint with each state's residual and angle.
Projection, per joint group (neck = b_t = b_h; b_a_1), over the kept states that place it:
  - every such state needs a plane that passed its guards, at least 2 states, and agreement <= AGREE_MAX_PCT;
    otherwise nothing of this group moves (`why` says which condition failed);
  - mode 'split' (recommended) also needs a TWO-SIDED SPLIT: at least one state's joint >= MIN_OFF_PCT on one side of
    its plane and one >= MIN_OFF_PCT on the other side. The side of a path through one wall of a mirror-symmetric
    contact is a sub-voxel tie, so the four voxelisations (sign states) land on both sides (all 12 lateral trunk joints
    of the development shell meshes); a joint that all states place on the SAME side follows a real asymmetry of the
    local anatomy (a turned or flexed head, a bent petiole of a real scan; the AntScan annotators place it there too)
    and is left alone. Mode 'mesosoma' (VERIFY-TRUNK-MIDLINE's rule) omits this condition;
  - then a state's joint with MIN_OFF_PCT <= |offset to its own plane| <= CAP_PCT (% BL) is moved onto the plane
    (x' = x - offset n), its joints_canonical recomputed with the product's frame; others stay.
  b_a_2 / b_a_3 are not projected (a laterally bent waist of a real specimen puts them off the mesosoma's plane).
Every other value of the products (confidences, BL, frame, limbs) stays. The input state products are NEVER written
(REVIEW-TB B1): the pass returns the projected products in memory (the ensemble uses them) and write_copies() writes the
per-state copies the registration reads (--joint-states) into a folder of the run's own output: every state product of
the specimen, the projected ones with the plane and the original positions (`trunk_midplane`), the others byte for byte.
A target whose real path is not under the run's output, or lies in an input state folder, is refused. A state product
that an in-place pass of trunk-midplane-1.0 (before B1) rewrote is restored in memory first. Constants: RES_MAX_PCT, ANGLE_MAX_DEG, CAP_PCT from DIAG-TRUNK-MIDLINE (set on the
artist-made development set; see that report); MIN_OFF_PCT 0.5 and AGREE_MAX_PCT 0.35 from
VERIFY-TRUNK-MIDLINE (the dead band at the size of the per-state plane noise; the agreement guard refuses the AntScan
stand-ins whose state planes disagree, 0.38-0.74 % BL, where a 0.5 % band would move correct joints). All in % of BL.
"""

import json
import os
import shutil

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import minimize
from scipy.spatial import cKDTree

VERSION = "trunk-midplane-1.1 (BUILD-TRUNK 2026-11-18; inputs never written: INTEG-2 2026-11-30)"
MODES = ("off", "split", "mesosoma")  # split (recommended): + the two-sided split condition; mesosoma: without it
PARTS = (1,)  # tpart code of the mesosoma
JOINT_GROUPS = (("neck", ("b_t", "b_h")), ("b_a_1", ("b_a_1",)))
TRIM = 0.8
MAX_PTS = 40000
MIN_POINTS = 200
RES_MAX_PCT = 0.6  # % BL: trimmed mean mirror distance of the mesosoma core surface
ANGLE_MAX_DEG = 25.0  # deg between the fitted normal and TRUNK's left-right axis
CAP_PCT = 5.0  # % BL: a joint farther from its plane is not moved
MIN_OFF_PCT = 0.5  # % BL: dead band, a joint closer to its plane is not moved
AGREE_MAX_PCT = 0.35  # % BL: largest spread of the kept states' plane offsets at the joint


def core_surface_points(z, parts=PARTS, max_pts=MAX_PTS, seed=0):
    """Scan coordinates of the outer-surface voxels of the opened trunk core restricted to `parts` (trunk.npz z)."""
    tp = z["tpart"]
    core = tp >= 0
    er = ndi.binary_erosion(core, structure=ndi.generate_binary_structure(3, 1), border_value=0)
    ijk = np.argwhere(core & ~er & np.isin(tp, parts))
    if len(ijk) > max_pts:
        ijk = ijk[np.random.default_rng(seed).choice(len(ijk), max_pts, replace=False)]
    Xf = np.asarray(z["lo"], float) + ijk * float(z["pitch"])
    return Xf @ np.asarray(z["R"], float) + np.asarray(z["origin"], float)


def _basis(n0):
    n0 = np.asarray(n0, float) / np.linalg.norm(n0)
    t = np.array([1.0, 0.0, 0.0]) if abs(n0[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
    u = t - (t @ n0) * n0
    u /= np.linalg.norm(u)
    return n0, u, np.cross(n0, u)


def reflection_fit(P, n0, trim=TRIM):
    """Trimmed reflection plane of the point set P near the normal n0. Returns (n, d, residual, angle_deg)."""
    P = np.asarray(P, float)
    n0, u, v = _basis(n0)
    c0 = P.mean(0)
    sc = float(np.sqrt(((P - c0) ** 2).sum(1).mean()))
    tree = cKDTree(P)
    k = max(10, int(trim * len(P)))

    def plane(p):
        n = n0 + p[0] * u + p[1] * v
        n /= np.linalg.norm(n)
        return n, float(c0 @ n + p[2] * sc)

    def f(p):
        n, d = plane(p)
        dist, _ = tree.query(P - 2.0 * ((P @ n) - d)[:, None] * n, k=1, workers=2)
        return float(np.partition(dist, k - 1)[:k].mean())

    x0, best = np.zeros(3), None
    for _ in range(2):
        simplex = np.array([x0, x0 + [0.05, 0, 0], x0 + [0, 0.05, 0], x0 + [0, 0, 0.05]])
        r = minimize(
            f, x0, method="Nelder-Mead", options=dict(xatol=1e-5, fatol=1e-3, maxiter=600, initial_simplex=simplex)
        )
        if best is None or r.fun < best.fun:
            best = r
        x0 = best.x
    n, d = plane(best.x)
    ang = float(np.degrees(np.arccos(np.clip(abs(n @ n0), -1, 1))))
    return n, d, float(best.fun), ang


def state_plane(trunk_dir, BL):
    """Mirror plane of one state's mesosoma core (trunk_dir = <state>/trunk/<name>). Returns a dict: ok, why,
    normal_scan, offset_um, residual_pct_bl, angle_to_trunk_axis_deg, n_points."""
    out = {"ok": False}
    try:
        t = json.load(open(os.path.join(trunk_dir, "trunk.json")))
        z = np.load(os.path.join(trunk_dir, "trunk.npz"))
        n0 = np.asarray((t.get("anatomical_frame_final") or t["frame"])["rotation_scan_to_canonical"], float)[1]
        X = core_surface_points(z)
    except Exception as e:  # a missing / unreadable TRUNK product: no plane
        out["why"] = f"no TRUNK core ({type(e).__name__}: {e})"
        return out
    out["n_points"] = int(len(X))
    if len(X) < MIN_POINTS or not BL > 0:
        out["why"] = f"too few mesosoma core surface points ({len(X)})"
        return out
    n, d, res, ang = reflection_fit(X, n0)
    out.update(
        normal_scan=n.tolist(),
        offset_um=float(d),
        residual_pct_bl=round(100.0 * res / BL, 4),
        angle_to_trunk_axis_deg=round(ang, 3),
    )
    if 100.0 * res / BL > RES_MAX_PCT:
        out["why"] = f"plane residual {100.0 * res / BL:.2f} % BL > {RES_MAX_PCT}"
    elif ang > ANGLE_MAX_DEG:
        out["why"] = f"plane normal {ang:.1f} deg from TRUNK's left-right axis > {ANGLE_MAX_DEG}"
    else:
        out["ok"] = True
    return out


def restore(P):
    """Undo the projection recorded in a product dict (`trunk_midplane`; the dict is changed, no file). Returns True
    when something was restored."""
    rec = P.pop("trunk_midplane", None)
    if not rec:
        return False
    for j, m in (rec.get("moved") or {}).items():
        P["joints_scan"][j] = m["from"]
        if "from_canonical" in m and isinstance(P.get("joints_canonical"), dict):
            P["joints_canonical"][j] = m["from_canonical"]
    return True


def _medoid(X):
    D = np.linalg.norm(X[:, None] - X[None], axis=2)
    return int(np.argmin(D.sum(1)))


def project_states(name, states, keep, mode="split", min_off=MIN_OFF_PCT, agree_max=AGREE_MAX_PCT, cap=CAP_PCT):
    """The pass over the kept states of one specimen. states: [(key, state_dir)] with state_dir/proposals/<name>/
    <name>_joints.json and state_dir/trunk/<name>/trunk.{json,npz} (the ensemble's per-state folders); keep: the keys
    the ensemble keeps (ensemble.kept_states); mode: 'split' (recommended) or 'mesosoma' (see MODES). Writes nothing.
    Returns (specimen record, {key: product} of the states whose product differs from its file: a joint moved, or an
    in-place pass of trunk-midplane-1.0 was undone)."""
    if mode not in MODES[1:]:
        raise ValueError(f"midplane mode {mode!r}: one of {MODES[1:]}")
    require_split = mode == "split"
    dirs = dict(states)
    rec = {
        "version": VERSION,
        "params": {
            "mode": mode,
            "parts": "mesosoma",
            "min_off_pct_bl": min_off,
            "cap_pct_bl": cap,
            "agree_max_pct_bl": agree_max,
            "res_max_pct_bl": RES_MAX_PCT,
            "angle_max_deg": ANGLE_MAX_DEG,
        },
        "kept": list(keep),
        "planes": {},
        "joints": {},
        "moved_any": False,
    }
    P, dirty = {}, set()
    for k, d in states:
        f = os.path.join(d, "proposals", name, f"{name}_joints.json")
        if not os.path.isfile(f):
            continue
        Q = json.load(open(f))
        if restore(Q):  # rewritten in place by trunk-midplane-1.0 (before B1): undone in memory
            dirty.add(k)
        P[k] = Q
    pl = {}
    for k in keep:
        if k not in P or P[k].get("status") != "ok":
            rec["planes"][k] = {"ok": False, "why": "no state product"}
            continue
        BL = float(P[k].get("body_length_um") or 0.0)
        r = state_plane(os.path.join(dirs[k], "trunk", name), BL)
        rec["planes"][k] = r
        if r["ok"]:
            pl[k] = (np.asarray(r["normal_scan"], float), float(r["offset_um"]), BL)
    BLs = [float(P[k]["body_length_um"]) for k in keep if k in P and P[k].get("status") == "ok"]
    BLm = float(np.median(BLs)) if BLs else 0.0
    moved = {k: {} for k in P}
    for grp, js in JOINT_GROUPS:
        ks = [k for k in keep if k in P and (P[k].get("joints_scan") or {}).get(js[0]) is not None]
        jr = {"states": ks, "moved": {}}
        rec["joints"][grp] = jr
        if len(ks) < 2:
            jr["why"] = f"placed in {len(ks)} kept state(s): no plane agreement"
            continue
        bad = [k for k in ks if k not in pl]
        if bad:
            jr["why"] = "no valid plane in state(s) " + ",".join(bad)
            continue
        X = np.array([P[k]["joints_scan"][js[0]] for k in ks], float)
        m = _medoid(X)
        ref = pl[ks[0]][0]
        at = np.array([(X[m] @ pl[k][0] - pl[k][1]) * np.sign(pl[k][0] @ ref) for k in ks]) * 100.0 / BLm
        jr["plane_offsets_at_medoid_pct_bl"] = [round(float(x), 3) for x in at]
        jr["agreement_pct_bl"] = round(float(at.max() - at.min()), 3)
        # each state's joint against its own plane, signed on the common side of the first state's normal
        o = {
            k: float(X[i] @ pl[k][0] - pl[k][1]) * 100.0 / pl[k][2] * float(np.sign(pl[k][0] @ ref))
            for i, k in enumerate(ks)
        }
        jr["offsets_pct_bl"] = {k: round(v, 3) for k, v in o.items()}
        if at.max() - at.min() > agree_max:
            jr["why"] = f"state planes disagree at the joint by {at.max() - at.min():.2f} % BL > {agree_max}"
            continue
        if require_split and not (max(o.values()) >= min_off and min(o.values()) <= -min_off):
            jr["why"] = (
                f"no two-sided split: the states lie on one side of the plane ({min(o.values()):+.2f}..{max(o.values()):+.2f} % BL)"
            )
            continue
        for k in ks:
            n, d, BL = pl[k]
            for j in js:
                x = P[k]["joints_scan"].get(j)
                if x is None:
                    continue
                x = np.asarray(x, float)
                off = float(x @ n - d)
                a = abs(off) * 100.0 / BL
                if not (min_off <= a <= cap):
                    continue
                xp = x - off * n
                mv = {"offset_um": round(off, 3), "offset_pct_bl": round(100.0 * off / BL, 3), "from": x.tolist()}
                jc = P[k].get("joints_canonical")
                if isinstance(jc, dict) and jc.get(j) is not None:
                    mv["from_canonical"] = jc[j]
                    Rf = np.asarray(P[k]["frame"]["rotation"], float)
                    of = np.asarray(P[k]["frame"]["origin_scan"], float)
                    jc[j] = (Rf @ (xp - of)).tolist()
                P[k]["joints_scan"][j] = xp.tolist()
                moved[k][j] = mv
                jr["moved"].setdefault(k, []).append(j)
    for k in P:
        if moved[k]:
            r = rec["planes"][k]
            P[k]["trunk_midplane"] = {
                "version": VERSION,
                "plane_normal_scan": r["normal_scan"],
                "plane_offset_um": r["offset_um"],
                "residual_pct_bl": r["residual_pct_bl"],
                "angle_to_trunk_axis_deg": r["angle_to_trunk_axis_deg"],
                "moved": moved[k],
            }
            dirty.add(k)
            rec["moved_any"] = True
    rec["changed_states"] = sorted(dirty)
    return rec, {k: P[k] for k in sorted(dirty)}


# ------------------------------------------------------------------------------------------------ per-state copies
def _under(p, root):
    return p == root or p.startswith(root.rstrip(os.sep) + os.sep)


def _target(out_dir, k, d, name):
    return os.path.join(out_dir, k, os.path.basename(os.path.normpath(d)), "proposals", name)


def _input_roots(states, name):
    """real paths of the input state folders: each given folder and the folder its product of `name` really lies in
    (per-specimen links, e.g. reg_run2_k4/inputs -> run2_round7K4)"""
    out = set()
    for _, d in states:
        out.add(os.path.realpath(d))
        p = os.path.realpath(os.path.join(d, "proposals", name))
        out.add(os.path.dirname(os.path.dirname(p)))
    return out


def _check_target(t, root, states, name):
    """RuntimeError unless the real path of t (links resolved on the whole way) lies under the real path of root and
    in no input state folder"""
    rt, rr = os.path.realpath(t), os.path.realpath(root)
    if not _under(rt, rr):
        raise RuntimeError(f"midplane copies: {t} resolves to {rt}, outside the run's output {rr}: refused")
    for d in _input_roots(states, name):
        if _under(rt, d):
            raise RuntimeError(f"midplane copies: {t} resolves into the input state folder {d}: refused")


def clear_copies(name, states, out_dir, root):
    """remove the per-state copies of `name` under out_dir (an earlier run's; a link is removed, never followed)"""
    for k, d in states:
        t = _target(out_dir, k, d, name)
        if not os.path.lexists(t):
            continue
        _check_target(os.path.dirname(t), root, states, name)
        if os.path.islink(t) or os.path.isfile(t):
            os.remove(t)
        else:
            shutil.rmtree(t)


def write_copies(name, states, products, out_dir, root):
    """The per-state copies the registration reads (--joint-states out_dir): out_dir/<k>/<sub>/proposals/<name>/
    <name>_joints.json (sub = the state folder's name, 'final') for every state of `states` that has a product: the
    product of `products` where there is one (projected), else a byte copy of the input file. Every target is checked
    before anything is written (_check_target: under the real path of root, the run's output, and in no input state
    folder). Returns the number of files written."""
    plan = []
    for k, d in states:
        f = os.path.join(d, "proposals", name, f"{name}_joints.json")
        if not os.path.isfile(f):
            continue
        t = os.path.join(_target(out_dir, k, d, name), f"{name}_joints.json")
        _check_target(t, root, states, name)
        if os.path.realpath(t) == os.path.realpath(f):
            raise RuntimeError(f"midplane copies: {t} is the input product itself: refused")
        plan.append((k, f, t))
    for k, f, t in plan:
        os.makedirs(os.path.dirname(t), exist_ok=True)
        _check_target(os.path.dirname(t), root, states, name)
        tmp = f"{t}.tmp{os.getpid()}"
        if k in products:
            with open(tmp, "w") as fh:
                json.dump(products[k], fh, indent=1, default=float)
        else:
            shutil.copyfile(f, tmp)
        os.replace(tmp, t)
    return len(plan)
