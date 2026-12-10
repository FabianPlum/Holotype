"""Head-end check for a doubted head end (lever G_headend; OFF by default: `--headend-check`). notes/DESIGN.md.

The problem. The joint method decides which end of the trunk is the head from the trunk's radius profile (thin stretch,
end length, gap to the leg-bearing bulb) and the thin volume attached at each end (TRUNK `decide_head`); when these cues
disagree it flags the head end (`head_end_low_confidence`, ...) and regpipe-1.1 makes the specimen `do_not_use` unless
both antennae are measurable on the scan at the registered head end.

The check asks two independent questions; `right` needs BOTH to say right, `wrong` both to say wrong, else
`undecidable` (= regpipe-1.1's outcome):
  1 leg cue      femur + tibia of the legs the product names hind over those it names fore (usable joints only):
                 ants' hind legs are the longer ones, a reversed head end inverts the names (leg_cue, LEG_TAU).
  2 registration the template registered twice by the pipeline's first registration (GEOM, same options) from the
                 SAME product read two ways, keep = as given, swap = read from the other end as the joint method's
                 TRUNK builds a head-end error (probed on its code, FACTS F6): frame turned 180 deg about the dorsal
                 axis, head front <-> gaster tip, neck <-> propodeum-petiole constriction (b_a_1), the other waist joints
                 behind the new b_a_1 at TRUNK's fallback proportions, legs renamed fore <-> hind and left <-> right.
                 Neither reading uses the product's antennae or mandibles (the antenna cue made / confirms the doubt);
                 the head bone is held in both by the template's antennal sockets on the reading's own head axis
                 (FACTS F8), taken off completeness.missing_joints so that GEOM uses them (FACTS F13). Five
                 truth-free fit measures (unexplained scan, head appendages off the scan, trunk off the scan, GEOM's
                 fit measure, the non-skinned deformation) must ALL favour the same reading.
The leg cue is mandatory: the registration alone never rescues (it is weakest for large heads and short waists, the
doubt's own cues; review R11), and LEG_TAU is never set below LEG_TAU_MIN.
Only `right` changes a class: a doubtful specimen judged right is no longer `do_not_use` for the head-end doubt (it can
still be for another reason; never model grade, grade.py M9). `wrong` keeps `do_not_use` with its own reason.

Nothing here reads truth, names as content or taxonomy; every directory is an argument.
"""

import copy
import json
import os
import time

import numpy as np

VERSION = "headend-0.3 (G_headend lever, 2026-11-16; 0.2 + head support kept when the sockets are listed missing)"

APPENDAGE_JOINTS = ("ma_r", "ma_l", "an_1_r", "an_2_r", "an_3_r", "an_1_l", "an_2_l", "an_3_l")
APPENDAGE_LIMBS = ("AL", "AR", "ML", "MR")
LIMB_SWAP = {"L1": "R3", "R3": "L1", "L3": "R1", "R1": "L3", "L2": "R2", "R2": "L2"}
TEMPLATE_CHORD_PITCH_DEG = 5.26  # the joint method's tilt of TRUNK's frame (frame.info.template_chord_pitch_deg)
WAIST_PRIOR_BL = 0.111  # TRUNK's fallback b_a_1 -> b_a_3 span (CFG waist_prior_bl); b_a_2 halfway (FACTS F6)
GASTER_F4 = 0.368  # TRUNK's gaster landmark fraction for b_a_4 (GEOM's medial kind recomputes b_a_4 / b_a_5 anyway)
# the template's antennal socket an_1 relative to its neck (b_h) -> head front axis, in units of that length:
# (along, lateral, dorsal) read from the OmniAnt template's rest joints (FACTS F8); used to support the head bone
SOCKET = (0.891, 0.229, 0.111)
SOCKET_CONF = 0.3  # just usable (the pipeline's cut): a weak landmark, the same in both readings
SOCKET_JOINTS = ("an_1_l", "an_1_r")
LEG_TAU_MIN = 0.07  # floor of K_HEADEND['LEG_TAU'] (see there); the leg cue is mandatory for every rescue (verdict)

# decision constants (notes/DESIGN.md says how each was set; none was read off annotated data)
K_HEADEND = dict(
    # registration measures that must ALL favour one reading, each by more than its margin (d = swap - keep, > 0 =
    # the product's head end fits better). The five were fixed before the margins were looked at; margins 0 = the
    # smallest of the variants {0, q95, max of the simulated errors' d} at which no simulated head-end error of the
    # development half of the flip ablation passes (tables/p04_ablation_summary.md, DESIGN.md)
    MEASURES={"unexpl": 0.0, "far_appendages": 0.0, "far_trunk": 0.0, "geom_fit_total": 0.0, "deform_med_bl": 0.0},
    # leg cue: |log(hind / fore femur + tibia)| at least this (ratio 1.073); set on the dev half of the confident pool
    # (probes/p08). Never below LEG_TAU_MIN: the joint method's own joint placer run under a head-end error's leg names
    # gives ratios up to 1.063 on the 955 production products (review R9, probes/q06), a value 0.05 would accept
    LEG_TAU=0.07,
    LEG_CUT=0.3,  # leg joints used by the leg cue: the pipeline's usable cut
    SKIP_REG_WITHOUT_LEG=True,  # no registrations when the leg cue cannot decide (the verdict is undecidable anyway)
    TOL_BL=0.015,  # a scan point is explained when a registered vertex lies within this share of BL
    FAR_BL=0.02,  # a template vertex is off the scan beyond this share of BL
)
GROUPS = {
    "head": ("b_h",),
    "mandible": ("ma_r", "ma_l"),
    "antenna": ("an_1_r", "an_2_r", "an_3_r", "an_1_l", "an_2_l", "an_3_l"),
    "mesosoma": ("b_t",),
    "waist": ("b_a_1", "b_a_2"),
    "gaster": ("b_a_3", "b_a_4", "b_a_5"),
}


# ------------------------------------------------------------------------------------------------------ names
def swap_joint_name(n):
    """joint name under the other head end: fore <-> hind leg with left <-> right, mid leg left <-> right"""
    if n.startswith("l_") and n.count("_") == 3:
        _, k, j, s = n.split("_")
        k2 = {"1": "3", "3": "1", "2": "2"}[k]
        return f"l_{k2}_{j}_{'r' if s == 'l' else 'l'}"
    return n


def swap_limb_name(n):
    return LIMB_SWAP.get(n, n)


def _swap_flag(f):
    for a, b in LIMB_SWAP.items():
        if f.startswith(a + "_") or f.startswith(a + " "):
            return b + f[len(a) :]
    return f


def _tilt(R, th):
    return np.stack([np.cos(th) * R[0] - np.sin(th) * R[2], R[1], np.sin(th) * R[0] + np.cos(th) * R[2]])


def swapped_frame(R, pitch_deg=TEMPLATE_CHORD_PITCH_DEG):
    """the product frame (TRUNK's frame tilted by the template chord pitch) read from the other end: untilt, turn
    180 deg about the dorsal axis, tilt again (FACTS F6: the joint method's frame under a forced head-end error has
    X and Y reversed and Z kept)."""
    th = np.radians(pitch_deg)
    Rt = _tilt(np.asarray(R, float), -th)
    return _tilt(np.diag([-1.0, -1.0, 1.0]) @ Rt, th)


def _arr(v):
    return None if v is None else np.asarray(v, float)


def _point_on_path(T, start, toward, arc):
    """the point at arc length `arc` from the path point nearest `start`, walking toward the path point nearest
    `toward`; T (n, 3) polyline. Falls back to the straight line start -> toward."""
    if T is None or len(T) < 4:
        d = toward - start
        L = np.linalg.norm(d)
        return start + d * min(arc / max(L, 1e-12), 1.0)
    i0 = int(np.linalg.norm(T - start, axis=1).argmin())
    i1 = int(np.linalg.norm(T - toward, axis=1).argmin())
    if i0 == i1:
        return T[i0].copy()
    seg = T[i0 : i1 + 1] if i1 > i0 else T[i1 : i0 + 1][::-1]
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(seg, axis=0), axis=1))]
    a = float(np.clip(arc, 0.0, s[-1]))
    return np.array([np.interp(a, s, seg[:, k]) for k in range(3)])


# ------------------------------------------------------------------------------------------------------ hypotheses
def hypothesis_product(d, swap, trunk_path=None):
    """the joint product read as `keep` (swap False) or `swap` (swap True); antenna and mandible joints removed in both.
    d: the intake product (its `confidence` is the value the registration uses). trunk_path: the limb product's T_X
    (scan um) or None. Returns a new product dict (positions in scan um; frame, joints_canonical consistent)."""
    d2 = copy.deepcopy(d)
    js = dict(d2.get("joints_scan") or {})
    cf = dict(d2.get("confidence") or {})
    pv = dict(d2.get("provenance") or {})
    nr = dict(d2.get("null_reasons") or {})
    for j in APPENDAGE_JOINTS:
        if j in js:
            js[j], cf[j] = None, 0.0
            pv[j] = "dropped by the head-end check (both readings without antennae and mandibles)"
            nr[j] = "head-end check: both readings are registered without antennae and mandibles"
    info = {"reading": "swap" if swap else "keep", "version": VERSION}
    R = np.asarray(d2["frame"]["rotation"], float)
    if swap:
        BL = float(d2["body_length_um"])
        P = {
            k: _arr(js.get(k))
            for k in ("head_front", "b_h", "b_t", "b_a_1", "b_a_2", "b_a_3", "b_a_4", "b_a_5", "gaster_tip")
        }
        C = {k: float(cf.get(k) or 0.0) for k in P}
        nk = P["b_h"] if P["b_h"] is not None else P["b_t"]
        new, newc = {}, {}
        new["head_front"], newc["head_front"] = P["gaster_tip"], C["gaster_tip"]
        new["gaster_tip"], newc["gaster_tip"] = P["head_front"], C["head_front"]
        new["b_h"] = new["b_t"] = P["b_a_1"]
        newc["b_h"] = newc["b_t"] = C["b_a_1"]
        new["b_a_1"], newc["b_a_1"] = nk, max(C["b_h"], C["b_t"])
        if nk is not None and P["head_front"] is not None:
            new["b_a_2"] = _point_on_path(trunk_path, nk, P["head_front"], 0.5 * WAIST_PRIOR_BL * BL)
            new["b_a_3"] = _point_on_path(trunk_path, nk, P["head_front"], WAIST_PRIOR_BL * BL)
            new["b_a_4"] = new["b_a_3"] + GASTER_F4 * (P["head_front"] - new["b_a_3"])
            new["b_a_5"] = P["head_front"]
        else:
            new.update(b_a_2=None, b_a_3=None, b_a_4=None, b_a_5=None)
        for k in ("b_a_2", "b_a_3", "b_a_4", "b_a_5"):
            newc[k] = C[k]
        for k, v in new.items():
            js[k] = None if v is None else [float(x) for x in v]
            cf[k] = round(float(newc[k]), 4) if v is not None else 0.0
            pv[k] = (
                f"head-end check, swapped reading ({'from ' + k if v is None else 'see headend.hypothesis_product'})"
            )
        # legs renamed
        for tab in (js, cf, pv):
            old = dict(tab)
            for k in old:
                if k.startswith("l_"):
                    tab[swap_joint_name(k)] = old[k]
        jd = d2.get("joint_detail") or {}
        d2["joint_detail"] = {swap_joint_name(k): v for k, v in jd.items() if k not in APPENDAGE_JOINTS}
        comp = d2.get("completeness") or {}
        comp["missing_joints"] = [swap_joint_name(m) for m in comp.get("missing_joints", [])]
        comp["flags"] = [_swap_flag(f) for f in comp.get("flags", [])]
        if isinstance(comp.get("parts"), dict):
            comp["parts"] = {swap_limb_name(k): v for k, v in comp["parts"].items() if k not in APPENDAGE_LIMBS}
        d2["completeness"] = comp
        pitch = ((d2["frame"].get("info") or {}) if isinstance(d2["frame"].get("info"), dict) else {}).get(
            "template_chord_pitch_deg", TEMPLATE_CHORD_PITCH_DEG
        )
        R = swapped_frame(R, float(pitch))
        d2["frame"] = dict(
            rotation=R.tolist(),
            origin_scan=list(map(float, d2["frame"]["origin_scan"])),
            info={"source": "head-end check: the product's frame read from the other end"},
        )
        info["swap"] = (
            "frame 180 deg about dorsal; head_front<->gaster_tip; b_h<-b_a_1; b_a_1<-neck; b_a_2/b_a_3 "
            "on the trunk path at TRUNK's fallback waist; legs fore<->hind, left<->right"
        )
    # head support: without a usable child joint the template head bone would not be fitted at all (GEOM
    # spec.bone_support: a bone needs its joint and a child joint); the antennal sockets are put where the template
    # has them relative to this reading's neck -> head front axis, in BOTH readings alike (FACTS F8)
    nk, hfp = _arr(js.get("b_h")), _arr(js.get("head_front"))
    if nk is not None and hfp is not None and np.linalg.norm(hfp - nk) > 0:
        L = float(np.linalg.norm(hfp - nk))
        x = (hfp - nk) / L
        y = R[1] - (R[1] @ x) * x
        y /= max(np.linalg.norm(y), 1e-12)
        z = np.cross(x, y)
        for j, sy in (("an_1_l", 1.0), ("an_1_r", -1.0)):
            p = nk + L * (SOCKET[0] * x + sy * SOCKET[1] * y + SOCKET[2] * z)
            js[j], cf[j] = [float(v) for v in p], SOCKET_CONF
            pv[j] = "head-end check: template antennal socket on this reading's neck -> head front axis (head support)"
            nr.pop(j, None)
        # GEOM's joint_targets skips every joint listed in completeness.missing_joints whatever its position, and the
        # joint method lists every joint it did not find (an antenna it did not trace among them): the synthetic
        # sockets must not stay listed, or the head goes unsupported in both readings (review finding R6, FACTS F13)
        comp = d2.get("completeness")
        if isinstance(comp, dict) and comp.get("missing_joints"):
            was = [m for m in comp["missing_joints"] if m in SOCKET_JOINTS]
            comp["missing_joints"] = [m for m in comp["missing_joints"] if m not in SOCKET_JOINTS]
            if was:
                info["sockets_unlisted_from_missing"] = was
        info["head_support"] = "synthetic antennal sockets (template position on the neck -> head front axis)"
    d2.pop("ensemble", None)
    d2["joints_scan"], d2["confidence"], d2["provenance"], d2["null_reasons"] = js, cf, pv, nr
    o = np.asarray(d2["frame"]["origin_scan"], float)
    d2["joints_canonical"] = {
        k: (None if v is None else ((np.asarray(v, float) - o) @ R.T).tolist()) for k, v in js.items()
    }
    d2["headend_hypothesis"] = info
    return d2


def hypothesis_limbs(limb_dir, out_dir, swap):
    """copy of the limb product without antenna and mandible paths; legs renamed under `swap`. Returns out_dir or
    None (no limb product)."""
    if not limb_dir or not os.path.isfile(f"{limb_dir}/limbs.json"):
        return None
    os.makedirs(out_dir, exist_ok=True)
    meta = json.load(open(f"{limb_dir}/limbs.json"))
    lim = {}
    for k, v in (meta.get("limbs") or {}).items():
        if k in APPENDAGE_LIMBS:
            continue
        lim[swap_limb_name(k) if swap else k] = v
    meta["limbs"] = lim
    meta["headend_hypothesis"] = {"reading": "swap" if swap else "keep", "version": VERSION}
    with np.load(f"{limb_dir}/limbs.npz") as z:
        arr = {}
        for k in z.files:
            limb, _, suf = k.partition("_")
            if limb in APPENDAGE_LIMBS:
                continue
            nk = f"{swap_limb_name(limb)}_{suf}" if (swap and limb in LIMB_SWAP) else k
            arr[nk] = z[k]
    tmp = f"{out_dir}/limbs.{os.getpid()}.tmp.npz"
    np.savez_compressed(tmp, **arr)
    os.replace(tmp, f"{out_dir}/limbs.npz")
    with open(f"{out_dir}/limbs.json", "w") as f:
        json.dump(meta, f)
    return out_dir


def trunk_path_of(limb_dir):
    try:
        with np.load(f"{limb_dir}/limbs.npz") as z:
            return np.asarray(z["T_X"], float) if "T_X" in z.files else None
    except Exception:  # noqa: BLE001
        return None


# ------------------------------------------------------------------------------------------------------ measures
def scan_surface(env_path):
    """envelope vertices and their area weights (one third of the incident faces' area)"""
    import trimesh

    m = trimesh.load(env_path, process=False, force="mesh")
    V = np.asarray(m.vertices, float)
    F = np.asarray(m.faces, int)
    a = np.asarray(m.area_faces, float)
    w = np.zeros(len(V))
    for k in range(3):
        np.add.at(w, F[:, k], a / 3.0)
    return V, w


def fit_measures(V, dom, names, scan_V, scan_w, BL, K=None):
    """truth-free fit of one registered mesh V (10235, 3, scan um) to the scan surface. Returns a flat dict:
    unexpl = area share of the scan farther than TOL_BL x BL from every registered vertex; unexpl_<g> = the same,
    counted on the scan points whose nearest registered vertex belongs to group g (head appendages / head / ...);
    far_<g> = share of group g's template vertices farther than FAR_BL x BL from the scan; med_<g> = their median
    distance (share of BL)."""
    from scipy.spatial import cKDTree

    K = dict(K_HEADEND, **(K or {}))
    idx = {n: i for i, n in enumerate(names)}
    dS, iS = cKDTree(V).query(scan_V, workers=1)
    dS = dS / BL
    tot = float(scan_w.sum())
    un = dS > K["TOL_BL"]
    out = dict(unexpl=float(scan_w[un].sum() / tot))
    dT = cKDTree(scan_V).query(V, workers=1)[0] / BL
    gofv = np.full(len(V), "", dtype=object)
    for g, js in GROUPS.items():
        m = np.isin(dom, [idx[j] for j in js if j in idx])
        gofv[m] = g
        out[f"far_{g}"] = float((dT[m] > K["FAR_BL"]).mean()) if m.any() else None
        out[f"med_{g}"] = float(np.median(dT[m])) if m.any() else None
        ms = gofv[iS] == g
        out[f"unexpl_{g}"] = float(scan_w[un & ms].sum() / tot)
    legs = np.array([names[j].startswith("l_") for j in dom])
    out["far_legs"] = float((dT[legs] > K["FAR_BL"]).mean())
    app = np.isin(dom, [idx[j] for j in GROUPS["mandible"] + GROUPS["antenna"] if j in idx])
    out["far_appendages"] = float((dT[app] > K["FAR_BL"]).mean())
    trunk = np.isin(dom, [idx[j] for g in ("head", "mesosoma", "waist", "gaster") for j in GROUPS[g] if j in idx])
    out["far_trunk"] = float((dT[trunk] > K["FAR_BL"]).mean())
    out["med_trunk"] = float(np.median(dT[trunk]))
    return out


def leg_cue(d, K=None):
    """leg-length gradient of a product: femur + tibia (tr -> fe -> ti joints, each usable) of the legs the product
    names hind (l_3) over those it names fore (l_1), mean over the usable sides. In ants the hind legs are the longer
    ones (FACTS F9); under a head-end error the names are exchanged and the ratio inverts. Returns dict(n_fore,
    n_hind, ratio, lr = log ratio or None, vote +1 / -1 / 0)."""
    K = dict(K_HEADEND, **(K or {}))
    js, cf = d.get("joints_scan") or {}, d.get("confidence") or {}

    def lens(k):
        out = []
        for s_ in "lr":
            nm = [f"l_{k}_{j}_{s_}" for j in ("tr", "fe", "ti")]
            if all(js.get(x) is not None and float(cf.get(x) or 0.0) >= K["LEG_CUT"] for x in nm):
                P = [np.asarray(js[x], float) for x in nm]
                out.append(float(np.linalg.norm(P[1] - P[0]) + np.linalg.norm(P[2] - P[1])))
        return out

    f, h = lens(1), lens(3)
    if not f or not h or min(f + h) <= 0:
        return dict(n_fore=len(f), n_hind=len(h), ratio=None, lr=None, vote=0)
    ratio = float(np.mean(h) / np.mean(f))
    lr = float(np.log(ratio))
    vote = 1 if lr >= K["LEG_TAU"] else (-1 if lr <= -K["LEG_TAU"] else 0)
    return dict(n_fore=len(f), n_hind=len(h), ratio=ratio, lr=lr, vote=vote)


def registration_vote(mk, ms, K=None):
    """+1 / -1 / 0 from the two readings' measures: +1 when EVERY measure of K['MEASURES'] favours keep by more than
    its margin, -1 when every one favours swap by more than its margin, else 0. Returns (vote, {measure: d})."""
    K = dict(K_HEADEND, **(K or {}))
    if mk is None or ms is None:
        return 0, {}
    d = {m: (None if mk.get(m) is None or ms.get(m) is None else float(ms[m] - mk[m])) for m in (K["MEASURES"] or {})}
    if not K["MEASURES"] or any(v is None for v in d.values()):
        return 0, d
    v = [1 if d[m] > mg else (-1 if d[m] < -mg else 0) for m, mg in K["MEASURES"].items()]
    return (1 if all(x == 1 for x in v) else (-1 if all(x == -1 for x in v) else 0)), d


def verdict(mk, ms, leg, K=None):
    """`right` when the registration both ways AND the leg cue favour the product's head end, `wrong` when both
    favour the other end, else `undecidable`. Returns (verdict, registration vote, {measure: d})."""
    rv, d = registration_vote(mk, ms, K)
    lv = (leg or {}).get("vote", 0)
    if rv == 1 and lv == 1:
        return "right", rv, d
    if rv == -1 and lv == -1:
        return "wrong", rv, d
    return "undecidable", rv, d


# ------------------------------------------------------------------------------------------------------ one specimen
def register_reading(
    name, d, env_path, limb_dir_in, work, reading, device, model_pkl, conf_min, kind="medial", opts=None
):
    """writes the reading's product and limbs under work/<reading>/ and registers it with GEOM (the first
    registration's code and options). Returns (V_final or None, GEOM info)."""
    from fitter_3d.geomreg import pipeline

    swap = reading == "swap"
    jd = f"{work}/{reading}/{name}"
    os.makedirs(jd, exist_ok=True)
    tp = trunk_path_of(limb_dir_in) if limb_dir_in else None
    d2 = hypothesis_product(d, swap, trunk_path=tp)
    jf = f"{jd}/{name}_joints.json"
    with open(jf, "w") as f:
        json.dump(d2, f)
    ld = hypothesis_limbs(limb_dir_in, f"{jd}/limbs", swap) if limb_dir_in else None
    arrays, info = pipeline.register_specimen(
        name,
        env_path,
        os.path.realpath(jf),
        ld,
        kind=kind,
        conf_min=conf_min,
        opts=opts or {},
        device=device,
        model_pkl=model_pkl,
        refit=False,
    )
    if arrays is None:
        return None, info
    np.savez_compressed(
        f"{jd}/{name}_reg.npz",
        V_final=arrays["V_final"].astype(np.float32),
        vertex_status=arrays["vertex_status"],
        scan_code=arrays["scan_code"],
    )
    surf = info.get("surface") or {}
    small = dict(
        status=info.get("status"),
        fit_measure=surf.get("fit_measure"),
        explained_scan_share=surf.get("explained_scan_share"),
        status_counts=info.get("status_counts"),
        deform_med_bl=(info.get("native") or {}).get("deform_med_bl"),
        seconds=info.get("seconds"),
    )
    return arrays["V_final"], small


def check_one(name, d, env_path, limb_dir, work, device="cpu", model_pkl=None, conf_min=0.3, K=None, opts=None):
    """the leg cue, both readings of one specimen, their fit measures and the verdict. Returns a json-able dict.
    The fit dict of a reading holds the scan measures of fit_measures() plus GEOM's own `geom_fit_total`
    (fit_measure.total: capped point-to-plane both ways) and `deform_med_bl` (median non-LBS residual)."""
    from fitter_3d.geomreg.model import template

    t0 = time.time()
    K = dict(K_HEADEND, **(K or {}))
    tpl = template(model_pkl)
    BL = float(d["body_length_um"])
    leg = leg_cue(d, K)
    out = dict(name=name, version=VERSION, BL=BL, K=K, leg=leg, fit_keep=None, fit_swap=None)
    if leg["vote"] == 0 and K["SKIP_REG_WITHOUT_LEG"]:
        out.update(
            verdict="undecidable",
            registration_vote=0,
            d={},
            skipped="leg cue undecidable: no registration",
            seconds=time.time() - t0,
        )
        return out
    sv, sw = scan_surface(env_path)
    meas = {}
    for reading in ("keep", "swap"):
        try:
            V, inf = register_reading(
                name, d, env_path, limb_dir, work, reading, device, model_pkl, conf_min, opts=opts
            )
        except Exception as e:  # noqa: BLE001
            V, inf = None, dict(status="failed", error=f"{type(e).__name__}: {e}")
        out[f"geom_{reading}"] = inf
        if V is None:
            meas[reading] = None
        else:
            m = fit_measures(V, tpl.dom, tpl.names, sv, sw, BL, K)
            m["geom_fit_total"] = (inf.get("fit_measure") or {}).get("total")
            m["deform_med_bl"] = inf.get("deform_med_bl")
            meas[reading] = m
        out[f"fit_{reading}"] = meas[reading]
    v, rv, dd = verdict(meas["keep"], meas["swap"], leg, K)
    out.update(verdict=v, registration_vote=rv, d=dd, statistic=dd.get("unexpl"), seconds=time.time() - t0)
    return out


# ------------------------------------------------------------------------------------------------------ pipeline step
def doubted(d):
    """the head-end doubt exactly as the status step defines it (rs.status.decide_specimen): a completeness flag of
    rs.status.HEAD_FLAGS, or frame.info.lr_consistent false"""
    from fitter_3d.antscan_registration.parts.rs import status as S

    flags = [str(f) for f in ((d.get("completeness") or {}).get("flags") or [])]
    info = (d.get("frame") or {}).get("info") or {}
    if not isinstance(info, dict):
        info = {}
    return any(f.startswith(S.HEAD_FLAGS) for f in flags) or info.get("lr_consistent") is False


def headend_one(job):
    """pipeline step for one doubted specimen (worker of steps.pool_map with steps.geom_init): both readings of the
    intake product, the verdict -> <out>/<name>.json (+ .sig)."""
    from . import intake as IN
    from . import steps as ST

    name, out = job["name"], job["out"]
    t0 = time.time()
    try:
        d = json.load(open(job["jfile"]))
        res = check_one(
            name,
            d,
            ST.find_envelope(job["env"], name),
            ST.limb_dir(job["limbs"], name),
            f"{out}/runs",
            device=ST._W.get("device", "cpu"),
            model_pkl=ST._W.get("model"),
            conf_min=IN.USABLE,
            opts=job.get("opts") or {},
        )
        res["jfile"] = job["jfile"]
        ST.jdump(res, f"{out}/{name}.json")
        ST.write_sig(job.get("sig_path"), job.get("sig"))
        return dict(
            name=name,
            status="ok",
            verdict=res["verdict"],
            registration_vote=res.get("registration_vote"),
            seconds=time.time() - t0,
        )
    except Exception as e:  # noqa: BLE001
        return dict(name=name, status="failed", verdict="undecidable", error=ST._err(e), seconds=time.time() - t0)


def run_step(names, work, env, limbs, jf_intake, fh, force, jobs, device, model, cache, geom_opts, kind, man):
    """the check for every specimen of the batch whose intake product doubts the head end. Returns {name: dict(verdict,
    statistic, version)} for those specimens (None verdict rows when the check failed: 'undecidable')."""
    from . import steps as ST

    od = f"{work}/headend"
    os.makedirs(od, exist_ok=True)
    cuda = str(device).startswith("cuda")
    todo, out = [], {}
    for n in names:
        jf = jf_intake(n)
        if not os.path.isfile(jf):
            continue
        d = json.load(open(jf))
        if not doubted(d):
            continue
        ld = ST.limb_dir(limbs, n)
        sig = ST.signature(
            step="headend",
            version=VERSION,
            K=K_HEADEND,
            joints=fh(jf),
            envelope=fh(ST.find_envelope(env, n)),
            limbs=None if ld is None else [fh(f"{ld}/limbs.json"), fh(f"{ld}/limbs.npz")],
            model=fh(model),
            kind=kind,
            opts=geom_opts,
            device="cuda" if cuda else "cpu",
        )
        res = f"{od}/{n}.json"
        if not force and ST.is_done(res, f"{od}/{n}.sig", sig):
            out[n] = None  # read below
            continue
        for p in (res, f"{od}/{n}.sig"):
            if os.path.isfile(p):
                os.remove(p)
        todo.append(
            dict(
                name=n,
                jfile=jf,
                env=env,
                limbs=limbs,
                out=od,
                kind=kind,
                opts=geom_opts,
                sig=sig,
                sig_path=f"{od}/{n}.sig",
            )
        )
        out[n] = None
    print(
        f"[antscan_registration] headend check: {len(out)} specimens with a doubted head end, {len(todo)} to do",
        flush=True,
    )
    lbm = (geom_opts or {}).get("limb_base_marker") or None  # registration option: the workers' marker rule
    rows = ST.pool_map(headend_one, todo, jobs, ST.geom_init, (device, model, cache, lbm))
    for r in rows:
        man[r["name"]]["headend"] = r
    final = {}
    for n in out:
        p = f"{od}/{n}.json"
        if os.path.isfile(p):
            q = json.load(open(p))
            final[n] = dict(
                verdict=q.get("verdict", "undecidable"),
                registration_vote=q.get("registration_vote"),
                leg_ratio=(q.get("leg") or {}).get("ratio"),
                d=q.get("d"),
                version=VERSION,
            )
        else:
            final[n] = dict(verdict="undecidable", statistic=None, version=VERSION, error="check failed")
    return final
