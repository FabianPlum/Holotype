"""Lever C_tarsus of regpipe-2.1-exp (ported into regpipe-2.2-cand; OFF by default). In this version only the STATUS
side is wired: the truncation test as a segment rule (lever C1, `--truncation-test`) and as advice only (lever C1a,
`--truncation-advisory`). The recovery sub-step "tarsus as a unit" (lever C2, `--tarsus-unit`) was not ported (it was
not part of the frozen candidate); its decisions are still computed for the status's unit block (decide_unit).

  truncation test   (`--truncation-test`, status step) a limb that ENDS EARLY is flagged: the tarsal segments of a leg
                    (basitarsus, rest of the tarsus) or the funiculus of an antenna get code 3 (review) with the
                    reason. Nothing is deleted. Applied to every chain whose end segment is, or becomes, measurable.
  tarsus as a unit  (`--tarsus-unit`, recovery + status; switches the truncation test on as well) a leg whose tibia
                    end is usable but whose basitarsus end and / or tip are not: when the TIP is verified on the scan
                    surface, the tip joint is set at the end of the limb's centreline, the basitarsus end is placed
                    by the split of the partner leg (else of the population reference) and marked as estimated. The
                    two tarsal segments stay flagged (code 7, `recovered_estimated`), and the tarsus is reported as ONE
                    unit (tibia end -> tip): `tarsus_unit` in the status json and `leg<k><s>_tarsus_unit_len` in the
                    morphometrics tables.

Evidence (per limb, from the envelope mesh and the limb product only; no joint is read for it, no truth, no names):
  section profile   cross-sections of the scan perpendicular to the limb's named centreline, every STEP_BL of body
                    length from the tip: radius of the limb's own wall, share of directions that see it
                    (skelreg.charts.centre_sections, the tracer the registration uses);
  tip               does the centreline end where the material ends (`on_surface`, `fwd_exit_r`), is there air beyond
                    it (`gap_r`), how long is the thin end before the limb reaches its local radius (`taper_r`: a
                    natural tip ends in claws, a break is blunt at full radius);
  states            how many of the joint method's ensemble states end the same limb at the same tip.
Decisions use, in addition, the usable joints (tibia end, knee), the partner limb and the population reference of
segment lengths (data/population_prod82.json, built without truth from the 82 unannotated scans; the specimen itself is left out).
Every constant is in K_TARSUS with how it was set (notes/DESIGN.md of the lever).
"""

import json
import os

import numpy as np

VERSION = "tarsus-0.3"
# 0.2: a partner whose own tip is a tie between the states is no length reference; rule T5 needs a tie.
# 0.3 (after the adversarial review, 2026-11-16):
#   - a partner limb is a length reference (rules T1, T2, the T3 exemption, U9) only when it is INDEPENDENT: its own
#     tarsal end joints (basitarsus end and tip; antenna: tip) are observed in the joint product (a product joint, or a
#     recovered joint with a scan feature; never a joint of this lever) and its product tip lies at its centreline's end;
#   - U9 (promotion) needs such an independent partner that is itself not flagged, and the population check always
#     (|z| <= POP_Z_STRONG); the population alone is no longer enough for a promotion; the unit status additionally needs
#     the partner's two tarsal segments measurable in the final status; the same checks apply to a basitarsus end the
#     recovery step estimated (the status-only path);
#   - T3 (far below the population) alone does not flag when an independent partner agrees within LR_SOFT;
#   - the tip the lever writes is labelled 'tip verified on the scan surface', not 'scan feature': the existing
#     segment rule therefore gives its segment code 7 (flagged), and only the new unit columns carry the lever's claim;
#   - the split uses the partner's share only when the partner's tarsus is observed, its basitarsus end lies on its
#     centreline and the share lies within POP_Z_STRONG robust sd of the population's; else the population's share;
#   - the centreline arc of the unit is reported in the csv beside the two-chord length.
PROFILE_VERSION = (
    "tarsus-0.2"  # the section profiles (limb_profile, GEOM) are unchanged since 0.2: their cache stays valid
)
KIND_TIP_LABEL = (
    "tip verified on the scan surface"  # verified_by label of a lever tip (deliberately not 'scan feature')
)

# ---------------------------------------------------------------------------------------------------------- constants
# Geometry of the evidence (resolution of the measurement, not decision thresholds)
GEOM = dict(
    STEP_BL=0.0015,  # station spacing along the centreline (share of BL; a voxel is about 0.14 % BL)
    FINE_BL=0.0005,  # station spacing over the first FINE_ARC_BL from the tip
    FINE_ARC_BL=0.03,
    MAX_ARC_BL=0.75,  # the profile is measured this far from the tip (longest whole tarsus seen: 0.5 BL)
    TAN_BL=0.004,  # half window of the tangent estimate
    REF_LO_BL=0.01,  # the local reference radius R0 of the limb's end: median section radius between these arcs
    REF_HI_BL=0.05,
    K_RAYS=32,
)


def _polyline_at(X, s, q):
    q = np.clip(np.asarray(q, float), s[0], s[-1])
    return np.stack([np.interp(q, s, X[:, k]) for k in range(3)], 1)


def _tangent_distal(X, s, q, h):
    """unit tangent pointing to the TIP (the polyline is stored tip first, so towards decreasing arc)"""
    a = _polyline_at(X, s, np.asarray(q, float) - h) - _polyline_at(X, s, np.asarray(q, float) + h)
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


def arc_of(X, s, p):
    """arc (from the tip) of the centreline point nearest to p, and the distance to it"""
    d = np.linalg.norm(X - np.asarray(p, float)[None], axis=1)
    i = int(np.argmin(d))
    return float(s[i]), float(d[i])


def read_limb(limbs_dir, limb):
    """(X tip first (n, 3), s (n,), meta dict) of one named limb of a limb product folder, or None"""
    jf, nf = f"{limbs_dir}/limbs.json", f"{limbs_dir}/limbs.npz"
    if not (os.path.isfile(jf) and os.path.isfile(nf)):
        return None
    meta = (json.load(open(jf)).get("limbs") or {}).get(limb) or {}
    with np.load(nf) as z:
        if f"{limb}_X" not in z.files:
            return None
        X = np.asarray(z[f"{limb}_X"], float)
        s = (
            np.asarray(z[f"{limb}_s"], float)
            if f"{limb}_s" in z.files
            else np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]
        )
    if len(X) < 6 or not np.isfinite(X).all():
        return None
    return X, s, meta


def limb_profile(scan, X, s, BL, G=GEOM):
    """Section profile of the scan along a centreline (tip first) and the tip measurements. Returns a json-able dict:
    arc (stations, um from the tip), rad (radius of the limb's own wall, um; None where no section was centred),
    wall (share of the K_RAYS directions that see that wall), R0 (local reference radius of the end, um), tip {...}.
    """
    from fitter_3d.antscan_registration.parts.skelreg import charts

    smax = min(float(s[-1]) - 2 * G["TAN_BL"] * BL, G["MAX_ARC_BL"] * BL)
    if smax <= G["FINE_ARC_BL"] * BL:
        return None
    arc = np.r_[
        np.arange(G["FINE_BL"] * BL, G["FINE_ARC_BL"] * BL, G["FINE_BL"] * BL),
        np.arange(G["FINE_ARC_BL"] * BL, smax, G["STEP_BL"] * BL),
    ]
    P = _polyline_at(X, s, arc)
    T = _tangent_distal(X, s, np.maximum(arc, G["TAN_BL"] * BL), G["TAN_BL"] * BL)
    dsurf = scan.kd.query(P)[0]
    r0 = np.maximum(dsurf, 0.0015 * BL)
    C, rad, good, nval = charts.centre_sections(scan, P, T, r0, K=G["K_RAYS"])
    rad = np.where(good & np.isfinite(rad), rad, np.nan)
    wall = nval / float(G["K_RAYS"])
    ref = (arc >= G["REF_LO_BL"] * BL) & (arc <= G["REF_HI_BL"] * BL) & np.isfinite(rad)
    R0 = float(np.median(rad[ref])) if ref.sum() >= 5 else None
    out = dict(
        arc=arc.tolist(),
        rad=[None if not np.isfinite(v) else float(v) for v in rad],
        wall=[float(v) for v in wall],
        R0=R0,
        tip=None,
    )
    if R0 is None or R0 <= 0:
        return out
    # ---- tip: does the centreline end where the material ends?
    tip = X[0]
    d_tip = float(scan.kd.query(tip[None])[0][0])
    a1 = min(1.5 * R0, 0.5 * smax)
    k1 = int(np.argmin(np.abs(arc - a1)))
    O = C[k1] if (good[k1] and np.isfinite(C[k1]).all()) else P[k1]
    D = tip - O
    Ld = float(np.linalg.norm(D))
    D = D / max(Ld, 1e-9)
    # forward rays: towards the tip, and a ring of 8 at 20 degrees around that direction
    u, v = charts._perp_basis(D[None])
    ang = np.arange(8) * np.pi / 4
    ring = np.cos(np.radians(20)) * D[None] + np.sin(np.radians(20)) * (
        np.cos(ang)[:, None] * u[0][None] + np.sin(ang)[:, None] * v[0][None]
    )
    dirs = np.concatenate([D[None], ring])
    de, fe, _ = scan.exit_hit(np.repeat(O[None], len(dirs), 0), dirs)
    fwd = float(np.median(de[np.isfinite(de)])) if np.isfinite(de).any() else float("inf")
    # air beyond the exit on the central ray: distance to the next surface
    gap = float("inf")
    if np.isfinite(de[0]):
        E = O + (de[0] + 1e-4 * BL) * D
        dg, fg, _ = scan.first_hit(E[None], D[None])
        gap = float(dg[0])
    # taper: arc at which the section radius first reaches 0.75 R0 and stays for two stations
    fine = arc <= 6.0 * R0
    rr = np.where(np.isfinite(rad), rad, 0.0)
    full = rr >= 0.75 * R0
    taper = None
    idx = np.where(fine)[0]
    for i in idx:
        if full[i] and (i + 1 >= len(full) or full[i + 1]):
            taper = float(arc[i] / R0)
            break
    if taper is None:
        taper = float(arc[idx[-1]] / R0) if len(idx) else None

    def rad_at(k):
        j = int(np.argmin(np.abs(arc - k * R0)))
        return None if not np.isfinite(rad[j]) else float(rad[j] / R0)

    out["tip"] = dict(
        on_surface_r=d_tip / R0,
        fwd_exit_r=(fwd - Ld) / R0 if np.isfinite(fwd) else None,
        gap_r=None if not np.isfinite(gap) else gap / R0,
        taper_r=taper,
        rad_05=rad_at(0.5),
        rad_1=rad_at(1.0),
        rad_15=rad_at(1.5),
        rad_2=rad_at(2.0),
        n_forward_exit=int(np.isfinite(de).sum()),
    )
    return out


# ----------------------------------------------------------------------------------------------------------- chains
LEGJ = ("co", "tr", "fe", "ti", "ta", "pt")
LIMBS = ("L1", "L2", "L3", "R1", "R2", "R3", "AL", "AR")


def limb_joints(limb):
    """joint names of a limb, proximal first (L1..R3: co tr fe ti ta pt; AL / AR: an_1 an_2 an_3)"""
    if limb[0] in "LR":
        return [f"l_{limb[1]}_{j}_{limb[0].lower()}" for j in LEGJ]
    return [f"an_{i}_{limb[1].lower()}" for i in "123"]


def partner_limb(limb):
    return {"L": "R", "R": "L"}[limb[0]] + limb[1] if limb[0] in "LR" else {"AL": "AR", "AR": "AL"}[limb]


def chain_of(limb):
    """status / cover04 chain name of a limb"""
    return f"l_{limb[1]}_{limb[0].lower()}" if limb[0] in "LR" else f"an_{limb[1].lower()}"


def unit_joints(limb):
    """(reference, proximal, split, tip) joints of the unit of a limb: leg = knee, tibia end, basitarsus end, tip
    (unit = whole tarsus, reference segment = tibia); antenna = socket, scape end, None, tip (unit = funiculus,
    reference segment = scape)"""
    js = limb_joints(limb)
    return (js[2], js[3], js[4], js[5]) if limb[0] in "LR" else (js[0], js[1], None, js[2])


def split_point(X, s, P_prox, arc_prox, share):
    """point of the centreline between the tip (arc 0) and arc_prox at which the chord from P_prox is `share` of the
    two-chord length P_prox -> point -> tip; returns (xyz, arc)"""
    q = np.linspace(0.0, arc_prox, 201)[1:-1]
    Q = _polyline_at(X, s, q)
    a = np.linalg.norm(Q - np.asarray(P_prox, float)[None], axis=1)
    b = np.linalg.norm(Q - X[0][None], axis=1)
    i = int(np.argmin(np.abs(a / np.maximum(a + b, 1e-9) - share)))
    return Q[i], float(q[i])


def recovered(jd):
    """{joint: {kind, verified_by}} of the recovered joints of a joint product (the same parse as
    rs.status.recovered_joints: the `recovery.joints` block, else the provenance string)"""
    rec = ((jd.get("recovery") or {}).get("joints")) or {}
    out = {j: dict(kind=v.get("kind"), verified_by=list(v.get("verified_by") or [])) for j, v in rec.items()}
    for j, pv in (jd.get("provenance") or {}).items():
        if str(pv).startswith("recovered") and j not in out:
            out[j] = dict(
                kind=str(pv)[11:].split(";")[0],
                verified_by=[x.strip() for x in str(pv).split("verified:")[-1].rstrip(")").split(",")]
                if "verified:" in str(pv)
                else [],
            )
    return out


def observed_in_product(j, usable, rec):
    """a usable joint that is OBSERVED in the joint product: a product joint, or a joint the recovery step accepted with
    a scan feature (rs.status.recovered_is_observed). A joint of this lever is never observed in this sense."""
    if not usable.get(j):
        return False
    r = rec.get(j)
    if r is None:
        return True
    if r.get("kind") in (KIND_TIP, KIND_SPLIT):
        return False
    return "scan feature" in (r.get("verified_by") or [])


def chain_facts(limb, X, s, prof, pos, usable, BL):
    """Joint-dependent facts of one limb's unit (whole tarsus / funiculus). pos: {joint: xyz or None}; usable:
    {joint: bool} (position and confidence >= 0.3). Returns a json-able dict; `ok` False with `why` when the unit
    cannot be measured on the centreline at all."""
    jr, jp, jm, jt = unit_joints(limb)
    out = dict(limb=limb, ok=False, why=None)
    if prof is None or prof.get("tip") is None:
        out["why"] = "no section profile of the limb's end"
        return out
    if not usable.get(jp) or pos.get(jp) is None:
        out["why"] = "proximal joint of the unit (tibia end / scape end) not usable"
        return out
    P = np.asarray(pos[jp], float)
    arc_p, d_p = arc_of(X, s, P)
    arc = np.asarray(prof["arc"], float)
    rad = np.array([np.nan if v is None else v for v in prof["rad"]], float)
    wall = np.asarray(prof["wall"], float)
    out.update(arc_prox=arc_p, d_prox_bl=d_p / BL, arc_max=float(arc[-1]))
    if arc_p <= 0.01 * BL:
        out["why"] = "the centreline ends at the proximal joint of the unit"
        return out
    m = arc <= arc_p
    fin = np.isfinite(rad)
    out["section_share"] = float(fin[m].mean()) if m.any() else 0.0
    out["wall_med"] = float(np.median(wall[m & fin])) if (m & fin).any() else 0.0
    out["R_unit"] = float(np.median(rad[m & fin])) if (m & fin).any() else None
    base = (arc >= 0.67 * arc_p) & m & fin
    out["R_base"] = float(np.median(rad[base])) if base.sum() >= 3 else None
    beyond = (arc > arc_p) & (arc <= arc_p + 0.04 * BL) & fin
    out["R_beyond"] = float(np.median(rad[beyond])) if beyond.sum() >= 3 else None
    out["R0"] = prof["R0"]
    out["end_base"] = (prof["R0"] / out["R_base"]) if out["R_base"] else None
    # largest run of stations without a centred section inside the unit, in % BL
    gap, run, prev = 0.0, 0.0, 0.0
    for a_, f_ in zip(arc[m], fin[m]):
        run = 0.0 if f_ else run + (a_ - prev)
        gap = max(gap, run)
        prev = a_
    out["section_gap_bl"] = gap / BL
    out["unit_arc"] = arc_p
    out["unit_chord"] = float(np.linalg.norm(P - X[0]))
    if usable.get(jr) and pos.get(jr) is not None:
        out["ref_len"] = float(np.linalg.norm(P - np.asarray(pos[jr], float)))
    else:
        out["ref_len"] = None
    # the product's own tip and split joints against the centreline
    if pos.get(jt) is not None:
        out["tip_joint_to_cl_tip_bl"] = float(np.linalg.norm(np.asarray(pos[jt], float) - X[0]) / BL)
    if jm is not None and pos.get(jm) is not None:
        am, dm = arc_of(X, s, pos[jm])
        out["arc_split_joint"], out["d_split_joint_bl"] = am, dm / BL
    out["ok"] = True
    return out


# ------------------------------------------------------------------------------------------------ decision constants
# Every threshold was set WITHOUT annotation, from the 82 unannotated scans of prod103_k4 (probes p07, p08 of the
# lever; notes/DESIGN.md gives the distribution each one was read from) or is a constant the pipeline already holds.
K_TARSUS = dict(
    # ---- truncation test
    LR_CUT_LEG=0.10,  # |log| a whole tarsus may be shorter than its partner's: 4 x the robust sd (0.0247) of the
    #                   left / right log ratio of the unit arc over 162 leg pairs with both ends measurable
    LR_CUT_ANT=0.06,  # same for the funiculus: 4 x 0.0144 (59 pairs)
    LR_SOFT_LEG=0.05,  # 2 robust sd: enough together with a blunt tip
    LR_SOFT_ANT=0.03,
    BLUNT_R=0.45,  # a tip is blunt when the limb reaches 0.75 of its local radius within this many local radii of
    #                the tip: the 10th percentile (0.463) of the tips of leg pairs whose lengths agree within 5 %
    POP_Z_STRONG=3.0,  # unit / reference segment (tarsus / tibia, funiculus / scape) below the population median by
    #                    this many robust sd: flagged on its own
    POP_Z_SOFT=1.5,  # ... by this many: flagged together with a blunt tip, when there is no partner to compare with
    STATE_LONGER=0.10,  # an ensemble state that traces the same limb farther by this |log| (= LR_CUT_LEG)
    FWD_EXIT_R=0.5,  # rays towards the tip (from 1.5 local radii before it, a 20 degree cone) leave the solid at most
    #                  this many local radii beyond the centreline's last point; else the path stops inside the limb.
    #                  Largest value over 375 measurable leg tips of the 82: -0.02; a path cut inside a straight tube
    #                  gives +1.4 by geometry (1 / sin 20 deg - 1.5); 0.5 lies between. (The distance of the last
    #                  point to the surface is recorded, `on_surface_r`, and not used: a cut path's end is one local
    #                  radius from the wall, and so are 1 % of the natural tips.)
    # ---- tarsus as a unit (promotion): everything above, and
    AIR_GAP_R=1.0,  # free air beyond the tip of at least this many local radii (a tip that touches another surface
    #                 may be a path that stopped at a contact)
    SECTION_MIN=0.85,  # share of the stations between tibia end and tip with a centred cross-section (1st percentile
    #                    of measurable legs: 0.886)
    SECTION_GAP_BL=0.015,  # longest stretch without one (99th percentile: 0.009; 0.015 = the pipeline's JTOL_BL)
    PROX_ON_CL_BL=0.015,  # the tibia end lies on the limb's centreline within this share of BL (JTOL_BL)
    TIP_JOINT_BL=0.02,  # a usable tip joint of the product lies within this of the centreline's end (COVER's TIP_TOL_BL)
    STATES_MIN=3,  # ensemble states that end the limb at the same tip ...
    STATE_TIP_BL=0.015,  # ... within this share of BL (the joint method's own agreement tolerance, limbs.json params)
    CONF_TIP=0.40,  # confidence written for a verified tip (usable, >= 0.3; the recovery step writes 0.30 .. 0.55)
    CONF_SPLIT=0.30,  # confidence written for the estimated basitarsus end (usable, the lowest value)
)
KIND_TIP, KIND_SPLIT = "tarsus_tip", "tarsus_split"


def population(path=None):
    """the truth-free population reference of segment lengths (limbrec.priors.Population) or None"""
    from fitter_3d.antscan_registration.parts.limbrec.priors import Population

    from . import PRIORS

    p = path or PRIORS
    return Population.load(p) if p and os.path.isfile(p) else None


def pop_reference(pop, limb, without=None):
    """population reference of one limb type, the specimen itself left out: dict(ratio_med, ratio_sd, n, share_med)
    with ratio = log(unit / reference segment) (legs: (basitarsus + rest) / tibia; antennae: funiculus / scape) and
    share = basitarsus / (basitarsus + rest). None when the population holds fewer than 10 such rows."""
    if pop is None:
        return None
    from fitter_3d.antscan_registration.parts.limbrec.priors import KEYS, key_of

    A = pop.A
    k = key_of(without)
    if k in pop.names:
        A = np.delete(A, pop.names.index(k), 0)
    if limb[0] in "LR":
        ti, ba, ta = (KEYS.index(f"leg{limb[1]}_{s}") for s in ("tibia", "basitarsus", "tarsus"))
        ok = np.isfinite(A[:, [ti, ba, ta]]).all(1)
        if ok.sum() < 10:
            return None
        b, t = np.exp(A[ok, ba]), np.exp(A[ok, ta])
        q = np.log((b + t) / np.exp(A[ok, ti]))
        sh = b / (b + t)
        share = float(np.median(sh))
        share_sd = float(max(1.4826 * np.median(np.abs(sh - share)), 0.01))
    else:
        sc, fu = KEYS.index("scape"), KEYS.index("funiculus")
        ok = np.isfinite(A[:, [sc, fu]]).all(1)
        if ok.sum() < 10:
            return None
        q, share, share_sd = A[ok, fu] - A[ok, sc], None, None
    med = float(np.median(q))
    sd = float(max(1.4826 * np.median(np.abs(q - med)), 0.05))
    return dict(ratio_med=med, ratio_sd=sd, n=int(ok.sum()), share_med=share, share_sd=share_sd)


def state_dirs(states, name, jd, limbs_dir):
    """{state: limb product folder of that ensemble state} for the states of the joint product `jd`. `states`: the
    joint method's `states` folder or a list of candidates (<states>/<state>/final/limbs/<name>/limbs.{json,npz}).
    A candidate is used only when it REPRODUCES the limb product: every named limb's picked state must hold the very
    same centreline end. Empty dict when there is none (single-state products, no folder)."""
    ens = jd.get("ensemble") or {}
    kept = ens.get("kept") or ens.get("states") or []
    cands = [states] if isinstance(states, str) else list(states or [])
    if len(kept) < 2 or not limbs_dir:
        return {}
    try:
        meta = json.load(open(f"{limbs_dir}/limbs.json")).get("limbs") or {}
        zl = np.load(f"{limbs_dir}/limbs.npz")
    except Exception:  # noqa: BLE001
        return {}
    for sd in cands:
        if not sd or not os.path.isdir(str(sd)):
            continue
        out = {s: f"{sd}/{s}/final/limbs/{name}" for s in kept}
        if not all(os.path.isfile(f"{d}/limbs.npz") for d in out.values()):
            continue
        hit = n = 0
        for limb in LIMBS:
            st = (meta.get(limb) or {}).get("state")
            if st not in out or f"{limb}_X" not in zl.files or len(zl[f"{limb}_X"]) < 2:
                continue
            n += 1
            with np.load(f"{out[st]}/limbs.npz") as zs:
                if (
                    f"{limb}_X" in zs.files
                    and len(zs[f"{limb}_X"])
                    and np.allclose(zs[f"{limb}_X"][0], zl[f"{limb}_X"][0], atol=1e-3)
                ):
                    hit += 1
        if n and hit >= 0.95 * n:
            return out
    return {}


def specimen_profiles(name, envelope, limbs_dir, BL):
    """section profiles of every named limb of one specimen (the expensive part: loads the envelope)"""
    from fitter_3d.antscan_registration.parts.skelreg.scan import load_scan

    scan = load_scan(envelope, BL, assume_outer=True)
    out = {}
    for limb in LIMBS:
        q = read_limb(limbs_dir, limb) if limbs_dir else None
        out[limb] = None if q is None else limb_profile(scan, q[0], q[1], BL)
    return out


def specimen_facts(name, jd, limbs_dir, profiles, sdirs=None, pop=None, K=None):
    """Facts of every limb's unit of one specimen: chain_facts + the limb product's own words + the ensemble states +
    the partner limb + the population reference. jd: joint product dict (its usable joints are the ones with a
    position and confidence >= 0.3 that are not declared missing)."""
    from . import USABLE_CONF

    K = dict(K_TARSUS, **(K or {}))
    BL = float(jd["body_length_um"])
    js, cf = jd.get("joints_scan") or {}, jd.get("confidence") or {}
    miss = set((jd.get("completeness") or {}).get("missing_joints") or [])
    rec = recovered(jd)
    out = {}
    geo = {}
    for limb in LIMBS:
        names = limb_joints(limb)
        pos = {j: (None if js.get(j) is None else np.asarray(js[j], float)) for j in names}
        usable = {
            j: bool(
                pos[j] is not None
                and np.isfinite(pos[j]).all()
                and float(cf.get(j) or 0.0) >= USABLE_CONF
                and j not in miss
            )
            for j in names
        }
        q = read_limb(limbs_dir, limb) if limbs_dir else None
        if q is None:
            out[limb] = dict(limb=limb, ok=False, why="no named centreline", usable=usable)
            continue
        X, s, meta = q
        f = chain_facts(limb, X, s, (profiles or {}).get(limb), pos, usable, BL)
        f["usable"] = usable
        # 0.3: is this limb's own tarsal end observed in the joint product (then it can be an INDEPENDENT length
        # reference for its partner)? legs: basitarsus end and tip; antennae: the tip
        _, _, jm_, jt_ = unit_joints(limb)
        ends = [j for j in (jm_, jt_) if j is not None]
        f["tarsal_observed"] = bool(all(observed_in_product(j, usable, rec) for j in ends))
        f["lever_joints"] = [j for j in ends if (rec.get(j) or {}).get("kind") in (KIND_TIP, KIND_SPLIT)]
        f["lim_status"], f["lim_conf"] = meta.get("status"), meta.get("confidence")
        f["lim_missing"] = list(meta.get("missing") or [])
        f["lim_flags"] = [str(x) for x in (meta.get("flags") or [])]
        f["tip"] = ((profiles or {}).get(limb) or {}).get("tip")
        f["tip_xyz"] = X[0].tolist()
        geo[limb] = (X, s, pos, usable)
        # ensemble states: where does each state end this limb, and how long is its unit
        st = {}
        jr, jp, jm, jt = unit_joints(limb)
        for sname, d in (sdirs or {}).items():
            qs = read_limb(d, limb)
            if qs is None:
                st[sname] = None
                continue
            Xs, ss, ms = qs
            e = dict(tip_bl=float(np.linalg.norm(Xs[0] - X[0]) / BL), status=ms.get("status"))
            if f.get("ok"):
                a_, d_ = arc_of(Xs, ss, pos[jp])
                e.update(unit_arc=a_, d_prox_bl=d_ / BL)
            st[sname] = e
        f["states"] = st
        f["n_states"] = len(st)
        f["states_at_tip"] = int(sum(1 for e in st.values() if e is not None and e["tip_bl"] <= K["STATE_TIP_BL"]))
        out[limb] = f
    for limb, f in out.items():
        if not f.get("ok"):
            continue
        X, s, pos, usable = geo[limb]
        jr, jp, jm, jt = unit_joints(limb)
        ref = pop_reference(pop, limb, without=name)
        f["pop"] = ref
        # the split: the product's own usable basitarsus end, else the partner's share, else the population's
        g = out.get(partner_limb(limb)) or {}
        share, src, pwhy = None, None, []
        if jm is not None:
            if usable.get(jm):
                src = "joint"
            else:
                # 0.3: the partner's share only when the partner's own tarsus is observed in the product, its basitarsus
                # end lies on its centreline, its tip at its centreline's end, and its share is within POP_Z_STRONG
                # robust sd of the population's share; else the population's share
                if not (g.get("ok") and all(g["usable"].get(j) for j in unit_joints(partner_limb(limb))[1:])):
                    pwhy.append("partner tibia end / basitarsus end / tip not usable")
                else:
                    Xp, sp_, posp, _ = geo[partner_limb(limb)]
                    _, pp, pm, pt_ = unit_joints(partner_limb(limb))
                    a_ = float(np.linalg.norm(posp[pm] - posp[pp]))
                    b_ = float(np.linalg.norm(posp[pt_] - posp[pm]))
                    psh = a_ / (a_ + b_) if a_ + b_ > 0 else None
                    if psh is None:
                        pwhy.append("partner tarsus of zero length")
                    if not g.get("tarsal_observed"):
                        pwhy.append("partner basitarsus end or tip not observed in the product")
                    if g.get("d_split_joint_bl", 9) > K["PROX_ON_CL_BL"]:
                        pwhy.append("partner basitarsus end off its centreline")
                    if g.get("tip_joint_to_cl_tip_bl", 9) > K["TIP_JOINT_BL"]:
                        pwhy.append("partner tip joint away from its centreline's end")
                    if psh is not None and ref is not None and ref.get("share_sd"):
                        zs = (psh - ref["share_med"]) / ref["share_sd"]
                        if abs(zs) > K["POP_Z_STRONG"]:
                            pwhy.append(f"partner share {psh:.2f} is {zs:+.1f} robust sd from the population's")
                    if not pwhy:
                        share, src = psh, "partner share"
                if share is None and ref is not None and ref.get("share_med") is not None:
                    share, src = ref["share_med"], "population share"
        f["split_source"], f["split_share"], f["split_partner_refused"] = src, share, pwhy or None
        P = pos[jp]
        if jm is None:
            f["unit_len2"] = f["unit_chord"]
        elif src == "joint":
            f["unit_len2"] = float(np.linalg.norm(pos[jm] - P) + np.linalg.norm(X[0] - pos[jm]))
        elif share is not None:
            Q, aq = split_point(X, s, P, f["arc_prox"], share)
            f["unit_len2"] = float(np.linalg.norm(Q - P) + np.linalg.norm(X[0] - Q))
            f["split_xyz"], f["split_arc"] = Q.tolist(), aq
        else:
            f["unit_len2"] = None
        f["pop_z"] = None
        if ref is not None and f.get("ref_len") and f.get("unit_len2"):
            f["pop_z"] = float((np.log(f["unit_len2"] / f["ref_len"]) - ref["ratio_med"]) / ref["ratio_sd"])
    return out


def _tip_free(f, K):
    t = f.get("tip") or {}
    why = []
    if t.get("fwd_exit_r") is None or t["fwd_exit_r"] > K["FWD_EXIT_R"]:
        why.append("the material goes on beyond its last point")
    return why


def partner_reference(facts, limb, K):
    """the partner limb's unit as an INDEPENDENT length reference, or None: the partner's unit must be measured on its
    own centreline, end at a free tip that a strict majority of the ensemble states share (where there are states), not
    be longer than the population allows, and (0.3) its own tarsal end must be OBSERVED in the joint product (basitarsus
    end and tip, antenna: tip; product joints or recovered with a scan feature, never joints of this lever) with the
    product's tip at the centreline's end. A partner that is itself a candidate of the unit rule, or a unit this lever
    promoted, is therefore never a reference: two stumps cannot vouch for each other."""
    g = facts.get(partner_limb(limb)) or {}
    if not g.get("ok") or g.get("d_prox_bl", 9) > K["PROX_ON_CL_BL"] or _tip_free(g, K):
        return None
    if g.get("n_states", 0) >= 2 and g.get("states_at_tip", 0) < K["STATES_MIN"]:
        return None  # the partner's own end is one of two endings the states are split between
    if g.get("pop_z") is not None and g["pop_z"] > K["POP_Z_STRONG"]:
        return None
    if not g.get("tarsal_observed") or g.get("tip_joint_to_cl_tip_bl", 9) > K["TIP_JOINT_BL"]:
        return None  # the partner's tarsal end is not observed in the product: its length is no independent evidence
    return g


def decide_truncation(facts, K=None):
    """{limb: dict(testable, flag, reasons, evidence)}: does the limb END EARLY? Needs no annotation."""
    K = dict(K_TARSUS, **(K or {}))
    out = {}
    for limb, f in facts.items():
        ant = limb[0] == "A"
        if not f.get("ok"):
            out[limb] = dict(testable=False, flag=False, reasons=[], why=f.get("why"))
            continue
        cut, soft = (K["LR_CUT_ANT"], K["LR_SOFT_ANT"]) if ant else (K["LR_CUT_LEG"], K["LR_SOFT_LEG"])
        unit = "funiculus" if ant else "whole tarsus"
        refn = "scape" if ant else "tibia"
        t = f.get("tip") or {}
        blunt = t.get("taper_r") is not None and t["taper_r"] < K["BLUNT_R"]
        reasons = []
        ev = dict(
            blunt=bool(blunt), taper_r=t.get("taper_r"), pop_z=f.get("pop_z"), lr=None, partner=False, states_longer=[]
        )
        tf = _tip_free(f, K)
        if tf:
            reasons.append("the centreline stops inside the limb (" + "; ".join(tf) + ")")
        g = partner_reference(facts, limb, K)
        confirmed = False  # a partner of the same length (within the soft cut) vouches for this limb's length
        if g is not None:
            lr = float(np.log(f["unit_arc"] / g["unit_arc"]))
            ev.update(lr=lr, partner=True)
            confirmed = abs(lr) <= soft
            if lr < -cut:
                reasons.append(f"{unit} {np.exp(lr):.2f}x its partner's (ends early, or the {refn} end is misplaced)")
            elif lr < -soft and blunt:
                reasons.append(f"{unit} {np.exp(lr):.2f}x its partner's and the tip is blunt")
        z = f.get("pop_z")
        ev["pop_low_pair_agrees"] = False
        if z is not None:
            if z < -K["POP_Z_STRONG"] and confirmed:
                # 0.3: far below the population, but an independent partner of the same length vouches for it: a pair
                # that agrees with itself is anatomy more often than two identical breaks (not flagged on this alone)
                ev["pop_low_pair_agrees"] = True
            elif z < -K["POP_Z_STRONG"]:
                reasons.append(f"{unit} / {refn} is {abs(z):.1f} robust sd below the population")
            elif not confirmed and blunt and z < -K["POP_Z_SOFT"]:
                reasons.append(
                    f"{unit} / {refn} is {abs(z):.1f} robust sd below the population, the tip is blunt and no partner of the same length vouches for it"
                )
        longer = [
            s
            for s, e in (f.get("states") or {}).items()
            if e is not None
            and e.get("unit_arc") is not None
            and e.get("d_prox_bl", 9) <= K["PROX_ON_CL_BL"]
            and e.get("tip_bl", 0) > K["STATE_TIP_BL"]
            and np.log(max(e["unit_arc"], 1e-9) / f["unit_arc"]) > K["STATE_LONGER"]
        ]
        ev["states_longer"] = longer
        ev["states_at_tip"] = f.get("states_at_tip")
        if longer and f.get("states_at_tip", 0) < K["STATES_MIN"]:
            reasons.append(
                f"no majority of the ensemble states ends the limb here ({f.get('states_at_tip', 0)} of {f.get('n_states')}), and state(s) {', '.join(longer)} trace it farther"
            )
        out[limb] = dict(testable=True, flag=bool(reasons), reasons=reasons, evidence=ev)
    return out


def tip_evidence(f, has_tip_joint, K):
    """What is missing for the limb's tip to count as VERIFIED on the scan surface (rules U1 .. U7 of the design):
    list of reasons, empty when the tip is verified. has_tip_joint: the joint product holds a usable tip joint, which
    must then lie at the centreline's end."""
    why = []
    t = f.get("tip") or {}
    if f.get("lim_status") != "path":
        why.append(f"the limb's centreline is not traced to an end (status {f.get('lim_status')})")
    if f.get("d_prox_bl", 9) > K["PROX_ON_CL_BL"]:
        why.append(f"the tibia end lies {100 * f['d_prox_bl']:.1f} % BL off the limb's centreline")
    if f.get("section_share", 0) < K["SECTION_MIN"] or f.get("section_gap_bl", 9) > K["SECTION_GAP_BL"]:
        why.append(
            f"no continuous tube between tibia end and tip (sections {f.get('section_share', 0):.2f}, gap {100 * f.get('section_gap_bl', 0):.1f} % BL)"
        )
    why += ["tip: " + w for w in _tip_free(f, K)]
    if t.get("gap_r") is not None and t["gap_r"] < K["AIR_GAP_R"]:
        why.append(f"tip: only {t['gap_r']:.1f} local radii of air beyond it (a contact)")
    if f.get("n_states", 0) < K["STATES_MIN"]:
        why.append("no ensemble states to confirm the tip")
    elif f.get("states_at_tip", 0) < K["STATES_MIN"]:
        why.append(f"only {f.get('states_at_tip', 0)} of {f.get('n_states')} ensemble states end the limb at this tip")
    if has_tip_joint and f.get("tip_joint_to_cl_tip_bl", 9) > K["TIP_JOINT_BL"]:
        why.append(
            f"the product's tip joint lies {100 * f['tip_joint_to_cl_tip_bl']:.1f} % BL from the centreline's end"
        )
    return why


def decide_unit(limb, facts, trunc, K=None):
    """Tarsus as a unit for one LEG whose tibia end is usable and whose basitarsus end and / or tip is not.
    -> dict(candidate, accept, reasons, need_tip, need_split, tip_xyz, split_xyz, split_source, verified_by)."""
    K = dict(K_TARSUS, **(K or {}))
    f = facts.get(limb) or {}
    jr, jp, jm, jt = unit_joints(limb)
    us = f.get("usable") or {}
    out = dict(candidate=False, accept=False, reasons=[], need_tip=False, need_split=False)
    if limb[0] not in "LR" or not us.get(jp) or (us.get(jm) and us.get(jt)):
        return out
    out.update(candidate=True, need_tip=not us.get(jt), need_split=not us.get(jm))
    why = out["reasons"]
    if not f.get("ok"):
        why.append(f.get("why") or "no facts")
        return out
    why += tip_evidence(f, bool(us.get(jt)), K)
    tr = (trunc or {}).get(limb) or {}
    if tr.get("flag"):
        why += ["truncation test: " + r for r in tr["reasons"]]
    lw, ref = length_check(limb, facts, trunc, K)
    why += lw
    if out["need_split"] and f.get("split_xyz") is None:
        why.append("no split estimate (no partner tarsus, no population share)")
    out["accept"] = not why
    if out["accept"]:
        out.update(
            tip_xyz=f["tip_xyz"],
            split_xyz=f.get("split_xyz"),
            split_source=f.get("split_source"),
            split_share=f.get("split_share"),
            verified_tip=["tube", KIND_TIP_LABEL, "free end", f"{f['states_at_tip']} of {f['n_states']} states", ref],
            unit_arc_um=f["unit_arc"],
            unit_len2_um=f.get("unit_len2"),
        )
    return out


def length_check(limb, facts, trunc, K):
    """U9, the length of a promoted whole tarsus (0.3): reasons against it (empty = passes) and the reference used.
    Needs an INDEPENDENT partner (partner_reference: its own tarsus observed in the joint product) that is not itself
    flagged by the truncation test; the unit may not be longer than that partner by more than LR_CUT_LEG (shorter by
    more is the truncation test's job), and its whole tarsus / tibia must lie within POP_Z_STRONG robust sd of the
    population, always. The population alone is no reference for a promotion: its spread (3 robust sd = 33 to 43 %
    of the length) cannot see a tarsus that lost its last fifth."""
    f = facts.get(limb) or {}
    why = []
    g = partner_reference(facts, limb, K)
    if g is None:
        why.append(
            "no independent length reference: the partner leg's own tarsus is not observed in the joint product, or the partner is no reference"
        )
    else:
        if ((trunc or {}).get(partner_limb(limb)) or {}).get("flag"):
            why.append("the partner leg is flagged by the truncation test: no length reference")
        if f.get("unit_arc") and g.get("unit_arc"):
            lr = float(np.log(f["unit_arc"] / g["unit_arc"]))
            if lr > K["LR_CUT_LEG"]:
                why.append(f"whole tarsus {np.exp(lr):.2f}x its partner's (longer: the path may run onto another limb)")
    z = f.get("pop_z")
    if z is None:
        why.append("no population check of the length (no tibia length)")
    elif abs(z) > K["POP_Z_STRONG"]:
        why.append(f"whole tarsus / tibia {z:+.1f} robust sd from the population")
    return why, ("partner length" if g is not None else None)


# ------------------------------------------------------------------------------------------------ pipeline: evidence
def check_K(K):
    """the lever's constants a user may override with --K (unknown keys are told apart by the caller)"""
    return {k: v for k, v in (K or {}).items() if k in K_TARSUS}


def profiles_cached(out, name, envelope, limbs_dir, BL, force=False):
    """section profiles of one specimen, cached in OUT/evidence_tarsus/<name>.json with a signature of the envelope,
    the limb product, the geometry constants and this module's version (they depend on nothing else)."""
    from . import steps as ST

    p, sp = f"{out}/evidence_tarsus/{name}.json", f"{out}/evidence_tarsus/{name}.sig"
    sig = ST.signature(
        step="tarsus-profiles",
        version=PROFILE_VERSION,
        geom=GEOM,
        envelope=ST.file_hash(envelope),
        limbs=[ST.file_hash(f"{limbs_dir}/limbs.json"), ST.file_hash(f"{limbs_dir}/limbs.npz")] if limbs_dir else None,
    )
    if not force and os.path.isfile(p) and ST.read_sig(sp) == sig:
        return json.load(open(p))["limbs"]
    profs = specimen_profiles(name, envelope, limbs_dir, BL)
    ST.jdump(dict(name=name, version=PROFILE_VERSION, BL=BL, limbs=profs), p, indent=None)
    ST.write_sig(sp, sig)
    return profs


def _slim(f):
    """facts of one limb without the bulky parts (for logs and the status json)"""
    return {k: v for k, v in f.items() if k not in ("usable",)}


def evaluate(name, out, jfile, limbs_dir, envelope, states, priors=None, K=None, force=False):
    """facts + truncation test + unit decisions of one specimen from its joint product file. Returns dict(facts,
    truncation, unit, n_states)."""
    jd = json.load(open(jfile))
    BL = float(jd["body_length_um"])
    profs = profiles_cached(out, name, envelope, limbs_dir, BL, force=force) if limbs_dir else {}
    sd = state_dirs(states, name, jd, limbs_dir)
    facts = specimen_facts(name, jd, limbs_dir, profs, sd, population(priors), K)
    trunc = decide_truncation(facts, K)
    unit = {L: decide_unit(L, facts, trunc, K) for L in LIMBS if L[0] in "LR"}
    return dict(facts=facts, truncation=trunc, unit=unit, n_states=len(sd), jd=jd)


# ------------------------------------------------------------------------------------------- pipeline: the status step
def status_one(job):
    """facts and truncation test of one specimen for the status step (worker). -> (name, result dict or None, error)"""
    import traceback

    name, A, T = job
    try:
        from fitter_3d.antscan_registration.parts.rs import io as rio

        from . import steps as ST

        jf = ST.find_joint_file(A["joints_dir"], name)
        ld = rio.limbs_dir(A["limbs_dir"], name) if A.get("limbs_dir") else None
        if jf is None or ld is None:
            return name, None, "no joint product or no limb product"
        ev = evaluate(
            name,
            A["out"],
            jf,
            ld,
            rio.envelope(A["env_tmpl"], name),
            T.get("states"),
            T.get("priors"),
            T.get("K"),
            force=bool(A.get("force")),
        )
        rec = ((ev["jd"].get("recovery") or {}).get("joints")) or {}
        return (
            name,
            dict(
                facts={L: _slim(f) for L, f in ev["facts"].items()},
                truncation=ev["truncation"],
                n_states=ev["n_states"],
                kinds={j: v.get("kind") for j, v in rec.items()},
                units_added=(ev["jd"].get("tarsus_unit") or {}).get("units") or {},
            ),
            None,
        )
    except Exception as e:  # noqa: BLE001
        return name, None, f"{type(e).__name__}: {e} | {traceback.format_exc(limit=3)[-500:]}"


def status_fail(job, msg):
    return job[0], None, msg


def seg_hook(tres, measurable=(0, 1, 2)):
    """the truncation test as a segment rule of rs.status.decide_one: a flagged limb's tarsal segments (basitarsus and
    rest of the tarsus; antenna: the funiculus) go from measurable to 3 (review) with the reason; a segment that is
    not measurable keeps its code and gets the reason appended."""

    def hook(seg, E):
        pre = (tres or {}).setdefault("preflag", {}) if tres is not None else {}
        for limb, t in ((tres or {}).get("truncation") or {}).items():
            if not t.get("flag"):
                continue
            jr, jp, jm, jt = unit_joints(limb)
            why = "limb ends early (truncation test): " + "; ".join(t["reasons"])
            for s in (jp, jm) if jm is not None else (jp,):
                if s not in seg:
                    continue
                c, w = seg[s]
                pre[s] = int(c)  # the code before the flag (the grade's shape check judges the segment as before)
                seg[s] = [3, [why] + list(w)] if c in measurable else [c, list(w) + [why]]

    return hook


def advisory_hook(tres):
    """C1a (regpipe-2.1-exp): C1's segment rule run as ADVICE at the place where C1's hook runs (rs.status.decide_one
    seg_hook). It records, for every tested limb, the code each of its tarsal segments has there (tres['advisory_at']);
    the segments C1 would send to review are those of a flagged limb with a measurable code. It changes nothing."""

    def hook(seg, E):
        at = (tres or {}).setdefault("advisory_at", {}) if tres is not None else {}
        for limb in (tres or {}).get("truncation") or {}:
            jr, jp, jm, jt = unit_joints(limb)
            for s in (jp, jm) if jm is not None else (jp,):
                if s in seg:
                    at[s] = int(seg[s][0])

    return hook


ADVISORY_COLUMNS = [
    "name",
    "specimen_class",
    "limb",
    "verdict",
    "testable",
    "segments",
    "codes_at_test",
    "would_review",
    "reasons",
    "lr_partner",
    "partner_reference",
    "pop_z",
    "pop_low_pair_agrees",
    "blunt",
    "taper_r",
    "states_at_tip",
    "n_states",
    "states_longer",
    "why_untestable",
]


def verdict_of(t):
    """'flag' / 'pass' / 'untestable' of one limb's truncation result"""
    return "flag" if t.get("flag") else ("pass" if t.get("testable") else "untestable")


def advisory_block(tres, K=None, measurable=(0, 1, 2)):
    """C1a: the status json block `truncation_advisory` of one specimen: per limb C1's verdict (decide_truncation, the
    same result C1's status block records), its evidence and reasons, the tarsal segments' codes where C1's hook would
    act, and the segments C1 would send to review. No code of the status is changed by any of it."""
    tr = (tres or {}).get("truncation") or {}
    at = (tres or {}).get("advisory_at") or {}
    out = {}
    for limb in LIMBS:
        if limb not in tr:
            continue
        t = tr[limb]
        jr, jp, jm, jt = unit_joints(limb)
        segs = [s for s in ((jp, jm) if jm is not None else (jp,)) if s in at]
        out[limb] = dict(
            testable=t.get("testable"),
            flag=bool(t.get("flag")),
            verdict=verdict_of(t),
            reasons=t.get("reasons"),
            evidence=t.get("evidence"),
            why=t.get("why"),
            segments={s: at[s] for s in segs},
            would_review=[s for s in segs if t.get("flag") and at[s] in measurable],
        )
    return dict(
        version=VERSION,
        mode="advisory (C1a): computed as C1 computes it; no segment code, class, length or flag is changed",
        K=dict(K_TARSUS, **(K or {})),
        n_states=(tres or {}).get("n_states"),
        truncation=out,
        n_flags=int(sum(1 for v in out.values() if v["flag"])),
        n_would_review=int(sum(len(v["would_review"]) for v in out.values())),
        facts=(tres or {}).get("facts"),
    )


def advisory_rows(name, cls, block):
    """rows of truncation_advisory.csv for one specimen (one per tested limb; ADVISORY_COLUMNS)"""
    rows = []
    for limb, v in ((block or {}).get("truncation") or {}).items():
        ev = v.get("evidence") or {}
        rows.append(
            dict(
                name=name,
                specimen_class=cls,
                limb=limb,
                verdict=v["verdict"],
                testable=v.get("testable"),
                segments=" ".join(v["segments"]),
                codes_at_test=" ".join(str(c) for c in v["segments"].values()),
                would_review=" ".join(v["would_review"]),
                reasons=" | ".join(v.get("reasons") or []),
                lr_partner=ev.get("lr"),
                partner_reference=ev.get("partner"),
                pop_z=ev.get("pop_z"),
                pop_low_pair_agrees=ev.get("pop_low_pair_agrees"),
                blunt=ev.get("blunt"),
                taper_r=ev.get("taper_r"),
                states_at_tip=ev.get("states_at_tip"),
                n_states=(block or {}).get("n_states"),
                states_longer=" ".join(ev.get("states_longer") or []),
                why_untestable=v.get("why"),
            )
        )
    return rows


def shape_segments(seg, tres):
    """the segments as the grade's antenna-shape check (M5) should judge them: with the code each truncation-flagged
    segment had BEFORE the flag. 0.3: a truncation flag must not raise a specimen's class by taking a crumpled
    registered segment out of that check (seen: a broken funiculus, partial -> model grade)."""
    pre = (tres or {}).get("preflag") or {}
    return {k: ([pre[k]] + list(v[1:]) if k in pre else v) for k, v in seg.items()}


def unit_status(limb, seg, tres, E, jtol, K=None, measurable=(0, 1, 2)):
    """status of one leg's whole tarsus as ONE unit, from the final segment codes: dict(status measurable / review /
    unregistered, split observed / estimated (...), tip observed / lever, reasons, length reference).
    measurable: both tarsal segments are measurable by the unchanged rules and no joint of this lever is involved; OR
    the only joints of the tarsus that are not observed are the lever's verified tip and / or an estimated basitarsus
    end (the lever's split, or a basitarsus end the recovery step accepted without a scan feature), the tibia end is
    observed, the registration's markers sit on tibia end and tip, the tip is verified on the scan surface
    (tip_evidence), the truncation test does not flag the limb, the length passes U9 (length_check: an independent
    partner, not flagged, and the population), and (0.3) the partner's two tarsal segments are measurable in this very
    status (its own registration of the tarsus is measurable, so its length is evidence)."""
    K = dict(K_TARSUS, **(K or {}))
    jr, jp, jm, jt = unit_joints(limb)
    cb, cr = seg[jp][0], seg[jm][0]
    kinds = (tres or {}).get("kinds") or {}
    trs = (tres or {}).get("truncation") or {}
    tr = trs.get(limb) or {}
    added = ((tres or {}).get("units_added") or {}).get(limb) or {}
    facts = (tres or {}).get("facts") or {}
    f = facts.get(limb) or {}
    rec = E.get("recovered_joints") or {}
    rj = rec.get(jm)
    out = dict(
        codes=[int(cb), int(cr)],
        split="observed",
        tip="observed",
        status=None,
        reasons=[],
        truncation_flag=bool(tr.get("flag")),
        length_reference=None,
    )
    est = rj is not None and not _observed_end(E, jm)  # the basitarsus end is a recovered joint without a scan feature
    lever_tip = (rec.get(jt) or {}).get("kind") == KIND_TIP
    lever_any = lever_tip or (rj or {}).get("kind") == KIND_SPLIT
    if est:
        src = (
            added.get("split_source")
            if kinds.get(jm) == KIND_SPLIT
            else "recovery step: " + ", ".join(v for v in (rj.get("verified_by") or []) if v != "tube")
        )
        out["split"] = f"estimated ({src})"
    if lever_tip:
        out["tip"] = "verified by the lever on the scan surface"
    if cb in measurable and cr in measurable and not lever_any:
        out["status"] = "measurable"
        out["reasons"] = ["basitarsus and rest of the tarsus measurable"]
        return out
    if 4 in (cb, cr):
        out["status"] = "unregistered"
        out["reasons"] = [seg[s][1][0] for s in (jp, jm) if seg[s][0] == 4]
        return out
    es = E.get("segments") or {}
    on = (
        es.get(jp, {}).get("dmark_b") is not None
        and es[jp]["dmark_b"] <= jtol
        and es.get(jm, {}).get("dmark_c") is not None
        and es[jm]["dmark_c"] <= jtol
    )
    tip_ok = _observed_end(E, jt) or lever_tip
    if (est or lever_tip) and cb in (0, 1, 2, 7) and cr in (0, 1, 2, 7) and _observed_end(E, jp) and tip_ok:
        why = []
        if not on:
            why.append("the registration's markers do not sit on tibia end and tip")
        if tr.get("flag"):
            why.append("truncation flag")
        if not f.get("ok"):
            why.append("tip not verified: " + str(f.get("why") or "no facts"))
        else:
            why += ["tip not verified: " + w for w in tip_evidence(f, True, K)]
            lw, ref = length_check(limb, facts, trs, K)
            why += ["length: " + w for w in lw]
            out["length_reference"] = ref
            pl = partner_limb(limb)
            _, pp, pm, _ = unit_joints(pl)
            pc = [seg.get(pp, [4])[0], seg.get(pm, [4])[0]]
            if not all(c in measurable for c in pc):
                why.append(
                    f"length: the partner leg's tarsal segments are not measurable in this status (codes {pc[0]}, {pc[1]})"
                )
        if not why:
            out["status"] = "measurable"
            out["reasons"] = [
                "tibia end usable, tip verified on the scan surface, length checked against an independent partner and the population; "
                + ("the split into basitarsus and rest is estimated" if est else "the tip was placed by the lever")
            ]
            return out
        out["status"] = "review"
        out["reasons"] = why
        return out
    out["status"] = "review"
    out["reasons"] = [seg[s][1][0] for s in (jp, jm) if seg[s][0] not in measurable] or [
        "a joint of the tarsus is estimated"
    ]
    return out


def _observed_end(E, j):
    """a joint that is a product joint, or a recovered joint with a scan feature (rs.status.recovered_is_observed).
    0.3: the lever's own tip is NOT counted here (it carries no 'scan feature'); unit_status treats it explicitly."""
    r = (E.get("recovered_joints") or {}).get(j)
    return r is None or ("scan feature" in (r.get("verified_by") or []) and r.get("kind") not in (KIND_TIP, KIND_SPLIT))


UNIT_FLAG = {"measurable": 0, "review": 1, "unregistered": 2}


def status_block(d, E, tres, jtol, unit_rule, K=None):
    """the lever's block of the status json of one specimen: the truncation test per limb, the whole tarsus as a unit
    per leg, and the chain level when the tarsus counts as one unit (`chain_level_units`; the chain levels of
    rs.status are not changed). d: the decision of rs.status.decide_one (after the segment hook)."""
    seg = d["segments"]
    tr = (tres or {}).get("truncation") or {}
    units, lev = {}, {}
    for limb in LIMBS:
        ch = chain_of(limb)
        c = d["chains"][ch]
        lev[ch] = c["level"]
        if limb[0] in "LR":
            u = unit_status(limb, seg, tres, E, jtol, K)
            f = ((tres or {}).get("facts") or {}).get(limb) or {}
            u["unit_arc_um"], u["pop_z"] = f.get("unit_arc"), f.get("pop_z")
            units[limb] = u
            if all(x in (0, 1, 2) for x in c["codes"][:3]) and u["status"] == "measurable":
                lev[ch] = "measurable"
    return dict(
        version=VERSION,
        unit_rule=bool(unit_rule),
        K=dict(K_TARSUS, **(K or {})),
        n_states=(tres or {}).get("n_states"),
        truncation={
            L: dict(
                testable=t.get("testable"),
                flag=t.get("flag"),
                reasons=t.get("reasons"),
                evidence=t.get("evidence"),
                why=t.get("why"),
            )
            for L, t in tr.items()
        },
        units=units,
        chain_level_units=lev,
        n_truncation_flags=int(sum(1 for t in tr.values() if t.get("flag"))),
        n_units_split_estimated=int(
            sum(1 for u in units.values() if u["status"] == "measurable" and u["split"] != "observed")
        ),
        n_units_tip_lever=int(
            sum(1 for u in units.values() if u["status"] == "measurable" and u.get("tip", "observed") != "observed")
        ),
        legs_measurable_units=int(sum(1 for ch, v in lev.items() if ch.startswith("l_") and v == "measurable")),
        chains_measurable_units=int(sum(1 for v in lev.values() if v == "measurable")),
        facts=(tres or {}).get("facts"),
    )


def extra_columns():
    """columns the lever appends to the morphometrics tables (after every column of rs.morpho.columns()): the
    two-chord unit length and its left / right difference (0.2), then (0.3) the unit's centreline arc and its left /
    right difference"""
    return (
        [f"leg{k}{s}_tarsus_unit_len" for k in "123" for s in "lr"]
        + [f"lr_leg{k}_tarsus_unit_len_reldiff" for k in "123"]
        + [f"leg{k}{s}_tarsus_unit_arc" for k in "123" for s in "lr"]
        + [f"lr_leg{k}_tarsus_unit_arc_reldiff" for k in "123"]
    )


def add_measures(row, flags, block):
    """leg<k><s>_tarsus_unit_len = tibia end -> basitarsus end -> tip on the registered mesh (the value of
    leg<k><s>_tarsus_len) with the flag of the UNIT: 0 the whole tarsus is measurable (its split may be estimated),
    1 review, 2 not available. leg<k><s>_tarsus_unit_arc (0.3) = the limb centreline's arc from its end to the point
    nearest the tibia end joint (scan frame, um; it follows a curled tarsus, which two chords cut short), same flag.
    Existing columns are not touched."""
    units = (block or {}).get("units") or {}
    for limb, u in units.items():
        k, s = limb[1], limb[0].lower()
        for key, v in (
            (f"leg{k}{s}_tarsus_unit_len", row.get(f"leg{k}{s}_tarsus_len", float("nan"))),
            (f"leg{k}{s}_tarsus_unit_arc", u.get("unit_arc_um")),
        ):
            ok = v is not None and np.isfinite(v)
            row[key] = float(v) if ok else float("nan")
            flags[key] = UNIT_FLAG[u["status"]] if ok else 2
    for k in "123":
        for m in ("len", "arc"):
            a, b, key = f"leg{k}l_tarsus_unit_{m}", f"leg{k}r_tarsus_unit_{m}", f"lr_leg{k}_tarsus_unit_{m}_reldiff"
            va, vb = row.get(a, float("nan")), row.get(b, float("nan"))
            if np.isfinite(va + vb) and va + vb > 0:
                row[key], flags[key] = float(2 * (va - vb) / (va + vb)), int(max(flags.get(a, 2), flags.get(b, 2)))
            else:
                row[key], flags[key] = float("nan"), 2
    for c in extra_columns():
        row.setdefault(c, float("nan"))
        flags.setdefault(c, 2)
