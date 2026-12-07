"""E_honesty (regpipe-2.0-exp-E_honesty, EXPLORATORY): two honesty checks of MEASURABLE limb segments in the status
step. Both are OFF by default (K['HONESTY'] None); with them off nothing in this module is called and the status is
regpipe-1.1's bit for bit.

E1  joint on its own centreline. A segment that is measurable because both its joints are usable and its markers sit
    on them (joint-supported, code 0 / 2) goes to review (code 3) when one of its two joints lies farther than
    K['E1_OFF_BL'] (share of BL) from its own limb's traced centreline (limb product). Beyond the TIP end of the line
    (rules 0.3): a joint of the joint method (not recovered) beyond the tip of a line traced to the tip ('path') is off
    the limb when it lies farther than K['E1_TIP_BL'] from the traced tip; a recovered joint there, and any joint beyond
    the end of a PARTIAL line, cannot be checked (no evidence) and is left alone.
E2  position along the limb (tests L length, A articulation, T tip; see apply_e2). Every measurable segment whose two
    end markers lie on the traced centreline has an arc length (arc between the markers' foot points). A joint between
    two such segments splits the limb at a share t = proximal arc / (proximal + distal arc). The split is compared with
    (a) the same split of the mirror limb and (b) a population reference of splits for that joint (built from scans
    without annotation, shipped in antscan_registration/data/honesty_reference.json). The end joints use the end segment's share of
    the limb: the coxa base (coxa / (coxa + femur + tibia)), the leg tip (tarsus rest / (tibia + basitarsus + tarsus
    rest)); the antenna is tested at the scape-funiculus joint (scape / (scape + funiculus)). Nothing is deleted or
    moved; a review reason names the joint, the split and both references.

Rules 0.3 (after the adversarial review of 0.2): E1 judges joint-method joints beyond the traced tip (E1_TIP); the
split of the TESTED limb may read a neighbouring segment that the status already sent to review when its markers lie
on the line (E2_SPLIT_REVIEW); the L test sends a neighbouring segment to review only when its own arc also disagrees
with its mirror segment's arc by more than the tolerance (E2_L_SEGMIRROR); the A test's corroboration needs a mirror
lean when the mirror joint is itself confirmed by an articulation feature (E2_A_MIRROR); E2's "marker on the line"
gate has its own constant (E2_ON_BL), so that E1_OFF_BL moves E1 only. Each rule has a switch (default on) so that
0.2 can be reproduced (all four False).

Evidence (cheap, computed from the evidence dict, the joint product and the limb product; cached with the evidence or
added to cached evidence like the kink diagnostics): per limb joint the perpendicular distance of the joint and of its
registration marker to the own centreline, the foot points' arc positions, whether a foot is beyond an end; per
segment the arc length between its markers' foot points.
Nothing here reads truth, names or taxonomy.
"""

import json
import os

import numpy as np

from fitter_3d.antscan_registration.parts import cover04 as CV

VERSION = "honesty-0.3"
# constants of the two checks; None = check off. Set from data without annotation (notes/DESIGN.md of the lever).
HONESTY_K = dict(
    HONESTY=None,  # None / "off" | "e1" | "e2" | "all"
    E1_OFF_BL=None,  # E1: a joint farther than this share of BL from its own traced centreline is off its limb
    #     (None: the reference file's e1_off_bl)
    E1_TIP=None,  # E1 beyond the traced tip (0.3): True (None = default) judges a joint of the joint method
    #     beyond the tip end of a 'path' line by its distance from the traced tip; False = 0.2
    E1_TIP_BL=None,  # E1 beyond the traced tip: distance from the traced tip (share of BL) beyond which such a
    #     joint is off its limb (None: the reference's e1_tip_bl = e1_off_bl)
    E2_ON_BL=None,  # E2: a marker lies on its line (its segment's arc is usable) within this share of BL (None:
    #     the reference's e2_on_bl = e1_off_bl; NOT moved by E1_OFF_BL)
    E2_SPLIT_REVIEW=None,  # E2 (0.3): True (None = default): the split of the tested limb may read a neighbouring
    #     segment already in review (code 3) whose markers lie on the line; False = 0.2
    E2_L_SEGMIRROR=None,  # E2 L (0.3): True (None = default): a failing joint sends a neighbouring segment to review
    #     only when that segment's arc differs from its mirror segment's arc by more than the
    #     tolerance (where the mirror segment is measurable); False = 0.2 (both neighbours)
    E2_A_MIRROR=None,  # E2 A (0.3): True (None = default): where the mirror joint has a split AND an articulation
    #     feature within the window, the corroboration must be a mirror lean; False = 0.2;
    #     "strict" (the review's literal proposal, reported only): a mirror lean wherever the
    #     mirror has a split
    E2_Z=None,  # E2: population spreads beyond which a split disagrees (None: the reference's e2_z)
    E2_TOL_BL=None,  # E2: smallest deviation along the limb (share of BL) that counts (None: the reference's
    #     e2_tol_bl = the E1 distance: the same tolerance along the limb as across it)
    E2_MODE=None,  # E2 length test: "mirror" (None = default: mirror AND population must disagree and this
    #      side is the one farther from the population; no length verdict without a mirror)
    #      | "both" (as mirror; the population alone where the mirror has no split) | "either"
    E2_FEAT_BL=None,  # E2: an articulation feature counts when it lies within this share of BL of the joint's
    #     marker (None: the reference's e2_feat_bl = half the tolerance)
    E2_TESTS=None,  # E2: which tests, a string out of "L" (length), "A" (articulation), "T" (tip); None: "LAT"
    E2_A_END_BL=None,  # E2 A: no articulation verdict for a marker nearer than this share of BL to an end of its
    #     polyline (None: the reference's e2_a_end_bl = 0.03, the detector's own window)
    E2_A_CORROB=None,  # E2 A: True (None = the reference's e2_a_corrob, True) = the articulation test fails a joint
    #     only when its split also leans off by half the tolerance (population or mirror)
    E2_REFERENCE=None,  # E2: path of the reference file (None: antscan_registration/data/honesty_reference.json)
    HONESTY_TRUST=None,  # which checks read only centrelines the status trusts (conf >= LIMB_TRUST, no
    # approaches_disagree): "" none, "e2" the E2 tests, "all" (None = default) E1 and E2
    E1_BASE_ROUTE=None,  # E1 on a coxa base that the joint method's BASE-ROUTE option moved (INTEG-3): True (None =
    #     default) judges it by the route evidence (E1_BR_ROOT_BL, E1_BR_SHORT) instead of its distance from the traced
    #     centreline; False = the centreline test. Acts only on products with a BASE-ROUTE record (no production product
    #     has one), so with that joint option off nothing changes.
    E1_BR_ROOT_BL=None,  # E1 base route: a moved base farther than this share of BL from the root end of its limb's
    #     traced centreline is off its limb (None: 0.10)
    E1_BR_SHORT=None,  # E1 base route: a moved base whose coxa (base -> tr) is shorter than this share of the coxa
    #     ALONG's base gave has collapsed onto the trochanter (None: 0.5)
)
# E1 for BASE-ROUTE bases (INTEG-3). The traced centreline of a leg ends where it touches the opened trunk core and then
# runs straight towards the core's centroid, so its proximal part is not a centreline of the coxa: a base at the coxa's
# proximal junction lies off it by 3-6 % BL (development scan with an annotated front base: the moved base 0.75 % BL from
# the annotation, 4.2 % BL off the line). The rule judges such a base by what moved it: the neck of a medial route that
# starts at tr inside the limb lies within about one coxa length beyond the line's root end, and does not shorten the
# coxa to a stub. On 38 moved front bases of 61 production and development scans (renders of the scan surface) every
# base with a usable confidence sat at or near the coxa's proximal junction, 1.2-6.9 % BL from the root end and at
# least 0.66 of ALONG's coxa; the two bad placements had confidences below 0.06 (one 20 % BL off on the head, one
# collapsed onto the trochanter at 0.39).
BR_ROOT_BL = 0.10
BR_SHORT = 0.5
LEGJ = ("co", "tr", "fe", "ti", "ta", "pt")
ANTJ = ("an_1", "an_2", "an_3")


def on(K, which):
    h = (K or {}).get("HONESTY")
    return h not in (None, "off") and (h == "all" or h == which)


def chain_joints(ch):
    """joint names of a status chain (l_1_l, an_r, ...), proximal first"""
    if ch.startswith("an_"):
        s = ch[-1]
        return [f"{a}_{s}" for a in ANTJ]
    k, s = ch.split("_")[1], ch.split("_")[2]
    return [f"l_{k}_{j}_{s}" for j in LEGJ]


def track(lim, x):
    """foot point of x on the traced centreline lim (CV.load_limbs record; X tip first): distance d (um), arc s of the
    foot from the tip (um, along the polyline), end = 0 foot inside the polyline, 1 beyond the tip end, 2 beyond the
    root end, and the overshoot beyond that end (um)."""
    X = lim["X"]
    A, B = X[:-1], X[1:]
    AB = B - A
    L2 = np.maximum((AB * AB).sum(1), 1e-12)
    t = ((x - A) * AB).sum(1) / L2
    tc = np.clip(t, 0.0, 1.0)
    P = A + tc[:, None] * AB
    d = np.linalg.norm(P - x, axis=1)
    i = int(np.argmin(d))
    L = np.sqrt(L2)
    cum = np.r_[0.0, np.cumsum(L)]
    s = float(cum[i] + tc[i] * L[i])
    end, over = 0, 0.0
    if i == 0 and t[0] < 0:
        end, over = 1, float(-t[0] * L[0])
    elif i == len(A) - 1 and t[i] > 1:
        end, over = 2, float((t[i] - 1) * L[i])
    return dict(d=float(d[i]), s=s, end=end, over=over, arc=float(cum[-1]))


FEAT_ON = 0.5  # the recovery step's threshold (limbrec.chainfit.FEAT_ON): a node with a feature score at least this
# is an articulation feature (a bend of the centreline or a radius minimum)


def centreline_features(lim, BL):
    """articulation features of a traced centreline, computed exactly as the recovery step computes them
    (limbrec.chainfit: polyline resampled at STEP_BL, smoothed, `features` = max(bend score, radius-minimum score)),
    with the limb product's own radius profile (the scan is not loaded here). -> (arc of the nodes from the tip, um;
    feature score per node) or None"""
    from fitter_3d.antscan_registration.parts.limbrec import chainfit

    if lim is None or len(lim["X"]) < 2:
        return None
    Q, a = chainfit.resample(lim["X"], chainfit.STEP_BL * BL)
    if len(Q) < 6:
        return None
    Q = chainfit.smooth(Q)
    rr = np.where(np.isfinite(lim["r"]), lim["r"], np.nanmedian(lim["r"]) if np.isfinite(lim["r"]).any() else 0.0)
    r = np.maximum(np.interp(a, lim["s"], rr), 0.0)
    _, _, f = chainfit.features(Q, a, r, BL)
    return a, f


def honesty_evidence(E):
    """adds E['honesty'] (json-able) to an evidence dict: per chain joint the joint's and the marker's foot point on
    the own centreline; per segment the arc between its markers' foot points. Cheap; idempotent."""
    t = CV.tpl()
    jp = CV.load_joint_product(E["jfile"])
    limbs = CV.load_limbs(E["limbs_dir"]) if E.get("limbs_dir") else {}
    M = np.asarray(E["markers"], float)
    BL = float(E["BL"])
    d = jp["d"]
    det = d.get("joint_detail") or {}
    out = dict(version=VERSION, joints={}, segments={})
    for ch, segs in CV.chains().items():
        lim = limbs.get(CV.LIMB_OF[ch])
        F = centreline_features(lim, BL) if lim is not None else None
        for j in chain_joints(ch):
            i = t.idx[j]
            P = jp["P"][i]
            r = dict(
                chain=ch,
                usable=bool(np.isfinite(P).all()),
                conf=float(jp["call"][i]),
                lim_status=None if lim is None else lim["status"],
                lim_conf=None if lim is None else float(lim["conf"]),
                lim_disagree=None if lim is None else bool("approaches_disagree" in lim["flags"]),
            )
            br = (det.get(j) or {}).get("base_route") or {}
            if (
                "_co_" in j
                and br.get("applied")
                and "base_route" in str((d.get("provenance") or {}).get(j) or "")
                and r["usable"]
                and lim is not None
            ):  # a coxa base moved by BASE-ROUTE (E1_BASE_ROUTE): its route evidence
                Ptr = jp["Pall"][t.idx[chain_joints(ch)[1]]]
                old = np.asarray(br["old_xyz"], float) if br.get("old_xyz") is not None else None
                short = None
                if old is not None and np.isfinite(Ptr).all():
                    short = float(np.linalg.norm(P - Ptr) / max(float(np.linalg.norm(old - Ptr)), 1e-9))
                r["base_route"] = dict(root_bl=float(np.linalg.norm(P - lim["X"][-1]) / BL), short=short)
            ens = (det.get(j) or {}).get("ens") or {}
            r["spread_pct"] = ens.get("spread_pct")
            r["spread_med_pct"] = ens.get("spread_med_pct")
            r["prov_along"] = (det.get(j) or {}).get("provenance_along")
            if lim is not None:
                if r["usable"]:
                    q = track(lim, P)
                    r.update(j_d_bl=q["d"] / BL, j_s=q["s"], j_end=q["end"], j_over_bl=q["over"] / BL)
                q = track(lim, M[i])
                r.update(m_d_bl=q["d"] / BL, m_s=q["s"], m_end=q["end"], m_over_bl=q["over"] / BL, arc=q["arc"])
                # articulation evidence at the marker: arc distance to the nearest feature node of the centreline
                # (share of BL; None: no feature on the polyline); distance of the marker from the traced tip along
                # the limb (the foot's arc, or its overshoot beyond the tip)
                if F is not None and q["end"] == 0:
                    a, f = F
                    on_ = f >= FEAT_ON
                    r["dfeat_bl"] = float(np.min(np.abs(a[on_] - q["s"])) / BL) if on_.any() else None
                r["tip_gap_bl"] = (q["over"] if q["end"] == 1 else q["s"]) / BL
            out["joints"][j] = r
        for sg in segs:
            jb, jc = t.names[sg["bone"]], t.names[sg["child"]]
            rb, rc = out["joints"][jb], out["joints"][jc]
            arc = None
            if lim is not None and "m_s" in rb and "m_s" in rc:
                arc = abs(rb["m_s"] - rc["m_s"])
            out["segments"][sg["name"]] = dict(bone=jb, child=jc, arc=arc)
    E["honesty"] = out
    return E


# ======================================================================================================================
# E1
# ======================================================================================================================
def trusted(r, K):
    """the status's own rule for using a named centreline as evidence (rs.status._trusted): confidence >= LIMB_TRUST
    and the approaches / states of the joint method do not disagree on it"""
    return r.get("lim_conf") is not None and r["lim_conf"] >= K.get("LIMB_TRUST", 0.6) and not r.get("lim_disagree")


def need_trust(K, check):
    """HONESTY_TRUST: which checks read only trusted centrelines ("" none, "e2" the E2 tests, "all" E1 and E2)"""
    v = K.get("HONESTY_TRUST")
    v = "all" if v is None else v
    return v == "all" or (v == "e2" and check == "e2")


def e1_off(r, lim_status, D, Dtip=None, recovered=False):
    """is a usable joint off its own traced centreline? -> (True / False / None = cannot be checked, distance share BL).
    Beyond the traced tip end (rules 0.3): a joint of the joint method beyond the tip of a 'path' line is judged by
    its distance from the traced tip against Dtip (the joint method places its tip joints at the traced tip: on the 82
    scans the 25 such joints that bound a measurable segment lie at most 0.9 % BL beyond it). Not checked (no
    evidence): a RECOVERED joint beyond the tip (the trace may end short of the limb: recovered leg tips beyond the
    trace on the 82 scans sit on the scan's tarsus, case sheets c82_04, c82_10, c82_11), a joint beyond the end of a
    PARTIAL line, and every joint beyond the tip when Dtip is None (rules 0.2)."""
    if not r.get("usable") or "j_d_bl" not in r:
        return None, None
    if r["j_end"] == 1:
        if Dtip is None or recovered or lim_status != "path":
            return None, r["j_d_bl"]
        return bool(r["j_d_bl"] > Dtip), r["j_d_bl"]
    return bool(r["j_d_bl"] > D), r["j_d_bl"]


def _switch(K, key):
    """a rule switch of 0.3: None (default) = on"""
    v = K.get(key)
    return True if v is None else bool(v)


def e1_base_route(r, K):
    """E1 on a coxa base moved by BASE-ROUTE (E1_BASE_ROUTE): off its limb when farther than E1_BR_ROOT_BL from the
    root end of the traced centreline, or collapsed onto the trochanter (coxa shorter than E1_BR_SHORT x ALONG's). ->
    (off, reason)"""
    b = r["base_route"]
    lim_root = float(K["E1_BR_ROOT_BL"]) if K.get("E1_BR_ROOT_BL") is not None else BR_ROOT_BL
    lim_short = float(K["E1_BR_SHORT"]) if K.get("E1_BR_SHORT") is not None else BR_SHORT
    if b["root_bl"] > lim_root:
        return (
            True,
            f"lies {b['root_bl'] * 100:.1f} % BL from the root end of its traced limb (> {lim_root * 100:.1f} %)",
        )
    if b["short"] is not None and b["short"] < lim_short:
        return True, f"shortens the coxa to {b['short']:.2f} of ALONG's (< {lim_short:.2f}: collapsed onto tr)"
    return False, None


def apply_e1(out, E, K):
    """E1 on the decision `out` ({segment: [code, reasons]}): a joint-supported measurable segment (code 0 / 2 with
    both markers on usable joints) with an end joint off its own centreline -> 3. Returns {joint: distance} flagged."""
    H = E["honesty"]
    ref = load_reference(K.get("E2_REFERENCE"))
    D = float(K["E1_OFF_BL"] if K.get("E1_OFF_BL") is not None else ref["e1_off_bl"])
    Dtip = None
    if _switch(K, "E1_TIP"):
        Dtip = float(K["E1_TIP_BL"] if K.get("E1_TIP_BL") is not None else ref.get("e1_tip_bl", ref["e1_off_bl"]))
    rec = E.get("recovered_joints") or {}
    jsup = E.get("_jsup") or {}
    flagged = {}
    br_rec = E.setdefault("_e1_base_route", {})  # what the base-route rule judged (status json honesty.e1_base_route)
    for n, (c, why) in list(out.items()):
        if c not in (0, 2) or not jsup.get(n):
            continue
        s = H["segments"][n]
        w = []
        for j in (s["bone"], s["child"]):
            r = H["joints"][j]
            if need_trust(K, "e1") and not trusted(r, K):
                continue
            if r.get("base_route") is not None and _switch(K, "E1_BASE_ROUTE"):  # a BASE-ROUTE base (INTEG-3)
                off, why_br = e1_base_route(r, K)
                br_rec[j] = dict(r["base_route"], off=off)
                if off:
                    flagged[j] = r["base_route"]["root_bl"]
                    w.append(f"joint {j} (base moved by BASE-ROUTE) {why_br} (E1 base route)")
                continue
            off, dd = e1_off(r, r.get("lim_status"), D, Dtip, j in rec)
            if off:
                flagged[j] = dd
                if r["j_end"] == 1:
                    w.append(
                        f"joint {j} lies {dd * 100:.1f} % BL beyond the traced tip of its limb (E1 tip, > "
                        f"{Dtip * 100:.1f} %)"
                    )
                else:
                    w.append(
                        f"joint {j} lies {dd * 100:.1f} % BL off its limb's traced centreline (E1, > {D * 100:.1f} %)"
                    )
        if w:
            out[n] = [3, w + why]
    return flagged


# ======================================================================================================================
# E2
# ======================================================================================================================
_REF = {}


def load_reference(path=None):
    if path is None:
        path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "data",
            "honesty_reference.json",
        )
    if path not in _REF:
        _REF[path] = json.load(open(path))
    return _REF[path]


def joint_key(j):
    """population key of a chain joint, sides pooled: leg{k}_{joint} / an_{i}"""
    p = j.split("_")
    return f"leg{p[1]}_{p[2]}" if p[0] == "l" else f"an_{p[1]}"


def split_stats(H, ch, ok, pos=None):
    """splits of the joints of one chain from the arcs of its segments that are `ok` (measurable, both markers on
    the centreline). Interior joint j: t = A(prox) / (A(prox) + A(dist)), span = A(prox) + A(dist). Leg base (co): t =
    coxa / (coxa + femur + tibia); leg tip (pt): t = tarsus rest / (tibia + basitarsus + tarsus rest). Antenna: the
    interior joint an_2 only (scape / (scape + funiculus); the end joints would repeat the same test). A = arc between
    the markers' foot points on the traced centreline; `pos` ({joint: arc from the tip, um}) overrides marker positions
    (used to take a failed joint out of its neighbours' splits).
    -> {joint: dict(t, span (um), segs [segments whose arcs the test reads], flag [segments it can flag])}"""
    js = chain_joints(ch)
    segs = [js[i] for i in range(len(js) - 1)]  # segment name = its proximal joint name
    P = {j: (H["joints"].get(j) or {}).get("m_s") for j in js}
    if pos:
        P.update(pos)
    A = {}
    for i, sg in enumerate(segs):
        if ok.get(sg) and P[js[i]] is not None and P[js[i + 1]] is not None:
            a_ = abs(P[js[i]] - P[js[i + 1]])
            if a_ > 0:
                A[sg] = a_
    out = {}
    for i, j in enumerate(js):
        if 0 < i < len(js) - 1:
            num, den, fl = [segs[i - 1]], [segs[i - 1], segs[i]], [segs[i - 1], segs[i]]
        elif len(js) == 3:
            continue
        elif i == 0:
            num, den, fl = [segs[0]], segs[0:3], [segs[0]]
        else:
            num, den, fl = [segs[-1]], segs[-3:], [segs[-1]]
        if all(x in A for x in den):
            sp = float(sum(A[x] for x in den))
            out[j] = dict(t=float(sum(A[x] for x in num)) / sp, span=sp, segs=list(den), flag=list(fl))
    return out


def expected_pos(H, ch, j, t_med, pos=None):
    """arc position (from the tip) of joint j at the population median split, given the other joints of its split"""
    js = chain_joints(ch)
    P = {q: H["joints"][q].get("m_s") for q in js}
    if pos:
        P.update(pos)
    i = js.index(j)
    if 0 < i < len(js) - 1:
        return P[js[i - 1]] - t_med * (P[js[i - 1]] - P[js[i + 1]])
    if i == 0:  # base: coxa = t / (1 - t) x (femur + tibia), proximal of tr
        return P[js[1]] + t_med / (1.0 - t_med) * (P[js[1]] - P[js[3]])
    return P[js[-2]] - t_med / (1.0 - t_med) * (P[js[-4]] - P[js[-2]])  # tip: distal of ta


def arc_ok(H, n, D):
    """a segment's length is usable for E2 when its arc is known, both markers' foot points are inside the polyline
    (not beyond an end) and both markers lie on the centreline (within D: E2_ON_BL, by default the reference's
    e2_on_bl = the E1 distance)"""
    s = H["segments"][n]
    if s["arc"] is None or s["arc"] <= 0:
        return False
    for j in (s["bone"], s["child"]):
        r = H["joints"][j]
        if r.get("m_end", 1) != 0 or r.get("m_d_bl", 9) > D:
            return False
    return True


def e2_tests(st, stm, j, ref, BL, Z, F, mode="mirror"):
    """E2 verdict of joint j (split record st[j]; stm = the mirror chain's split records). Deviations are converted
    to a share of BL along the span: population dp = (t - t_med) x span, its spread sp = t_sd x span; mirror dm =
    (t - t_mirror) x span. Population disagrees when |dp| > max(Z sp, F); mirror disagrees when |dm| > F.
    mode 'both': with a mirror split, the joint fails when both disagree and this side lies farther from the
    population median than the mirror; without one, when the population disagrees. mode 'either': population or
    mirror. -> dict(bad, dp, sp, dm, zp)"""
    k = joint_key(j)
    rf = ref["splits"].get(k)
    if rf is None:
        return None
    s = st[j]
    dp = (s["t"] - rf["t_median"]) * s["span"] / BL
    sp = rf["t_sd"] * s["span"] / BL
    pop_bad = abs(dp) > max(Z * sp, F)
    jm = j[:-1] + ("r" if j.endswith("l") else "l")
    dm = None
    if jm in stm:
        dm = (s["t"] - stm[jm]["t"]) * s["span"] / BL
        mir_bad = abs(dm) > F
        farther = abs(s["t"] - rf["t_median"]) >= abs(stm[jm]["t"] - rf["t_median"])
        bad = (pop_bad and mir_bad and farther) if mode in ("both", "mirror") else (pop_bad or mir_bad)
    else:
        bad = pop_bad and mode != "mirror"
    return dict(
        bad=bool(bad), dp=float(dp), sp=float(sp), dm=None if dm is None else float(dm), zp=float(dp / max(sp, 1e-9))
    )


def mirror_name(x):
    """the same joint / segment name on the other side"""
    return x[:-1] + ("r" if x.endswith("l") else "l")


def apply_e2(out, E, K, ref=None):
    """E2 on the decision `out`: three tests of where a joint lies ALONG its limb, each on joints that end a measurable
    segment whose markers lie on the traced centreline:
      L  length: the joint's split (split_stats) disagrees with the population and, where the mirror has one, with
         the mirror (e2_tests);
      A  articulation: for the joint types at which the scans without annotation almost always show an articulation
         feature of the centreline next to the joint (reference `feature_keys`), no feature within E2_FEAT_BL of the
         marker;
      T  tip: the tip joint of a centreline traced to the tip lies farther than the tolerance from the traced tip.
    A failing joint sends the measurable segments it bounds (L: the segments of its split that it moves and, rules
    0.3, whose own arc disagrees with the mirror segment's; A: both adjoining segments; T: the end segment) to review.
    Returns {joint: record} of the failing joints."""
    H = E["honesty"]
    ref = ref or load_reference(K.get("E2_REFERENCE"))
    Z = float(K["E2_Z"] if K.get("E2_Z") is not None else ref["e2_z"])
    # the "marker on the line" gate of the arcs: its own constant (0.3), not moved by E1_OFF_BL
    D = float(K["E2_ON_BL"] if K.get("E2_ON_BL") is not None else ref.get("e2_on_bl", ref["e1_off_bl"]))
    F = float(K["E2_TOL_BL"] if K.get("E2_TOL_BL") is not None else ref["e2_tol_bl"])
    W = float(K["E2_FEAT_BL"] if K.get("E2_FEAT_BL") is not None else ref["e2_feat_bl"])
    tests = K.get("E2_TESTS") or "LAT"
    mode = K.get("E2_MODE") or "mirror"
    AEND = float(K["E2_A_END_BL"] if K.get("E2_A_END_BL") is not None else ref.get("e2_a_end_bl", 0.03))
    corrob = bool(K.get("E2_A_CORROB") if K.get("E2_A_CORROB") is not None else ref.get("e2_a_corrob", True))
    split_review, segmirror, amirror = (
        _switch(K, "E2_SPLIT_REVIEW"),
        _switch(K, "E2_L_SEGMIRROR"),
        _switch(K, "E2_A_MIRROR"),
    )
    BL = float(E["BL"])
    tr = need_trust(K, "e2")

    def on_line(n):
        return arc_ok(H, n, D) and (not tr or trusted(H["joints"][H["segments"][n]["bone"]], K))

    # ok: measurable segments with a usable arc (they can be sent to review, and they are the mirror's reference);
    # okS: what the split of the TESTED limb reads: ok, and (0.3) a neighbour the status already sent to review (code
    # 3) whose markers lie on the line: its arc is still a measurement of where the registration put the joints
    ok = {n: (c in CV.MEASURABLE and on_line(n)) for n, (c, _) in out.items()}
    okS = {n: (ok[n] or (split_review and c == 3 and on_line(n))) for n, (c, _) in out.items()}
    failed = {}

    def fail(j, kind, segs, msg, rec=None):
        f = failed.setdefault(j, dict(tests=[], flag=[], msgs=[]))
        f["tests"].append(kind)
        f["flag"] += [x for x in segs if x not in f["flag"]]
        f["msgs"].append(msg)
        if rec:
            f.update(rec)

    def seg_mirror_dev(s):
        """(0.3) arc of segment s minus its mirror segment's arc, share of BL; None when the mirror is not usable"""
        m = mirror_name(s)
        if not ok.get(m):
            return None
        return (H["segments"][s]["arc"] - H["segments"][m]["arc"]) / BL

    stM = {ch: split_stats(H, ch, ok) for ch in CV.chains()}  # mirror references: measurable segments only
    stS = {ch: split_stats(H, ch, okS) for ch in CV.chains()}  # the tested limb
    lean = {}
    if corrob:
        for ch in CV.chains():
            for j in stS[ch]:
                r_ = e2_tests(stS[ch], stM[CV.PARTNER[ch]], j, ref, BL, Z, F, "either")
                if r_ is not None:
                    lean[j] = r_
    if "L" in tests:
        # mirror splits as measured; within a chain the failing joints are taken one at a time, the most deviant
        # first, and each is put back at its population place before its neighbours are tested again (one slid joint
        # also shortens or lengthens its neighbours' segments: without this the neighbour would fail with it)
        for ch in CV.chains():
            pos, done = {}, set()
            while True:
                st = split_stats(H, ch, okS, pos)
                cand = []
                for j in st:
                    if j in done:
                        continue
                    r = e2_tests(st, stM[CV.PARTNER[ch]], j, ref, BL, Z, F, mode)
                    if r is not None and r["bad"]:
                        cand.append((abs(r["dp"]) / max(Z * r["sp"], F), j, r))
                if not cand:
                    break
                _, j, r = max(cand)
                done.add(j)
                msg = f"{r['dp'] * 100:+.1f} % BL from the population split ({Z:g} sd = {Z * r['sp'] * 100:.1f} %)" + (
                    f", {r['dm'] * 100:+.1f} % BL from the mirror" if r["dm"] is not None else ", no mirror"
                )
                flag = list(st[j]["flag"])
                if segmirror:
                    # explain-away can blame the wrong joint: a neighbour whose own arc agrees with its mirror
                    # segment's (within the tolerance) is not sent to review on the joint's account
                    keep, dev = [], {}
                    for s_ in flag:
                        dv = seg_mirror_dev(s_)
                        dev[s_] = dv
                        if dv is not None and abs(dv) <= F:
                            keep.append(s_)
                    flag = [s_ for s_ in flag if s_ not in keep]
                    if keep:
                        msg += "; kept (arc within the tolerance of the mirror segment's): " + ", ".join(
                            f"{s_} {dev[s_] * 100:+.1f} %" for s_ in keep
                        )
                    r = dict(r, seg_mirror_dev={k: v for k, v in dev.items()}, kept=keep)
                fail(j, "L", flag, msg, r)
                pos[j] = expected_pos(H, ch, j, ref["splits"][joint_key(j)]["t_median"], pos)
    for ch, segs in CV.chains().items():
        names = [sg["name"] for sg in segs]
        js = chain_joints(ch)
        for i, j in enumerate(js):
            r = H["joints"].get(j)
            if r is None:
                continue
            adj = [names[k] for k in (i - 1, i) if 0 <= k < len(names)]
            adj_ok = [x for x in adj if ok.get(x)]
            if "A" in tests and joint_key(j) in ref.get("feature_keys", []) and adj_ok and 0 < i < len(js) - 1:
                df = r.get("dfeat_bl")
                # the feature detector looks AEND to both sides of a node: a marker nearer than that to an end of
                # the polyline (a partial trace ending at the joint) has no articulation evidence either way
                near_end = (
                    r.get("m_s") is None
                    or r["m_s"] < AEND * BL
                    or (r.get("arc") is not None and r["arc"] - r["m_s"] < AEND * BL)
                )
                corr = True
                if (
                    corrob
                ):  # corroboration: the joint's split must lean off by half the tolerance (population or mirror)
                    q_ = lean.get(j)
                    if q_ is None:
                        corr = False
                    else:
                        lp = abs(q_["dp"]) > F / 2
                        lm = q_["dm"] is not None and abs(q_["dm"]) > F / 2
                        corr = lp or lm
                        # (0.3) a mirror joint that has a split AND an articulation feature within the window vouches
                        # for its side: then only a lean against the mirror corroborates (a symmetric error, where
                        # the mirror lacks the feature too, is still corroborated by the population)
                        if amirror and q_["dm"] is not None:
                            dfm = (H["joints"].get(mirror_name(j)) or {}).get("dfeat_bl")
                            if (dfm is not None and dfm <= W) or K.get("E2_A_MIRROR") == "strict":
                                corr = lm  # "strict" (reported, not the default): any mirror split decides alone
                if (df is None or df > W) and not near_end and corr:
                    fail(
                        j,
                        "A",
                        adj_ok,
                        "no articulation feature of the centreline within "
                        f"{W * 100:.1f} % BL" + ("" if df is None else f" (nearest {df * 100:.1f} %)"),
                    )
            if "T" in tests and i == len(js) - 1 and r.get("lim_status") == "path" and adj_ok and r.get("m_end") == 0:
                tg = r.get("tip_gap_bl")  # only a tip SHORT of the traced tip (beyond it: see e1_off)
                if tg is not None and tg > F:
                    fail(j, "T", adj_ok, f"{tg * 100:.1f} % BL short of the traced tip of its limb (> {F * 100:.1f} %)")
    for j, f in failed.items():
        msg = f"joint {j} implausible along its limb (E2 {'+'.join(f['tests'])}: " + "; ".join(f["msgs"]) + ")"
        for s in f["flag"]:
            c, why = out[s]
            if c in CV.MEASURABLE:
                out[s] = [3, [msg] + why]
    return failed


def apply_honesty(out, E, K, ref=None):
    """both checks in order (E1, then E2 on what E1 left measurable). Changes `out` in place; returns a record."""
    if not (on(K, "e1") or on(K, "e2")):
        return None
    if "honesty" not in E:
        honesty_evidence(E)
    rec = dict(version=VERSION)
    if on(K, "e1"):
        E.pop("_e1_base_route", None)
        rec["e1"] = apply_e1(out, E, K)
        if E.get("_e1_base_route"):  # only when a BASE-ROUTE base was judged (absent otherwise: 2.1's record)
            rec["e1_base_route"] = E.pop("_e1_base_route")
        E.pop("_e1_base_route", None)
    if on(K, "e2"):
        rec["e2"] = apply_e2(out, E, K, ref)
    return rec
