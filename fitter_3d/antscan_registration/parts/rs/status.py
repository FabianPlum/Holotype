"""ONE status definition for an AntScan registration (any route), at vertex, bone, limb-segment, chain and specimen
level. Evidence per limb segment is COVER's (round 2, parts/cover04.py); the decision rules start from
COVER's `decide` (copied below as `decide_segments`, constants passed in as a dict so they can be re-estimated
leave-one-specimen-out) and add: route claims, joint-product recovered joints (codes 2 / 7, part RECOVER),
trunk / head / mandible rules with a scan check, chain level, a specimen class with a head-end gate.

    from fitter_3d.antscan_registration.parts.rs.status import evidence_one, decide_one
    ev = evidence_one(name, envelope_stl, joints_json, limbs_dir, reg)      # expensive part (tube tracing), cacheable
    st = decide_one(ev, K=DEFAULT_K, pop=None, agree=None)                  # cheap; returns every level

Codes (vertex = code of its dominant bone; bone; limb segment):
  0 joint_supported  1 surface_verified  2 recovered  3 review  4 unregistered  5 imputed_mirror  6 imputed_prior
  7 recovered_estimated.   measurable = 0, 1, 2;  registered = 0, 1, 2, 3, 7 (3 and 7 flagged);  5 / 6 only appear in
  the UC1 bundle (filled vertices), never on the posed registration.
Specimen class: complete / partial / do_not_use (definition in decide_specimen).
"""

import json
import os
import time

import numpy as np

from fitter_3d.antscan_registration.parts import cover04 as CV  # COVER cover-0.4

from . import VERSION

STATUS_NAMES = list(CV.STATUS_NAMES)
MEASURABLE = (0, 1, 2)
REGISTERED = (0, 1, 2, 3, 7)
SEG_ORDER = None  # list of the 34 limb segment names in chain order (filled by seg_names())
TRUNK_PARTS = ("b_h", "b_t", "b_a_1", "b_a_2", "b_a_3", "b_a_4", "b_a_5")
CORE_PARTS = ("b_t",)  # mesosoma: required for anything but do_not_use. The gaster base (dropped
# 2026-11-13) and the head (dropped 2026-11-14) are not: a gaster base placed by
# proportion or a head off the scan does not make the legs unusable (on the one
# development specimen with a lost head all 30 measurable limb segments are right);
# they block 'complete' and the model grade only
COVER_PARTS = {"mesosoma": ("b_t",), "gaster": ("b_a_3", "b_a_4", "b_a_5")}  # parts the coverage rule applies to
HEAD_FLAGS = (
    "head_end_low_confidence",
    "head_end_from_round3_prior",
    "left_right_names_disagree_with_frame",
    "head_end_disagrees_with_round3_frame",
    "ensemble_head_end_disagrees",
)  # round 7: the states of the ensemble disagreed on the head end
ROLL_FLAGS = ("frame_check_disagrees",)  # roll / left-right naming doubt (head end not affected): reported, not gating

# constants of the decision (all relative). Those marked DEV were read off development truth by an earlier round;
# they were re-estimated leave-one-specimen-out for this part.
DEFAULT_K = dict(
    LIMB_TRUST=0.6,  # DEV (COVER): named centreline counts as evidence only with conf >= this, no approaches_disagree
    ON_MIN=CV.ON_MIN,
    OTHER_MAX=CV.OTHER_MAX,
    SEVERE_OWN=CV.SEVERE_OWN,
    JTOL_BL=CV.JTOL_BL,
    TIP_TOL_BL=0.04,  # DEV (leave-one-specimen-out on development truth, 2026-11-13: chosen 0.04 on 20 of 21
    # held-out folds, 0.03 on 1; COVER had 0.02): an end segment's tip marker within 4 % BL of the
    # observed centreline tip (the medial path ends inside the tarsus, the tip marker is a surface vertex)
    ASYM_MAX=CV.ASYM_MAX,
    ASYM_LOOSE=CV.ASYM_LOOSE,
    Q_GAP=CV.Q_GAP,
    TRUNK_DSCAN_BL=0.02,  # trunk / head part: median distance of its vertices to the scan above this share of BL -> review
    TRUNK_UNCOVERED=0.20,  # mesosoma / gaster: share of the scan surface nearest to the part that lies more than
    # TRUNK_COVER_TOL_BL from the registered mesh; above it -> review (the mesh lies on the scan
    # but does not reach all of the part: a truncated, wedge-shaped or collapsed gaster, a
    # mesosoma whose dorsum is not reached). Cut and tolerance are the visual review's
    # (2026-11-14, set after looking at 40 + 46 production overlays); None = off
    TRUNK_COVER_TOL_BL=0.015,
    MANDIBLE_RULE="joint",  # "joint" (COVER: usable own joint) | "review" (SURFACE: always review)
    POP_Z=None,  # population plausibility flag demotes measurable -> review when |robust z| > POP_Z (None: flag only)
    AGREE_BL=None,  # two-registration disagreement demotes measurable -> review above this share of BL (None: flag only)
    HEAD_CHECK="antenna",  # scan check that can confirm a doubtful head end
    KINK_DEG=None,  # round-2 SURFACE kink rule (DEV: 60 deg); None = off
    RMIN_REL=None,  # round-2 SURFACE constriction rule (DEV: 0.5); None = off
)

# Options of the status (all OFF by default). They are kept out of DEFAULT_K on purpose: a run that does not set them
# stores the same K dict, and so writes the same files, as regpipe-1.1. They are set through `--K` of the one command
# (status_run.run drops an option given at its off value). They change codes only, never a registered mesh.
OPTION_K = dict(
    # 2: a RECOVERED COXA BASE (l_k_co_s) counts as observed (code 2 instead of 7) when it has TWO kinds of socket
    # evidence: within the recovery's sock_reg_bl (3 % BL) of the first registration's coxa-base marker AND within its
    # sock_mirror_bl (3.5 % BL) of the mirror image (product frame) of the partner base, the partner usable or placed
    # by the joint method below the cut. The recovery can never record a 'scan feature' at a root joint (it has no
    # proximal segment), so without this every recovered coxa base is 7. Two kinds, as the mandible check asks of a
    # mandible base; 1 kind is unsafe (it promotes coxa bases 6.5-6.8 % BL off on AntScan development truth). None = off
    REC_ROOT_SOCKETS=None,
    # True: a RECOVERED LEG TIP (l_k_pt_s) counts as observed when the registered tip marker lies within JTOL_BL
    # (1.5 % BL) of the observed tip of its named centreline and that centreline is trusted (status 'path',
    # conf >= LIMB_TRUST, no approaches_disagree): the traced centreline's tip is the scan feature of an end joint (the
    # recovery records 'tube tip' only when its own tube trace finds the tip). Interior joints are not touched. False = off
    REC_TIP_ON_CENTRELINE=False,
    # ratio (1.25): two same-side coxae whose bases the joint product put at one place (each of the four joints at
    # confidence >= cover04.LOWCONF_MIN, within 2 x JTOL_BL): the clearly longer coxa (product chord >= ratio x the other's) is flagged (3) whatever its support
    # and the shorter one is not flagged for duplicating it; when the two trochanters lie in reverse order of the leg
    # numbers along the body axis, every measurable segment of both legs is flagged (3). None = off
    COINCIDENT_COXA_BASES=None,
    # coxa lengths (0.30): a measurable COXA whose OWN skin (the vertices its bone dominates) reaches more than this
    # farther PROXIMAL of its base marker than on the rest template (measured along base marker -> trochanter marker,
    # in units of that distance) goes to review (3). The base marker is held on the base joint and the coxa's rim on
    # the scan surface; a rim far behind the marker means the base lies inside the scan's coxa, short of its junction
    # with the mesosoma, and the base-to-trochanter length is short. (RC2) On 4206 measurable production coxae with a
    # measurable partner, 62 % of the coxae beyond 0.29 are shorter than 0.85 x their partner (5 % of all); the one
    # annotated case (0.40-0.70 in five registrations) is 3.3 % BL off, its length 0.7 x the annotated one; no
    # annotated coxa with a base within 2 % BL exceeds 0.28. Fold counts (foldcheck) do not separate such bases:
    # coxae with up to 9 own-skin self-crossings are as often short as coxae without any. None = off
    COXA_BASE_OVERHANG=None,
)
# (BUILD-STATUS also built ROUTE_KEEP_SURFACE, a route claim no longer overriding a surface-verified segment; its
# review found all four promotions on the development set wrong or collapsed, so it is not part of this version.)
# Review corrections of COINCIDENT_COXA_BASES (REVIEW-STATUS M1): a pair is considered only when both coxa bases and
# both trochanters have a product confidence of at least cover04.LOWCONF_MIN (a missing confidence counts as present),
# and the trochanters count as reversed only beyond -JTOL_BL x BL along the body axis.


def options_given(K):
    """the options of OPTION_K that K sets to something other than their off value"""
    return {k: v for k, v in (K or {}).items() if k in OPTION_K and v != OPTION_K[k]}


# ---- levers A1 / A5 of regpipe-2.1-exp (levers.py; ported unchanged). ALL OFF BY DEFAULT: with ROOT_VERIFY and LR_SIDE
# at None every decision below is regpipe-1.1's, and the keys do not appear in any output.
LEVER_K = dict(
    ROOT_VERIFY=None,  # A1. None: a recovered coxa base is always an estimate (code 7).
    #     "two": it counts as VERIFIED (its segment can be `recovered`, code 2) when it lies
    #            within ROOT_REG_BL of the first registration's socket marker AND within
    #            ROOT_MIRROR_BL of the mirror image of the partner coxa base (which partner bases
    #            count: ROOT_PARTNER) and is not nearer to another leg's socket
    #     "two_or_reg": as "two"; where the partner base gives no mirror evidence the
    #            registration test alone is enough (reported separately; weaker)
    ROOT_PARTNER="usable",  # A1 (fix 2026-11-16): which partner coxa bases give mirror evidence. "usable": only a
    #     partner the joint method was confident in (the recovery step's own logged mirror
    #     distance); "any": also a partner that was itself recovered or is held below the cut
    #     (the mandible rule's partners; the builder's first version). Default "usable": the
    #     review found the low-confidence partners to be the weakest evidence (two recovered
    #     bases promoting each other, partners whose own chain is unregistered)
    ROOT_SCOPE="status",  # A1 (fix 2026-11-16): where a promoted coxa counts as measured. "status": in the status
    #     (segment and chain codes, part / vertex status, STATUS's own class) only; every
    #     consumer of LENGTHS keeps it as an estimate (code 7): the morphometrics flags (coxa
    #     length, radius, cross-section and their left/right differences), the unposed bundle's
    #     fill, the model grade's limb-segment count and the fitter_3d stage file.
    #     "all": everywhere (the builder's first version)
    ROOT_REG_BL=0.03,  # share of BL. Set without annotation on the 82 scans (ablation X1: confident coxa bases
    # withdrawn, positions kept): the largest value on a 0.5 % grid at which the registration test
    # alone passes fewer than 5 % of copies of those joints displaced by 5 % BL (4.4 % at 3.0, 8.7 %
    # at 3.5); equal to the recovery step's own socket constant sock_reg_bl (lever notes/DESIGN.md)
    ROOT_REG_BL_PAIR={"1": 0.025, "2": 0.03, "3": 0.03},  # A1 (fix 2026-11-16, review should-fix 4): the registration
    # tolerance PER LEG PAIR, by the same rule applied per pair to X1 (role P + N, the 82; n 47 /
    # 62 / 50; fixer code/fx03_threshold_choices.py): fore 2.5 (the fore sockets scatter most:
    # right fore bases at a median 3.0 % BL from their marker, against 2.2 / 2.0), mid and hind 3.0.
    # None = ROOT_REG_BL for every pair (the builder's first version)
    ROOT_MIRROR_BL=0.025,  # share of BL. Same ablation: the largest value on a 0.5 % grid at which fewer than 1 % of
    # copies displaced by 4 % BL on one side pass both tests (0.1 % at 2.5, 1.0 % at 3.0); tighter
    # than the recovery step's / mandible rule's mirror constant (3.5 %)
    LR_SIDE=None,  # A5. None: the left/right length rule flags the side with the weaker joints, else both.
    #     "shorter" (fix 2026-11-16): it flags the SHORTER side and what lies distal of it only
    #            when the LONGER side is a plausible length reference for the specimen: its length
    #            lies within LR_POP_Z sd of the population prediction made from the specimen's other
    #            segment types (the recovery step's own test of "a partner segment is a length
    #            reference", limbrec.recover `z_partner_ref`, and its population prior). Otherwise,
    #            and when (a) the neighbouring segment of the pair differs the other way (one
    #            misplaced joint) or (b) recorded contact evidence says the longer side may lie on
    #            another limb, LR_FALLBACK decides
    #     "shorter_always": the builder's first version (the shorter side without the reference
    #            test; (a), (b) -> both sides). Kept for comparison only: a limb that runs on makes
    #            the INTACT partner the shorter side
    LR_POP_Z=2.5,  # A5 "shorter": the longer side is a length reference when |log L - mu| <= LR_POP_Z * sd of
    #     the population prediction (mu, sd) (= limbrec.recover DEFAULTS z_partner_ref)
    LR_FALLBACK="both",  # A5 "shorter": what happens when the longer side is not a plausible reference (or (a), (b)):
    #     "both" = both sides flagged (undecided); "weaker" = regpipe-1.1's rule (weaker joints)
    LR_DISTAL=(0, 1),  # A5: codes of the segments distal of a flagged shorter segment that are flagged with it
    #     (0 joint-supported, 1 surface-verified: both start at the shorter segment's distal joint)
    LR_ONTO_OTHER=0.0,  # A5 (b): share of the longer segment's medial samples on another limb's centreline above
    # which it counts as contact evidence (0: any sample; 2 of 2109 joint-supported segments of
    # the 82 scans have one)
    LR_TIP_BL=0.04,  # A5 (b): the longer limb's tip marker farther than this share of BL from the tip of its own
    # centreline counts as contact evidence (the value of TIP_TOL_BL, the status's own tolerance
    # for "the tip is at the observed tip")
)
ROOT_MODES = (None, "two", "two_or_reg")
ROOT_PARTNERS = ("usable", "any")
ROOT_SCOPES = ("status", "all")
LR_MODES = (None, "shorter", "shorter_always")
LR_FALLBACKS = ("both", "weaker")


def levers_on(K):
    """True when a lever of LEVER_K is switched on in K"""
    K = K or {}
    return K.get("ROOT_VERIFY") is not None or K.get("LR_SIDE") is not None


def check_levers(K):
    """ValueError for a lever value that is not one of its modes"""
    K = K or {}
    if K.get("ROOT_VERIFY") not in ROOT_MODES:
        raise ValueError(f"ROOT_VERIFY must be one of {ROOT_MODES}, not {K.get('ROOT_VERIFY')!r}")
    if K.get("LR_SIDE") not in LR_MODES:
        raise ValueError(f"LR_SIDE must be one of {LR_MODES}, not {K.get('LR_SIDE')!r}")
    for key, allowed in (("ROOT_PARTNER", ROOT_PARTNERS), ("ROOT_SCOPE", ROOT_SCOPES), ("LR_FALLBACK", LR_FALLBACKS)):
        if key in K and K[key] not in allowed:
            raise ValueError(f"{key} must be one of {allowed}, not {K[key]!r}")
    if K.get("ROOT_REG_BL_PAIR") is not None and set(K["ROOT_REG_BL_PAIR"]) != {"1", "2", "3"}:
        raise ValueError(f"ROOT_REG_BL_PAIR must give the leg pairs '1', '2', '3', not {K['ROOT_REG_BL_PAIR']!r}")
    if "LR_DISTAL" in K and not set(K["LR_DISTAL"]) <= {0, 1}:
        raise ValueError(f"LR_DISTAL may hold the codes 0 and 1 only, not {K['LR_DISTAL']!r}")


def status_version(K):
    """the status version string of the records: VERSION, with a suffix naming the levers when one is switched on
    (so that a status file decided by an exploratory lever can never pass for a regpipe-1.1 one)"""
    K = K or {}
    if not levers_on(K):
        return VERSION
    tag = []
    if K.get("ROOT_VERIFY"):
        tag.append(
            f"A1={K['ROOT_VERIFY']}/{K.get('ROOT_PARTNER', LEVER_K['ROOT_PARTNER'])}/"
            f"{K.get('ROOT_SCOPE', LEVER_K['ROOT_SCOPE'])}"
        )
    if K.get("LR_SIDE"):
        tag.append(
            f"A5={K['LR_SIDE']}"
            + (f"/{K.get('LR_FALLBACK', LEVER_K['LR_FALLBACK'])}" if K["LR_SIDE"] == "shorter" else "")
        )
    return VERSION + "+exp:" + ",".join(tag)


def tpl():
    return CV.tpl()


def seg_names():
    global SEG_ORDER
    if SEG_ORDER is None:
        SEG_ORDER = [sg["name"] for ch, segs in CV.chains().items() for sg in segs]
    return SEG_ORDER


def seg_type(n):
    return CV.seg_type(n)


# ======================================================================================================================
# evidence (expensive; COVER's segment_evidence + scan distances + route claims + joint-product facts)
# ======================================================================================================================
def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x


def evidence_one(name, envelope, jfile, limbs_dir, reg):
    """All evidence for one registration. `reg` = rs.io.read_registration(...) dict. Returns a json-able dict."""
    from scipy.spatial import cKDTree

    from fitter_3d.antscan_registration.parts.skelreg.scan import load_scan

    t0 = time.time()
    t = tpl()
    jp = CV.load_joint_product(jfile)
    limbs = CV.load_limbs(limbs_dir) if limbs_dir else {}
    ok = np.isfinite(jp["P"]).all(1)
    size = float(np.linalg.norm(jp["P"][ok].max(0) - jp["P"][ok].min(0)))
    scan = load_scan(envelope, size, assume_outer=True)
    V = np.asarray(reg["V"], np.float64)
    BL = jp["BL"]
    M = CV.markers(V)
    ver = CV.tube_verification(scan, M)
    ev = CV.segment_evidence(V, M, jp, limbs, ver, BL, reg_v=reg.get("reg_v"), V_pre=reg.get("V_pre"))
    # scan distance of every template vertex (nearest scan vertex; envelope <= 100k vertices)
    sv = np.asarray(scan.V if hasattr(scan, "V") else scan.v, float)
    dv = cKDTree(sv).query(V, workers=1)[0] / BL
    rps = reg.get("route_part_status")
    d = jp["d"]
    prov = d.get("provenance") or {}
    for n, e in ev.items():
        sg = [s for s in CV.chains()[e["chain"]] if s["name"] == n][0]
        m = np.isin(t.dom, sg["own"])
        e["d_scan_med_bl"] = float(np.median(dv[m])) if m.any() else None
        e["obs_share"] = float((dv[m] <= 0.005).mean()) if m.any() else None
        lim = limbs.get(CV.LIMB_OF[e["chain"]])
        e["lim_conf"] = None if lim is None else float(lim["conf"])
        e["lim_status"] = None if lim is None else lim["status"]
        e["lim_disagree"] = None if lim is None else bool("approaches_disagree" in lim["flags"])
        e["route_part_status"] = None if rps is None else rps[e["bone"]]
        e["prov_b_full"] = str(prov.get(t.names[e["bone"]]) or "null")
        e["prov_c_full"] = str(prov.get(t.names[e["child"]]) or "null")
    # trunk / head / mandible parts: own joint, scan distance
    parts = {}
    for j, pn in enumerate(t.names):
        if pn.startswith(("l_", "an_", "w_")):
            continue
        m = t.dom == j
        parts[pn] = dict(
            usable=bool(np.isfinite(jp["P"][j]).all()),
            conf=float(jp["call"][j]),
            prov=str(prov.get(pn) or "null"),
            d_scan_med_bl=float(np.median(dv[m])) if m.any() else None,
            obs_share=float((dv[m] <= 0.005).mean()) if m.any() else None,
            route_part_status=None if rps is None else rps[j],
            nv=int(m.sum()),
        )
    # head end / gaster volumes of the registered mesh (head-end check)
    vols = {}
    for key, bones in (("head", ("b_h",)), ("gaster", ("b_a_3", "b_a_4", "b_a_5")), ("mesosoma", ("b_t",))):
        vols[key] = _part_volume(V, t, bones)
    flags = [str(f) for f in (d.get("completeness") or {}).get("flags", [])]
    rec = recovered_joints(d)
    info = (d.get("frame") or {}).get("info") or {}
    if not isinstance(info, dict):  # some joint files (oracle / synthetic writers) store frame.info as text
        info = {}
    out = dict(
        name=name,
        version=VERSION,
        BL=BL,
        jfile=jfile,
        limbs_dir=limbs_dir,
        envelope=envelope,
        route_status=reg.get("route_status"),
        src=reg.get("src"),
        src_format=reg.get("src_format"),
        jp_status=str(d.get("status")),
        jp_flags=flags,
        lr_consistent=info.get("lr_consistent"),
        frame_check_deg=info.get("check_angle_to_output_deg"),
        waist_segments=d.get("waist_segments"),
        limbs={k: dict(conf=v["conf"], status=v["status"], flags=v["flags"]) for k, v in limbs.items()},
        segments=ev,
        parts=parts,
        volumes=vols,
        markers=M.tolist(),
        recovered_joints=rec,
        route_reg_share=None if reg.get("reg_v") is None else float(np.mean(reg["reg_v"])),
        seconds_evidence=time.time() - t0,
    )
    out = _jsonable(out)
    add_kink(out, limbs_dir)
    return out


def _polyline_at(X, s, q):
    """points of polyline X (arc s, increasing) at arcs q (copied from the round-2 SURFACE registration)"""
    q = np.clip(q, s[0], s[-1])
    return np.stack([np.interp(q, s, X[:, k]) for k in range(3)], 1)


def _tangent_at(X, s, q, h):
    """unit tangent at arcs q, central difference over +-h (copied from the round-2 SURFACE registration)"""
    a = _polyline_at(X, s, q + h) - _polyline_at(X, s, q - h)
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


def kink_on_centreline(lim, A, B):
    """round-2 SURFACE's segment diagnostics (copied) on the named centreline between the
    projections of the registration's two end markers A, B: largest bend angle (deg) and smallest radius relative to
    the segment's median radius inside the inner 60 % of the segment. A sharp bend or a constriction inside a segment
    means an articulation lies inside it (a joint put down the neighbouring segment)."""
    X, s, r = lim["X"], lim["s"], lim["r"]
    if len(X) < 4:
        return None, None
    _, ia = lim["kd"].query(A)
    _, ib = lim["kd"].query(B)
    s0, s1 = sorted([float(s[ia]), float(s[ib])])
    if s1 - s0 < 1e-9:
        return None, None
    rr = np.where(np.isfinite(r), r, np.nanmedian(r) if np.isfinite(r).any() else 0.0)
    q = np.linspace(s0 + 0.2 * (s1 - s0), s1 - 0.2 * (s1 - s0), 25)
    rq = np.interp(q, s, rr)
    win = max(1.5 * float(np.median(rq)), 0.05 * (s1 - s0))
    t0 = _tangent_at(X, s, q - win, 0.5 * win)
    t1 = _tangent_at(X, s, q + win, 0.5 * win)
    ang = np.degrees(np.arccos(np.clip((t0 * t1).sum(1), -1, 1)))
    r_all = np.interp(np.linspace(s0, s1, 41), s, rr)
    return float(ang.max()), float(rq.min() / max(np.median(r_all), 1e-12))


def add_kink(E, limbs_dir):
    """adds kink_deg / r_min_rel to every limb segment of an evidence dict (cheap; also for cached evidence)."""
    limbs = CV.load_limbs(limbs_dir) if limbs_dir else {}
    M = np.asarray(E["markers"])
    for n, e in E["segments"].items():
        lim = limbs.get(CV.LIMB_OF[e["chain"]])
        k, r = kink_on_centreline(lim, M[e["bone"]], M[e["child"]]) if lim is not None else (None, None)
        e["kink_deg"], e["r_min_rel"] = k, r
    E["has_kink"] = True
    return E


def _part_volume(V, t, bones):
    """volume of the faces owned by the bones (dominant bone of all three vertices) closed by a fan to their centroid."""
    ids = [t.idx[b] for b in bones]
    fm = np.isin(t.dom[t.F], ids).all(1)
    if not fm.any():
        return None
    F = t.F[fm]
    c = V[np.unique(F)].mean(0)
    a, b, cc = V[F[:, 0]] - c, V[F[:, 1]] - c, V[F[:, 2]] - c
    return float(abs(np.einsum("ij,ij->i", a, np.cross(b, cc)).sum()) / 6.0)


# ======================================================================================================================
# decision: limb segments (COVER's decide, copied, constants from K)
# ======================================================================================================================
def _trusted(lim, K):
    return lim is not None and lim["conf"] >= K["LIMB_TRUST"] and "approaches_disagree" not in (lim.get("flags") or [])


def coincident_coxae(E, K):
    """option COINCIDENT_COXA_BASES (ratio, e.g. 1.25): same-side coxa pairs whose bases the joint product put at one
    place (any confidence; within 2 x JTOL_BL of each other). Two coxae cannot share a socket, so one base belongs to
    the other leg. Returns a list of dict(side, legs (k1, k2), longer, shorter, reversed, base_dist, L): `longer` is the
    leg whose product coxa (base -> trochanter) is clearly longer (>= ratio x the other's; None otherwise) -- it runs
    from the other leg's socket to its own trochanter; `reversed` is True when the two trochanters lie in the reverse
    order of the leg numbers along the body axis (product frame x, towards the head): then the legs cross below the
    shared socket and their distal parts may be named on each other."""
    ratio = K.get("COINCIDENT_COXA_BASES")
    if not ratio or not E.get("jfile") or not os.path.isfile(E["jfile"]):  # REVIEW-STATUS m3: a stale cached path
        return []
    jd = json.load(open(E["jfile"]))
    js = jd.get("joints_scan") or {}
    BL = float(jd.get("body_length_um") or 0.0)
    fr = jd.get("frame") or {}
    if BL <= 0 or fr.get("rotation") is None:
        return []
    R = np.asarray(fr["rotation"], float)
    o = np.asarray(fr.get("origin_scan", np.zeros(3)), float)
    out = []
    for s in "lr":
        for k1, k2 in (("1", "2"), ("2", "3"), ("1", "3")):
            p = [js.get(f"l_{k}_{c}_{s}") for k, c in ((k1, "co"), (k2, "co"), (k1, "tr"), (k2, "tr"))]
            if any(v is None for v in p):
                continue
            b1, b2, t1, t2 = (np.asarray(v, float) for v in p)
            cf = jd.get("confidence") or {}
            c4 = [cf.get(f"l_{k}_{c}_{s}") for k, c in ((k1, "co"), (k2, "co"), (k1, "tr"), (k2, "tr"))]
            if any(c is not None and float(c) < CV.LOWCONF_MIN for c in c4):
                continue  # REVIEW correction: a joint below the recovery's lowest product confidence is no evidence
            d = float(np.linalg.norm(b1 - b2))
            if d > 2 * K["JTOL_BL"] * BL:
                continue
            L1, L2 = float(np.linalg.norm(t1 - b1)), float(np.linalg.norm(t2 - b2))
            longer = k1 if L1 >= ratio * L2 else (k2 if L2 >= ratio * L1 else None)
            tr_dx = float(((t1 - o) @ R.T)[0] - ((t2 - o) @ R.T)[0])
            out.append(
                dict(
                    side=s,
                    legs=(k1, k2),
                    longer=longer,
                    shorter=None if longer is None else (k2 if longer == k1 else k1),
                    reversed=bool(tr_dx < -K["JTOL_BL"] * BL),  # REVIEW correction: a reversal beyond joint tolerance
                    base_dist=d / BL,
                    L=(L1 / BL, L2 / BL),
                )
            )
    return out


def coxa_base_overhang(E):
    """option COXA_BASE_OVERHANG: {coxa segment: overhang}. Overhang = how much farther proximal of its base marker the
    coxa's own skin (vertices dominated by the coxa bone) reaches than on the rest template: the smallest station of
    those vertices along base marker -> trochanter marker (in units of the marker distance), rest minus registered.
    Read from the registration the evidence names (E['src'], E['name']); {} when there is none. Cached in E."""
    if "_base_overhang" in E:
        return E["_base_overhang"]
    out = {}
    src, name = E.get("src"), E.get("name")
    if src and name and E.get("markers") is not None:
        from . import io as rio

        t = tpl()
        V = rio.read_registration(src, name, E.get("src_format") or "auto")["V"]
        M = np.asarray(E["markers"], float)
        M0 = t.marker_regressor() @ t.V0
        if V is not None and len(V) == t.nV:
            for segs in CV.chains().values():
                sg = segs[0]
                if "_co_" not in sg["name"]:
                    continue
                own = t.dom == sg["bone"]
                st = []
                for X, mk in ((t.V0, M0), (np.asarray(V, float), M)):
                    u = mk[sg["child"]] - mk[sg["bone"]]
                    uu = float(u @ u)
                    st.append(float(((X[own] - mk[sg["bone"]]) @ u).min() / uu) if uu > 0 and own.any() else np.nan)
                if np.isfinite(st).all():
                    out[sg["name"]] = st[0] - st[1]
    E["_base_overhang"] = out
    return out


def apply_base_overhang(out, E, K):
    """option COXA_BASE_OVERHANG (off: returns None, nothing read): a measurable coxa whose overhang exceeds the limit
    -> 3. Returns the record dict(limit, overhang {segment: value}, flagged [segments])."""
    lim = K.get("COXA_BASE_OVERHANG")
    if not lim:
        return None
    ov = coxa_base_overhang(E)
    flagged = []
    for n, v in ov.items():
        if v > float(lim) and out[n][0] in MEASURABLE:
            out[n] = [
                3,
                [
                    f"its own skin reaches {v:.2f} coxa lengths farther proximal of the base marker than on the "
                    f"template (> {float(lim):.2f}): the base lies inside the coxa, short of its junction"
                ]
                + out[n][1],
            ]
            flagged.append(n)
    return dict(limit=float(lim), overhang={n: round(float(v), 4) for n, v in ov.items()}, flagged=flagged)


def _apply_coincident(out, cc):
    """option COINCIDENT_COXA_BASES, after the segment rules: the clearly longer coxa of a coincident pair is flagged
    whatever its support (its base is the other leg's); with the trochanters in reverse order every measurable segment
    of both legs is flagged (the limbs may be named on each other)."""
    for q in cc:
        s, (k1, k2) = q["side"], q["legs"]
        if q["reversed"]:
            msg = (
                f"legs {k1} and {k2} share one coxa socket in the joint product and their trochanters lie in reverse order "
                "along the body: the limbs may be named on each other"
            )
            for k in (k1, k2):
                for c in ("co", "tr", "fe", "ti", "ta"):
                    n = f"l_{k}_{c}_{s}"
                    if out[n][0] in MEASURABLE:
                        out[n] = [3, [msg] + out[n][1]]
        if q["longer"] is not None:
            n = f"l_{q['longer']}_co_{s}"
            if out[n][0] in MEASURABLE:
                out[n] = [
                    3,
                    [
                        f"its base coincides with the base of l_{q['shorter']}_co_{s} in the joint product and this coxa is "
                        f"clearly longer ({100 * q['L'][0]:.1f} / {100 * q['L'][1]:.1f} % BL): the base is the other leg's"
                    ]
                    + out[n][1],
                ]


def decide_segments(E, K):
    """COVER cover-0.4 `decide` (copied; only change: constants and the 'trusted' test come from K, and the limb
    record is the json form; joint support is recomputed with K['JTOL_BL'] from the stored marker-joint distances).
    Option COINCIDENT_COXA_BASES (off by default): see coincident_coxae / _apply_coincident; the shorter coxa of such a
    pair is not flagged for being a duplicate of the longer one. Returns {segment: [code, reasons]}."""
    J = K["JTOL_BL"]
    cc = coincident_coxae(E, K)
    own_base = {
        (f"l_{q['shorter']}_co_{q['side']}", f"l_{q['longer']}_co_{q['side']}") for q in cc if q["longer"] is not None
    }  # (shorter coxa, longer coxa): the shorter one keeps the shared base
    ev = {
        n: dict(
            e,
            jsup=bool(
                e["usable_b"]
                and e["usable_c"]
                and e["dmark_b"] is not None
                and e["dmark_c"] is not None
                and e["dmark_b"] <= J
                and e["dmark_c"] <= J
            ),
        )
        for n, e in E["segments"].items()
    }
    limbs = E["limbs"]
    CH = CV.chains()
    out = {}
    for ch, segs in CH.items():
        lim = limbs.get(CV.LIMB_OF[ch])
        prev_reg = True
        for sg in segs:
            n = sg["name"]
            e = ev[n]
            why = []
            dup_js = [d for d in e["dup_with"] if ev[d]["jsup"]]
            if own_base:
                dup_js = [d for d in dup_js if (n, d) not in own_base]
                e = dict(e, dup_with=[d for d in e["dup_with"] if (n, d) not in own_base])
            if e["jsup"]:
                if dup_js:
                    why.append("duplicate with joint-supported " + ",".join(sorted(dup_js)))
                if e["tube"] == "fail":
                    why.append("no tube / limb material along the segment")
                if e["on_own"] is not None and e["on_own"] < K["SEVERE_OWN"] and e["on_other"] > K["OTHER_MAX"]:
                    why.append(f"its surface lies on another limb ({','.join(sorted(e['on_other_who']))})")
                code = 3 if why else 0
                if not why:
                    why = ["joint-supported"]
            else:
                if e["dup_with"]:
                    why.append("duplicate with " + ",".join(sorted(e["dup_with"])))
                if e["tube"] == "duplicate":
                    why.append("duplicate tube claim")
                if e["on_other"] > K["OTHER_MAX"]:
                    why.append(f"on another limb ({','.join(sorted(e['on_other_who']))})")
                if lim is None:
                    why.append("no named centreline")
                elif not _trusted(lim, K):
                    why.append(
                        f"its named centreline is not trusted (conf {lim['conf']:.2f}"
                        + (", approaches disagree)" if "approaches_disagree" in lim["flags"] else ")")
                    )
                elif e["on_own"] is None:
                    why.append("beyond the end of its partial centreline")
                elif e["on_own"] < K["ON_MIN"]:
                    why.append(f"off its own centreline ({e['on_own']:.2f})")
                if sg["end"] and lim is not None and lim["status"] == "partial":
                    why.append("tip not observed (partial centreline)")
                if lim is not None and e["own_defined"] < 0.5:
                    why.append(f"only {e['own_defined']:.2f} of it on the defined centreline")
                if not e["chart_ok"]:
                    why.append("no self-consistent tube" if e["tube"] != "fail" else "no tube / limb material")
                if why:
                    code = 4
                else:
                    code = 1 if prev_reg else 3
                    why = (
                        ["surface-verified (traced tube on its own centreline)"]
                        if prev_reg
                        else ["surface-verified but detached (proximal segment not registered)"]
                    )
                    if code == 1 and sg is segs[0]:
                        okp = (
                            e["dmark_any_b"] is not None
                            and e["dmark_any_b"] <= K["JTOL_BL"]
                            and (e["prov_b"] == "scan_feature" or e["usable_b"])
                        )
                        if not okp:
                            code, why = (
                                3,
                                [
                                    "on its own limb, but its base (coxa base / antennal socket) is not an "
                                    "observed feature"
                                ],
                            )
                    if code == 1:
                        if sg["end"]:
                            okd = bool(e.get("tip_observed")) and (e.get("tip_dist") or 9) <= K["TIP_TOL_BL"]
                            if not okd:
                                code, why = 3, ["on its own limb, but its tip is not at the observed centreline tip"]
                        else:
                            okd = (
                                e["dmark_any_c"] is not None
                                and e["dmark_any_c"] <= K["JTOL_BL"]
                                and (e["prov_c"] == "scan_feature" or e["usable_c"])
                            )
                            if not okd:
                                code, why = (
                                    3,
                                    ["on its own limb, but its distal articulation is not an observed feature"],
                                )
            out[n] = [code, why]
            prev_reg = code in (0, 1, 2)
    # pass 2: left / right lengths
    lr_pending = []
    E.pop("_lr_side", None)
    for ch, segs in CH.items():
        pc = CV.PARTNER[ch]
        for sg, sp in zip(segs, CH[pc]):
            n, m = sg["name"], sp["name"]
            a = ev[n]["asym"]
            amax = K["ASYM_LOOSE"] if seg_type(n) in ("co", "ta") else K["ASYM_MAX"]
            if a <= amax:
                continue
            cn, cm = out[n][0], out[m][0]
            msg = f"left/right length {np.exp(a):.2f}x"
            if cn == 1 and cm == 0:
                out[n] = [4, [msg + " vs joint-supported partner"]]
            elif cn == 0 and cm == 0 and n < m and K.get("LR_SIDE") in ("shorter", "shorter_always"):
                lr_pending.append((ch, pc, n, m, msg))  # lever A5: decided below, per limb pair
            elif cn == 0 and cm == 0 and n < m:
                qn = min(ev[n]["conf_b"], ev[n]["conf_c"])
                qm = min(ev[m]["conf_b"], ev[m]["conf_c"])
                if qn < qm - K["Q_GAP"]:
                    _flag_weak(out, ev, CH[ch], n, msg + f" (weaker joints {qn:.2f} vs {qm:.2f})")
                elif qm < qn - K["Q_GAP"]:
                    _flag_weak(out, ev, CH[pc], m, msg + f" (weaker joints {qm:.2f} vs {qn:.2f})")
                else:
                    out[n] = [3, [msg + " (undecided side)"]]
                    out[m] = [3, [msg + " (undecided side)"]]
    if lr_pending:
        E["_lr_side"] = _lr_shorter(out, ev, limbs, CH, lr_pending, K, E.get("seg_pop") or {})
    # round-2 SURFACE kink / constriction rule (off by default; K['KINK_DEG'] / K['RMIN_REL'] set it), for the segment
    # types SURFACE applied it to (trochanter+femur, tibia, basitarsus, scape)
    if K.get("KINK_DEG") is not None or K.get("RMIN_REL") is not None:
        for n, e in ev.items():
            if out[n][0] not in MEASURABLE or seg_type(n) not in ("tr", "fe", "ti", "an_1"):
                continue
            w = []
            if K.get("KINK_DEG") is not None and e.get("kink_deg") is not None and e["kink_deg"] > K["KINK_DEG"]:
                w.append(f"its centreline bends by {e['kink_deg']:.0f} deg inside the segment")
            if K.get("RMIN_REL") is not None and e.get("r_min_rel") is not None and e["r_min_rel"] < K["RMIN_REL"]:
                w.append(f"its centreline narrows to {e['r_min_rel']:.2f} of its radius inside the segment")
            if w:
                out[n] = [3, w + out[n][1]]
    if cc:
        _apply_coincident(out, cc)
    _detach(out, ev)
    E["_jsup"] = {n: e["jsup"] for n, e in ev.items()}
    return out


def _flag_weak(out, ev, segs, n, msg):
    out[n] = [3, [msg]]
    e = ev[n]
    weak = e["bone"] if e["conf_b"] <= e["conf_c"] else e["child"]
    for sg in segs:
        if sg["name"] != n and (sg["bone"] == weak or sg["child"] == weak) and out[sg["name"]][0] == 0:
            out[sg["name"]] = [3, [f"shares the weaker joint with {n}: " + msg]]


def _onto_other(ev, limbs, K, segs, i):
    """Lever A5: recorded evidence that the LONGER side of a left/right pair may lie on another limb, looked for on its
    too-long segment and on every segment distal of it. Returns a text, or None.
      - samples of the registered segment lie on another named limb's centreline (`on_other` above LR_ONTO_OTHER),
      - the segment is a duplicate of another chain's registered segment (`dup_with`),
      - its traced tube is only a contact with limb-like material or a duplicate tube claim (`tube`),
      - the limb's last segment does not end at the tip of its own centreline (`tip_dist` above LR_TIP_BL),
      - the limb product chose this limb's path after a duplicate (`fallback_after_duplicate`)."""
    lim = limbs.get(CV.LIMB_OF[segs[0]["chain_name"]]) if segs else None
    if lim is not None and any("fallback_after_duplicate" in str(f) for f in (lim.get("flags") or [])):
        return "its limb path was chosen after a duplicate"
    for sg in segs[i:]:
        e = ev[sg["name"]]
        if (e.get("on_other") or 0.0) > K["LR_ONTO_OTHER"]:
            return f"{sg['name']} lies on another limb's centreline ({','.join(sorted(e.get('on_other_who') or {}))})"
        if e.get("dup_with"):
            return f"{sg['name']} is a duplicate of {','.join(sorted(e['dup_with']))}"
        if e.get("tube") in ("contact", "duplicate"):
            return f"{sg['name']}: tube {e['tube']}"
        if sg["end"] and lim is not None and e.get("tip_dist") is not None and e["tip_dist"] > K["LR_TIP_BL"]:
            return f"{sg['name']} does not end at the tip of its own centreline ({e['tip_dist'] * 100:.1f} % BL away)"
    return None


def segment_population(jfile, name, prior_path):
    """Lever A5: population prediction of every limb segment's log length for this specimen, {segment: [mu, sd]}
    (um, natural log), with the recovery step's own prior and call (limbrec.priors: conditional mean / sd from the
    specimen's OTHER supported segment types and trunk chords of its joint product; the segment type under test, both
    sides, is never an observation; the specimen itself is left out of the fit when it is in the population)."""
    from fitter_3d.antscan_registration.parts.limbrec.priors import Population, supported_lengths
    from fitter_3d.antscan_registration.parts.limbrec.product import Product

    key = ("pop", prior_path)
    if key not in _POPCACHE:
        _POPCACHE[key] = Population.load(prior_path) if prior_path and os.path.isfile(prior_path) else None
    pop = _POPCACHE[key]
    if pop is None or not jfile or not os.path.isfile(jfile):
        return {}
    _, row = supported_lengths(Product(jfile))
    out = {}
    for ch, segs in CV.chains().items():
        for i, sg in enumerate(segs):
            p = sg["name"].split("_")
            lch = (("L" if p[3] == "l" else "R") + p[1]) if p[0] == "l" else ("A" + p[2].upper())
            key_ = (
                (f"leg{lch[1]}_" + ("coxa", "femur", "tibia", "basitarsus", "tarsus")[i])
                if p[0] == "l"
                else ("scape", "funiculus")[i]
            )
            pr = pop.predict(row, key_, without=name)
            out[sg["name"]] = None if pr is None else [float(pr[0]), float(pr[1])]
    return out


_POPCACHE = {}


def _pop_z(segpop, seg, L):
    pr = segpop.get(seg)
    if not pr or L is None or not L > 0:
        return None
    return float((np.log(L) - pr[0]) / pr[1])


def _lr_shorter(out, ev, limbs, CH, pending, K, segpop):
    """Lever A5: the left/right length rule for pairs of joint-supported segments whose lengths differ by more than
    their bound. `pending`: (chain, partner chain, segment, partner segment, message), collected before any of them was
    flagged. Per limb pair, from proximal to distal:
      (a) a neighbouring segment of the same pair differs the OTHER way (one too short, the next too long on one limb =
          one misplaced joint between them; the lengths do not say on which limb)              -> fallback
      (b) recorded contact evidence on the longer side (`_onto_other`)                          -> fallback
      K['LR_SIDE'] == 'shorter' (fix 2026-11-16): the SHORTER side is flagged only when the LONGER side is a plausible
          length reference: |log L_longer - mu| <= LR_POP_Z * sd of the population prediction (`segpop`, the
          recovery step's prior; `segment_population`). A limb that ran on is longer than its intact partner, and
          without this test the intact partner would be flagged. No prediction, or not plausible -> fallback.
      K['LR_SIDE'] == 'shorter_always': the builder's first version (no reference test; (a), (b) -> both sides).
    shorter side: the shorter segment is flagged (3) and with it every segment distal of it on that limb whose code is
    in LR_DISTAL (beyond the point where a limb is cut short or its joints bunch, no joint is reliable; 'shorter_always'
    keeps the first version's joint-supported segments only). fallback: K['LR_FALLBACK'] 'both' = both sides flagged
    (undecided), and with them what lies distal of the pair on both limbs (codes in LR_DISTAL; the first version
    flagged the pair only); 'weaker' = regpipe-1.1's rule (the side with the weaker joints, else both).
    Returns a list of records (for the status json and the tests)."""
    rec = []
    by_pair = {}
    mode = K.get("LR_SIDE")
    distal = (0,) if mode == "shorter_always" else tuple(K.get("LR_DISTAL", (0, 1)))
    for ch, pc, n, m, msg in pending:
        by_pair.setdefault((ch, pc), []).append((n, m, msg))
    for (ch, pc), items in by_pair.items():
        segs = {c: [dict(sg, chain_name=c) for sg in CH[c]] for c in (ch, pc)}
        idx = {sg["name"]: i for c in segs for i, sg in enumerate(segs[c])}
        short = {idx[n]: (ch if ev[n]["length"] <= ev[m]["length"] else pc) for n, m, _ in items}
        for n, m, msg in sorted(items, key=lambda it: idx[it[0]]):
            i = idx[n]
            s_ch = short[i]
            l_ch = pc if s_ch == ch else ch
            s_seg, l_seg = segs[s_ch][i]["name"], segs[l_ch][i]["name"]
            Ls, Ll = ev[s_seg]["length"], ev[l_seg]["length"]
            zl, zs = _pop_z(segpop, l_seg, Ll), _pop_z(segpop, s_seg, Ls)
            other_way = [j for j in (i - 1, i + 1) if j in short and short[j] != s_ch]
            onto = _onto_other(ev, limbs, K, segs[l_ch], i)
            if other_way:
                why, side = (
                    "a neighbouring segment differs the other way: one joint is misplaced, the lengths do not say on which side",
                    "fallback",
                )
            elif onto:
                why, side = f"the longer side may lie on another limb: {onto}", "fallback"
            elif mode == "shorter_always":
                why, side = None, "shorter"
            elif zl is None:
                why, side = "no population prediction for the longer side", "fallback"
            elif abs(zl) > K["LR_POP_Z"]:
                why, side = (
                    (
                        f"the longer side is not a plausible length reference (population z {zl:+.1f}, "
                        f"bound {K['LR_POP_Z']:.1f})"
                    ),
                    "fallback",
                )
            else:
                why, side = f"the longer side is a plausible length reference (population z {zl:+.1f})", "shorter"
            if side == "fallback":
                weaker = mode == "shorter" and K.get("LR_FALLBACK", "both") == "weaker" and not (other_way or onto)
                if weaker and out[n][0] == 0 and out[m][0] == 0:  # regpipe-1.1's rule (decide_segments, pass 2)
                    qn = min(ev[n]["conf_b"], ev[n]["conf_c"])
                    qm = min(ev[m]["conf_b"], ev[m]["conf_c"])
                    if qn < qm - K["Q_GAP"]:
                        _flag_weak(out, ev, CH[ch], n, msg + f" (weaker joints {qn:.2f} vs {qm:.2f})")
                        side = "weaker"
                    elif qm < qn - K["Q_GAP"]:
                        _flag_weak(out, ev, CH[pc], m, msg + f" (weaker joints {qm:.2f} vs {qn:.2f})")
                        side = "weaker"
                if side == "fallback":
                    side = "both"
                    for q in (n, m):
                        if out[q][0] == 0:
                            out[q] = [3, [msg + f" (undecided side: {why})"]]
                    if mode == "shorter":  # one of the two limbs is wrong from here on; on either, what lies distal of
                        for c in (ch, pc):  # this segment starts at its wrong joint (the first version: the pair only)
                            for sg in segs[c][i + 1 :]:
                                if out[sg["name"]][0] in distal:
                                    out[sg["name"]] = [
                                        3,
                                        [f"distal of {segs[c][i]['name']}: " + msg + f" (undecided side: {why})"],
                                    ]
            else:
                txt = msg + f" (shorter side: {Ls:.0f} vs {Ll:.0f} um" + (f"; {why})" if why else ")")
                if out[s_seg][0] == 0:
                    out[s_seg] = [3, [txt]]
                for sg in segs[s_ch][i + 1 :]:
                    if out[sg["name"]][0] in distal:
                        out[sg["name"]] = [3, [f"distal of {s_seg}: " + txt]]
            rec.append(
                dict(
                    segment=n,
                    partner=m,
                    index=i,
                    shorter=s_seg,
                    longer=l_seg,
                    length_shorter=Ls,
                    length_longer=Ll,
                    z_longer=zl,
                    z_shorter=zs,
                    decision=side,
                    why=why,
                )
            )
    return rec


def _detach(out, ev):
    for ch, segs in CV.chains().items():
        prev = True
        for sg in segs:
            n = sg["name"]
            if out[n][0] == 1 and not prev:
                out[n] = [3, ["surface-verified but detached (proximal segment not registered)"]]
            prev = out[n][0] in (0, 1, 2) or (out[n][0] == 3 and ev[n]["jsup"])


def recovered_joints(jdict):
    """{joint: {kind, verified_by}} from an augmented joint product (part RECOVER, recover-0.3 contract: provenance
    'recovered (<kind>; verified: ...)' and a `recovery.joints` block)."""
    rec = ((jdict.get("recovery") or {}).get("joints")) or {}
    out = {j: dict(kind=v.get("kind"), verified_by=list(v.get("verified_by") or [])) for j, v in rec.items()}
    for j, pv in (jdict.get("provenance") or {}).items():
        if str(pv).startswith("recovered") and j not in out:
            out[j] = dict(
                kind=str(pv)[11:].split(";")[0],
                verified_by=[x.strip() for x in str(pv).split("verified:")[-1].rstrip(")").split(",")]
                if "verified:" in str(pv)
                else [],
            )
    return out


def recovered_is_observed(r):
    """a recovered joint is an OBSERVED feature when its acceptance includes a scan feature at the joint (radius
    minimum / step, fold, traced tip: RECOVER's 'scan feature'); joints pinned only by a partner or population length,
    a socket prediction or a second placement are ESTIMATED (their segment length would be partly circular)."""
    return "scan feature" in (r.get("verified_by") or [])


def _mirror_in_product_frame(jdict, x):
    fr = jdict.get("frame") or {}
    R = np.asarray(fr.get("rotation", np.eye(3)), float)
    o = np.asarray(fr.get("origin_scan", np.zeros(3)), float)
    c = (np.asarray(x, float) - o) @ R.T
    c[1] = -c[1]
    return c @ R + o


def is_coxa_base(j):
    p = str(j).split("_")
    return len(p) == 4 and p[0] == "l" and p[2] == "co"


def root_socket_evidence(jdict):
    """Lever A1: what the recovery step recorded about every recovered COXA BASE of an augmented joint product
    (`recovery.joints.<l_k_co_s>.evidence`), as {joint: dict}:
      reg_pct      distance to the first registration's socket marker of that leg (% BL); the registration did not
                   use the joint (it was below the cut), so the marker is a prediction of where the leg leaves the trunk
      mirror_pct   distance to the mirror image (sagittal plane of the product frame) of the partner coxa base (% BL):
                   the recovery step's own value when the partner was usable (`mirror_of` = 'usable partner'); when
                   the partner base was itself recovered it is computed here from the two positions (`mirror_of` =
                   'recovered partner'); when the partner base is held below the cut and was not recovered, from its
                   own position (`mirror_of` = 'partner base below the cut': two bases the joint method placed
                   separately, each on its own limb, that are mirror images of each other -- the partner the mandible
                   rule, regpipe.mandible, accepts too); None when the partner base has no position at all
      identity_ok  False when the base is nearer to another leg's registered socket than to its own
      kind         'lowconf' / 'fallback' (the product's own position; a root is never placed by the chain fit)"""
    rec = ((jdict.get("recovery") or {}).get("joints")) or {}
    js = jdict.get("joints_scan") or {}
    miss = set((jdict.get("completeness") or {}).get("missing_joints") or [])
    BL = float(jdict.get("body_length_um") or 0.0)
    out = {}
    for j, v in rec.items():
        if not is_coxa_base(j):
            continue
        ev = v.get("evidence") or {}
        sock = ev.get("socket") or {}
        idt = ev.get("identity") or {}
        r = dict(
            kind=v.get("kind"),
            reg_pct=sock.get("registration"),
            mirror_pct=sock.get("mirror"),
            mirror_of="usable partner" if sock.get("mirror") is not None else None,
            identity_ok=idt.get("ok") if idt else None,
            pair=j.split("_")[1],
        )
        pj = j[:-1] + ("r" if j.endswith("l") else "l")
        if r["mirror_pct"] is None and js.get(j) is not None and js.get(pj) is not None and pj not in miss and BL > 0:
            d = np.linalg.norm(np.asarray(js[j], float) - _mirror_in_product_frame(jdict, js[pj]))
            r["mirror_pct"] = float(d / BL * 100.0)
            r["mirror_of"] = "recovered partner" if pj in rec else "partner base below the cut"
        out[j] = r
    return out


def root_verified(r, K, joint=None):
    """Lever A1: (verified, text) for one entry of `root_socket_evidence` (of the coxa base `joint`, which names the
    leg pair; else the entry's `pair`) under K['ROOT_VERIFY'] (LEVER_K)."""
    mode = K.get("ROOT_VERIFY")
    if not mode or not r or r.get("kind") not in ("lowconf", "fallback"):
        return False, None
    reg, mir = r.get("reg_pct"), r.get("mirror_pct")
    pair = joint.split("_")[1] if joint else r.get("pair")
    rt = (K.get("ROOT_REG_BL_PAIR") or {}).get(pair, K["ROOT_REG_BL"])
    if reg is None or reg > 100.0 * rt or r.get("identity_ok") is False:
        return False, None
    if mir is not None and K.get("ROOT_PARTNER", "usable") == "usable" and r.get("mirror_of") != "usable partner":
        mir = None  # a partner base the joint method was not confident in gives no mirror evidence (fix 2026-11-16)
    if mir is not None:
        if mir > 100.0 * K["ROOT_MIRROR_BL"]:
            return False, None
        return True, f"registration socket {reg:.1f} % BL, mirror of the {r.get('mirror_of')} {mir:.1f} % BL"
    if mode == "two_or_reg":
        return True, f"registration socket {reg:.1f} % BL, no mirror evidence"
    return False, None


def _root_socket_kinds(j, jd):
    """kinds of socket evidence of a recovered coxa base j (option REC_ROOT_SOCKETS), from the augmented joint product
    jd: 'registration' when the recovery's distance to the first registration's coxa-base marker (recovery evidence
    'socket') is within the recovery's sock_reg_bl; 'mirror' when the base lies within sock_mirror_bl of the mirror
    image (product frame, as antscan_registration.mandible._mirror) of the partner base -- the recovery's own distance
    when its partner was usable, else computed here from the partner's position in the product (usable, recovered, or
    placed by the joint method below the cut; not a missing joint). Returns (kinds, distances in % BL)."""
    from fitter_3d.antscan_registration.parts.limbrec.recover import DEFAULTS as RD

    rj = ((jd.get("recovery") or {}).get("joints") or {}).get(j) or {}
    sock = dict((rj.get("evidence") or {}).get("socket") or {})
    kinds, dist = [], {}
    if sock.get("registration") is not None:
        dist["registration"] = float(sock["registration"])
        if dist["registration"] <= 100 * RD["sock_reg_bl"]:
            kinds.append("registration")
    m = sock.get("mirror")
    if m is None:
        pj = j[:-1] + ("r" if j.endswith("l") else "l")
        js = jd.get("joints_scan") or {}
        miss = (jd.get("completeness") or {}).get("missing_joints") or []
        x, xo = js.get(j), js.get(pj)
        BL = float(jd.get("body_length_um") or 0.0)
        if x is not None and xo is not None and pj not in miss and BL > 0:
            fr = jd.get("frame") or {}
            R = np.asarray(fr.get("rotation", np.eye(3)), float)
            o = np.asarray(fr.get("origin_scan", np.zeros(3)), float)
            c = (np.asarray(xo, float) - o) @ R.T
            c[1] = -c[1]
            m = float(np.linalg.norm(np.asarray(x, float) - (c @ R + o)) / BL * 100)
    if m is not None:
        dist["mirror"] = float(m)
        if m <= 100 * RD["sock_mirror_bl"]:
            kinds.append("mirror")
    return kinds, dist


def _tip_on_centreline(n, E, K):
    """option REC_TIP_ON_CENTRELINE: the end segment n's registered tip marker lies within JTOL_BL of the observed tip
    of its trusted named centreline (status 'path')."""
    e = E["segments"][n]
    lim = (E.get("limbs") or {}).get(CV.LIMB_OF[e["chain"]])
    return bool(
        lim is not None
        and _trusted(lim, K)
        and lim.get("status") == "path"
        and e.get("tip_observed")
        and e.get("tip_dist") is not None
        and e["tip_dist"] <= K["JTOL_BL"]
    )


def apply_recovered(out, E, K):
    """Joints the part RECOVER added to the joint product: a segment that is joint-supported (code 0 after the
    rules) and has at least one recovered end joint is 2 (recovered: every recovered end joint is an observed scan
    feature) or 7 (recovered_estimated: flagged, not measurable). Options (OPTION_K, off by default):
    REC_ROOT_SOCKETS (a recovered coxa base with two kinds of socket evidence is observed) and REC_TIP_ON_CENTRELINE
    (a recovered leg tip on the observed tip of its trusted named centreline is observed).
    Lever A1 (K['ROOT_VERIFY'], off by default; regpipe-2.1-exp): a recovered coxa base that two socket predictions agree
    on (`root_verified`, evidence in E['root_sockets']) counts like an observed joint; with A1 the reason text is A1's
    and the options' joints are appended in brackets."""
    rec = E.get("recovered_joints") or {}
    if K.get("ROOT_VERIFY"):
        E["_a1_promoted"] = []
    if not rec:
        return
    t = tpl()
    use_root, use_tip = K.get("REC_ROOT_SOCKETS"), bool(K.get("REC_TIP_ON_CENTRELINE"))
    roots = (E.get("root_sockets") or {}) if K.get("ROOT_VERIFY") else {}
    jd = None
    for n, (c, why) in list(out.items()):
        e = E["segments"][n]
        ends = [t.names[e["bone"]], t.names[e["child"]]]
        rj = [j for j in ends if j in rec]
        if c != 0 or not rj:
            continue
        ver = {j: root_verified(roots.get(j), K, j) for j in rj if j in roots and is_coxa_base(j)}  # lever A1
        ver = {j: v[1] for j, v in ver.items() if v[0]}
        how = {}  # recovered joint -> how it counts as observed (options only)
        for j in rj:
            if recovered_is_observed(rec[j]) or j in ver:
                continue
            jt = j.split("_")[2] if j.startswith("l_") else None
            if use_root and jt == "co":
                if jd is None:  # REVIEW-STATUS m3: no joint product at the cached path -> no socket evidence
                    jd = json.load(open(E["jfile"])) if E.get("jfile") and os.path.isfile(E["jfile"]) else {}
                kinds, dist = _root_socket_kinds(j, jd)
                if len(kinds) >= int(use_root):
                    how[j] = "socket evidence " + " + ".join(f"{k} {dist[k]:.2f} % BL" for k in kinds)
            elif use_tip and jt == "pt" and _tip_on_centreline(n, E, K):
                how[j] = (
                    f"registered tip {100 * e['tip_dist']:.2f} % BL from the observed tip of its trusted centreline"
                )
        obs = all(recovered_is_observed(rec[j]) or j in ver or j in how for j in rj)
        desc = "; ".join(f"{j}: {rec[j]['kind']}, verified by {', '.join(rec[j]['verified_by'])}" for j in rj)
        if obs and ver:  # lever A1 (regpipe-2.1-exp text)
            head = "recovered (coxa base verified by socket predictions: " + "; ".join(
                f"{j} {v}" for j, v in ver.items()
            )
            head += "): "
            if how:
                desc += " [" + "; ".join(f"{j}: {v}" for j, v in how.items()) + "]"
            E["_a1_promoted"].append(n)
        elif obs and how:
            head = "recovered (every recovered joint observed: a scan feature, two kinds of socket evidence or the "
            head += "observed centreline tip): "
            desc += " [" + "; ".join(f"{j}: {v}" for j, v in how.items()) + "]"
        elif obs:
            head = "recovered (scan feature at every recovered joint): "
        else:
            head = "recovered_estimated (a recovered joint pinned by lengths / sockets only): "
        out[n] = [2 if obs else 7, [head + desc]]


def apply_route_claims(out, E, K):
    """The route itself says it did not register the segment (route part status 'unregistered' / 'failed'): a
    joint-supported code is kept only with tube evidence; otherwise the route claim wins (code 4)."""
    ev = E["segments"]
    for n, (c, why) in list(out.items()):
        rp = ev[n].get("route_part_status")
        if rp in ("unregistered", "failed") and c in (0, 1):
            if not (ev[n]["chart_ok"] and c == 0):
                out[n] = [4, [f"route reports the part {rp}"] + why]


def apply_extra_flags(out, E, K, pop=None, agree=None):
    """Batch-level signals: population plausibility (robust z of log segment length / BL, leave-one-out) and the
    disagreement between two independent registrations. Flags are always recorded; they demote a measurable segment
    to review only when K['POP_Z'] / K['AGREE_BL'] is set."""
    flags = {}
    for n, (c, why) in list(out.items()):
        f = []
        if pop is not None and pop.get(n) is not None and np.isfinite(pop[n]):
            if K["POP_Z"] is not None and abs(pop[n]) > K["POP_Z"]:
                f.append(f"segment proportion is a population outlier (robust z {pop[n]:+.1f})")
        if agree is not None and agree.get(n) is not None and np.isfinite(agree[n]):
            if K["AGREE_BL"] is not None and agree[n] > K["AGREE_BL"]:
                f.append(f"two registrations disagree ({agree[n] * 100:.1f} % BL)")
        if f:
            flags[n] = f
            if c in MEASURABLE:
                out[n] = [3, f + why]
    return flags


# ======================================================================================================================
# bones, vertices, chains, specimen
# ======================================================================================================================
def decide_parts(seg, E, K):
    """Per-bone code + reasons for all 55 bones. Limb bones follow their segment (leaf pt / an_3 with it); trunk and
    head: 0 when the own joint is usable (conf >= 0.3), the part lies on the scan (median vertex distance <=
    TRUNK_DSCAN_BL) and, for mesosoma and gaster, the scan surface nearest to the part is reached by the mesh
    (`scan_uncovered` <= TRUNK_UNCOVERED, when that evidence is there), else 3; mandibles: K['MANDIBLE_RULE']; wings
    (no vertices): 0. Returns code, reasons and the set of parts that are 3 for the coverage rule alone."""
    t = tpl()
    code = np.zeros(t.nJ, np.int8)
    why = {}
    cover_only = set()
    cover_parts = {b for bs in COVER_PARTS.values() for b in bs}
    for ch, segs in CV.chains().items():
        for sg in segs:
            c, w = seg[sg["name"]]
            for b in sg["own"]:
                code[b], why[t.names[b]] = c, w
    for pn, p in E["parts"].items():
        j = t.idx[pn]
        w = []
        if not p["usable"]:
            w.append("no usable joint")
        if p["d_scan_med_bl"] is not None and p["d_scan_med_bl"] > K["TRUNK_DSCAN_BL"]:
            w.append(f"part off the scan (median {p['d_scan_med_bl'] * 100:.1f} % BL)")
        if p.get("route_part_status") in ("unregistered", "failed"):
            w.append(f"route reports the part {p['route_part_status']}")
        if pn.startswith("ma_"):
            if K["MANDIBLE_RULE"] == "review":
                w.append("mandible: template cannot reach long mandibles (always review)")
        unc = p.get("scan_uncovered")
        if (
            pn in cover_parts
            and unc is not None
            and K.get("TRUNK_UNCOVERED") is not None
            and unc > K["TRUNK_UNCOVERED"]
        ):
            if not w:
                cover_only.add(pn)
            w.append(
                f"scan surface of the part not reached by the mesh ({unc * 100:.0f} % of it more than "
                f"{K['TRUNK_COVER_TOL_BL'] * 100:.1f} % BL away)"
            )
        if p.get("route_part_status") in ("unregistered", "failed") and not p["usable"]:
            code[j] = 4
        else:
            code[j] = 3 if w else 0
        why[pn] = w or ["joint-supported"]
    for j, pn in enumerate(t.names):
        if pn.startswith("w_"):
            code[j], why[pn] = 0, ["wing (no vertices)"]
    return code, why, cover_only


def chain_level(seg):
    out = {}
    for ch, segs in CV.chains().items():
        cs = [seg[s["name"]][0] for s in segs]
        meas = [c in MEASURABLE for c in cs]
        if all(meas):
            lev = "measurable"
        elif any(meas):
            lev = "partly_measurable"
        elif any(c in (3, 7) for c in cs):
            lev = "flagged"
        else:
            lev = "unregistered"
        # measurable proximal prefix (how far down the chain lengths can be read)
        k = 0
        while k < len(cs) and cs[k] in MEASURABLE:
            k += 1
        out[ch] = dict(level=lev, codes=cs, n_measurable=int(sum(meas)), measurable_prefix=k, n=len(cs))
    return out


def head_end_check(E, seg, K):
    """Scan check of the head end (used only when the joint product doubts it). 'antenna': confirmed when BOTH antenna
    chains are measurable over both segments with a self-consistent traced tube on the REGISTERED markers: the scan
    carries two antenna tubes starting at the sockets of the end the registration calls the head. (v0.1 also required
    the registered head to be smaller than the gaster; dropped: 3 of 8 doubtful production specimens have a larger
    head, at least one of them with a visibly correct head end.) The head / gaster volumes are reported."""
    ev = E["segments"]
    ant_ok = []
    for side in "lr":
        ok = all(seg[f"{a}_{side}"][0] in MEASURABLE and ev[f"{a}_{side}"]["chart_ok"] for a in ("an_1", "an_2"))
        ant_ok.append(ok)
    vh, vg = (E.get("volumes") or {}).get("head"), (E.get("volumes") or {}).get("gaster")
    res = dict(
        antenna_chains_verified=int(sum(ant_ok)),
        head_volume=vh,
        gaster_volume=vg,
        head_to_gaster_volume=(vh / vg) if (vh and vg) else None,
    )
    res["confirmed"] = bool(all(ant_ok)) if K["HEAD_CHECK"] == "antenna" else False
    return res


def cls_dnu(why):
    return any(not w.startswith("left/right naming") for w in why)


def decide_specimen(E, seg, code, chains, K, cover_only=()):
    """Specimen class (consumer selection without reading part lists):
    do_not_use   no usable registration / joint product not ok / head end doubtful and not confirmed by the scan
                 check / the mesosoma (b_t) not registered on the scan (flagged by the coverage rule alone does
                 not count: `cover_only`)
    complete     not do_not_use, every trunk part (b_h b_t b_a_1..b_a_5) measurable, all 34 leg and antenna
                 segments measurable (mandibles are reported, not required: a limit of the template)
    partial      everything else: use only measures whose parts are measurable (status per measure in the csv)."""
    t = tpl()
    why = []
    flags = E.get("jp_flags") or []
    doubt = [f for f in flags if f.startswith(HEAD_FLAGS)]
    if E.get("lr_consistent") is False and not any(f.startswith("left_right_names") for f in doubt):
        doubt.append("left_right_names_disagree_with_frame (lr_consistent false)")
    roll = [f for f in flags if f.startswith(ROLL_FLAGS)]
    he = dict(doubtful=bool(doubt), reasons=doubt, roll_doubt=roll)
    hc = E.get("headend_check")  # lever G (headend.py); absent = off = regpipe-1.1 unchanged
    if doubt:
        he.update(head_end_check(E, seg, K))
        he["state"] = "doubtful_confirmed_by_scan" if he["confirmed"] else "doubtful"
        if hc is not None:
            he["registration_check"] = dict(hc)
            if he["state"] == "doubtful" and hc.get("verdict") == "right":
                he["state"] = "doubtful_confirmed_by_registration"
            elif he["state"] == "doubtful" and hc.get("verdict") == "wrong":
                he["state"] = "doubtful_judged_wrong"
    else:
        he["state"] = "ok"
    nseg = len(seg)
    nmeas = sum(1 for v in seg.values() if v[0] in MEASURABLE)
    nrev = sum(1 for v in seg.values() if v[0] in (3, 7))
    nunr = sum(1 for v in seg.values() if v[0] in (4, 5, 6))
    core_bad = [p for p in CORE_PARTS if code[t.idx[p]] not in MEASURABLE and p not in cover_only]
    trunk_bad = [p for p in TRUNK_PARTS if code[t.idx[p]] not in MEASURABLE]
    rs = str(E.get("route_status") or "ok")
    if rs == "failed":
        why.append("route reports the registration failed")
    if E.get("jp_status") not in ("ok", None, "None"):
        why.append(f"joint product status {E.get('jp_status')}")
    if he["state"] == "doubtful":
        why.append("head end doubtful and not confirmed by the scan check: " + "; ".join(doubt))
    elif he["state"] == "doubtful_judged_wrong":
        why.append("head end doubtful and judged WRONG by the registration both ways: " + "; ".join(doubt))
    elif he["state"] == "doubtful_confirmed_by_registration" and any(f.startswith("left_right_names") for f in doubt):
        why.append(
            "left/right naming may be swapped (head end confirmed by the registration check, left / right "
            "not): per-side values may be exchanged"
        )
    if core_bad:
        why.append("core part not measurable: " + ",".join(core_bad))
    if roll and not why:
        why.append(
            "left/right naming may be swapped (frame check: " + "; ".join(roll) + "): per-side values may be exchanged"
        )
    if cls_dnu(why):
        cls = "do_not_use"
    elif not trunk_bad and nmeas == nseg:
        cls = "complete"
        why = why + ["every trunk part and all 34 limb segments measurable"]
    else:
        cls = "partial"
        if trunk_bad:
            why.append("trunk part not measurable: " + ",".join(trunk_bad))
        why.append(f"{nmeas} of {nseg} limb segments measurable ({nrev} review, {nunr} unregistered)")
    mand = [code[t.idx[m]] in MEASURABLE for m in ("ma_l", "ma_r")]
    return dict(
        specimen_class=cls,
        reasons=why,
        head_end=he,
        n_limb_segments=nseg,
        n_measurable=nmeas,
        n_review=nrev,
        n_unregistered=nunr,
        trunk_not_measurable=trunk_bad,
        mandibles_measurable=int(sum(mand)),
        chains_measurable=int(sum(1 for c in chains.values() if c["level"] == "measurable")),
        legs_measurable=int(sum(1 for k, c in chains.items() if k.startswith("l_") and c["level"] == "measurable")),
        antennae_measurable=int(
            sum(1 for k, c in chains.items() if k.startswith("an_") and c["level"] == "measurable")
        ),
    )


def decide_one(E, K=None, pop=None, agree=None, seg_hook=None):
    """Every level from the evidence. Returns dict: segments {name: [code, reasons]}, part_code (55,), part_reasons,
    vertex_status (10235,), part_status (55,) ok/review/unregistered, chains, specimen, extra_flags.
    seg_hook (None = off, the default): a function (segments, E) that may change segment codes in place after the
    rules above and before the chain / bone / specimen levels are derived (lever C1's truncation test; C1a passes a hook
    that only records).
    Order of the levers of regpipe-2.1-exp (all off by default): A5 inside decide_segments (left/right rule), A1 inside
    apply_recovered, then lever E (honesty), then lever C1 (seg_hook); every lever after A5 only sends measurable
    segments to review, A1 alone promotes (a recovered coxa base)."""
    K = dict(DEFAULT_K, **(K or {}))
    if levers_on(K):  # thresholds of the levers that were not given (with every lever off K is regpipe-1.1's)
        K = dict(LEVER_K, **K)
        check_levers(K)
    E.pop("_a1_promoted", None)
    seg = decide_segments(E, K)
    apply_route_claims(seg, E, K)
    apply_recovered(seg, E, K)
    extra = apply_extra_flags(seg, E, K, pop=pop, agree=agree)
    hon = None
    if K.get("HONESTY") not in (None, "off"):  # lever E (off by default: nothing below runs)
        from . import honesty as HN

        hon = HN.apply_honesty(seg, E, K)
    ovh = apply_base_overhang(seg, E, K)  # option COXA_BASE_OVERHANG (off by default: None)
    if seg_hook is not None:  # lever C1 / C1a (truncation test; off by default)
        seg_hook(seg, E)
    _detach(seg, {n: {"jsup": v} for n, v in E["_jsup"].items()})
    code, why, cover_only = decide_parts(seg, E, K)
    t = tpl()
    vst = code[t.dom].astype(np.int8)
    pst = np.array(["ok" if c in MEASURABLE else ("review" if c in (3, 7) else "unregistered") for c in code])
    ch = chain_level(seg)
    sp = decide_specimen(E, seg, code, ch, K, cover_only)
    res = dict(
        segments=seg,
        part_code=code,
        part_reasons=why,
        vertex_status=vst,
        part_status=pst,
        chains=ch,
        specimen=sp,
        extra_flags=extra,
        K=K,
    )
    if hon is not None:  # lever E (absent with it off)
        res["honesty"] = hon
    if ovh is not None:  # option COXA_BASE_OVERHANG (absent with it off)
        res["base_overhang"] = ovh
    if levers_on(K):  # what levers A1 / A5 did (absent with both off)
        prom = [n for n in (E.get("_a1_promoted") or []) if int(seg[n][0]) == 2]
        res["levers"] = dict(
            lr_side=E.get("_lr_side") or [],
            roots={
                j: dict(r, verified=root_verified(r, K, j)[0])
                for j, r in ((E.get("root_sockets") or {}) if K.get("ROOT_VERIFY") else {}).items()
            },
            coxa_promoted=prom,
            root_scope=K.get("ROOT_SCOPE") if K.get("ROOT_VERIFY") else None,
        )
        if prom and K.get("ROOT_SCOPE", "status") == "status":
            res["length_view"] = length_view(code, prom)
    return res


def length_view(code, promoted):
    """Lever A1, ROOT_SCOPE 'status': the part codes every consumer of LENGTHS uses (morphometrics flags, unposed
    bundle fill, model-grade segment count, fitter_3d stage file): a coxa promoted by A1 stays an estimate (7) there.
    -> dict(part_code (55,) int, segments_estimate [names])."""
    t = tpl()
    own = {sg["name"]: sg["own"] for segs in CV.chains().values() for sg in segs}
    c = np.asarray(code).copy()
    for n in promoted:
        for b in own[n]:
            c[b] = 7
    return dict(part_code=c, segments_estimate=list(promoted), vertex_status=c[t.dom].astype(np.int8))


def save_evidence(E, path):
    json.dump(E, open(path, "w"))


def load_evidence(path):
    return json.load(open(path))
