"""Mandible bases the joint method holds below the cut: the same independent check RECOVER applies to a coxa base.

A mandible has one joint (its base, ma_l / ma_r); the registration can use it only when it is usable (>= 0.3), and
then aims the mandible at the tip of its limb centreline (ML / MR). A base below the cut used to leave the mandible
unregistered. Here the product's own position is accepted (never moved) when it lies where evidence that did not
use it puts the socket:

  mirror        within SOCK_MIRROR_BL of the mirror image (sagittal plane of the product frame) of the partner base;
                the partner may be usable, or itself a base below the cut (two bases the joint method placed
                separately, each on its own centreline, that are mirror images of each other), or
  registration  within SOCK_REG_BL of the first registration's virtual marker of that mandible (the head of the first
                registration is placed by the neck, the antennal sockets, the head front and the usable mandible
                bases only, so the marker does not depend on the joint under test), and
  identity      with a registration: not nearer to the OTHER mandible's registered marker than to its own by more
                than IDENT_MARGIN_BL,
  centreline    the limb product holds a centreline for this mandible (without it the registration has no tip to
                aim at and the joint would change nothing).

The constants are RECOVER's coxa-socket constants (limbrec.recover.DEFAULTS), unchanged. An accepted base gets
confidence 0.30 (0.35 with both kinds of socket evidence), provenance `recovered (lowconf; verified: ...)` and an
entry in `recovery.joints`, exactly like a recovered limb joint. The status step reads `verified_by`: a mandible whose
base has BOTH kinds of evidence is `recovered` (measurable), with one kind `recovered_estimated` (registered, flagged).
"""

import json
import os

import numpy as np

from . import USABLE_CONF, setup

USABLE = USABLE_CONF
SIDES = (("ma_l", "ma_r", "ML"), ("ma_r", "ma_l", "MR"))


def _pos(d, n):
    v = (d.get("joints_scan") or {}).get(n)
    if v is None or not np.all(np.isfinite(np.asarray(v, float))):
        return None
    return np.asarray(v, float)


def _usable(d, n):
    c = (d.get("confidence") or {}).get(n)
    miss = (d.get("completeness") or {}).get("missing_joints") or []
    return _pos(d, n) is not None and c is not None and float(c) >= USABLE and n not in miss


def _mirror(d, x):
    fr = d.get("frame") or {}
    R = np.asarray(fr.get("rotation", np.eye(3)), float)
    o = np.asarray(fr.get("origin_scan", np.zeros(3)), float)
    c = (np.asarray(x, float) - o) @ R.T
    c[1] = -c[1]
    return c @ R + o


# Option `mirror` (OFF unless given; run.py --mandible-mirror JSON): MIRROR PLACEMENT of a mandible base below the cut.
# The joint method can follow a mandible's centreline into the head and put the base at the bend (a socket the
# registration then accepts on its own, or the check refuses). A base that the check above refused, or accepted on the
# registration alone (no mirror evidence), is REPLACED by the mirror image of its partner base about the sagittal plane
# of the first registration's head (limbrec.recover.HeadPlane: the template's mirror vertex pairs of the head; mandible
# bases are bilaterally symmetric whatever the mandible pose) when ALL of these hold:
#   - the partner is a reference: usable in the input, or accepted by the check WITH registration evidence (a partner
#     moved by this placement is never a reference);
#   - the product position lies more than tol_bl (share of BL) from that mirror image (else it is kept as it is);
#   - the mirror image lies within the coxa-socket tolerance SOCK_REG_BL of the first registration's marker of this
#     mandible, nearer to it than the product position, and passes the identity test;
#   - the mandible keeps its partner's length: |log(|own centreline tip - mirror image| / |partner tip - partner base|)|
#     <= tip_log_tol (tips = first points of the limb product's ML / MR centrelines);
#   - the own centreline passes within cl_tol_bl of the mirror image (it reaches that socket region).
# One kind of socket evidence (the registration) -> confidence 0.30, kind "mirror", and the status calls the mandible
# recovered_estimated (7: registered, flagged) with the reason naming the mirror placement.
MIRROR_DEFAULTS = dict(tol_bl=0.025, tip_log_tol=0.3, cl_tol_bl=0.035)


def _lines(limbs_dir):
    p = os.path.join(limbs_dir or "", "limbs.npz")
    if not (limbs_dir and os.path.isfile(p)):
        return {}
    with np.load(p, allow_pickle=True) as z:
        return {L: np.asarray(z[f"{L}_X"], float) for L in ("ML", "MR") if f"{L}_X" in z.files and len(z[f"{L}_X"])}


def _mirror_place(
    d, log, meta, reg_markers, names_idx, V_reg, usable0, BL, SOCK_REG_BL, IDENT_MARGIN_BL, opts, limbs_dir
):
    from fitter_3d.antscan_registration.parts.limbrec.recover import HeadPlane
    from fitter_3d.antscan_registration.parts.skelreg.model import template

    o = {**MIRROR_DEFAULTS, **(opts or {})}
    hp = HeadPlane(template("medial"), V_reg)
    lines = _lines(limbs_dir)
    tips = {k: v[0] for k, v in lines.items()}
    fr = d.get("frame") or {}
    Rf = np.asarray(fr.get("rotation", np.eye(3)), float)
    of = np.asarray(fr.get("origin_scan", np.zeros(3)), float)
    moved = set()
    for own, other, limb in SIDES:
        x = _pos(d, own)
        if x is None or usable0[own]:
            continue
        lo = dict(log.get(own) or {})
        ver = (lo.get("evidence") or {}).get("verified_by") or []
        if lo.get("recovered") and any(v.startswith("socket (mirror") for v in ver):
            continue  # accepted with mirror evidence: kept as it is
        lp = log.get(other) or {}
        ref = other not in moved and (
            usable0[other]
            or bool(
                lp.get("recovered") and "socket (registration)" in ((lp.get("evidence") or {}).get("verified_by") or [])
            )
        )
        xo = _pos(d, other)
        q = meta.get(limb) or {}
        mev = dict(plane="registered head (mirror vertex pairs)", n_pairs=hp.n_pairs, partner_reference=bool(ref))
        lo["mirror_placement"] = mev
        log[own] = lo
        if not ref or xo is None or q.get("status") in (None, "no_path"):
            mev.update(placed=False, why=["no partner reference or no centreline"])
            continue
        c = hp.mirror(xo)
        m_own, m_oth = reg_markers[names_idx[own]], reg_markers[names_idx[other]]
        dp = float(np.linalg.norm(x - c) / BL * 100)
        dr_c = float(np.linalg.norm(c - m_own) / BL * 100)
        dr_x = float(np.linalg.norm(x - m_own) / BL * 100)
        dr_o = float(np.linalg.norm(c - m_oth) / BL * 100)
        mev.update(
            product_vs_mirror_pct=dp,
            mirror_vs_registration_pct=dr_c,
            product_vs_registration_pct=dr_x,
            mirror_vs_other_registration_pct=dr_o,
        )
        why = []
        if dp <= 100 * o["tol_bl"]:
            why.append("product position agrees with the partner's mirror image (kept)")
        if dr_c > 100 * SOCK_REG_BL:
            why.append("mirror image not where the registration puts the socket")
        if not dr_c < dr_x:
            why.append("product position is nearer to the registration's socket")
        if dr_c > dr_o + 100 * IDENT_MARGIN_BL:
            why.append("mirror image nearer to the other mandible's registered socket")
        olimb = "MR" if limb == "ML" else "ML"
        if limb in tips and olimb in tips:
            r = float(np.log(max(np.linalg.norm(tips[limb] - c), 1e-9) / max(np.linalg.norm(tips[olimb] - xo), 1e-9)))
            mev["tip_log_ratio"] = r
            if abs(r) > o["tip_log_tol"]:
                why.append("own centreline tip not at the partner mandible's length from the mirror image")
        else:
            why.append("no centreline tips for the length test")
        if limb in lines:
            cl = float(np.linalg.norm(lines[limb] - c, axis=1).min() / BL * 100)
            mev["centreline_vs_mirror_pct"] = cl
            if cl > 100 * o["cl_tol_bl"]:
                why.append("own centreline does not reach the mirror image's socket region")
        if why:
            mev.update(placed=False, why=why)
            continue
        conf = 0.30
        ver2 = ["socket (registration)"]
        prov = f"recovered (mirror placement; verified: {', '.join(ver2)})"
        in_conf = (lo.get("evidence") or {}).get("input_confidence", (d.get("confidence") or {}).get(own))
        d["joints_scan"][own] = [float(v) for v in c]
        if isinstance(d.get("joints_canonical"), dict):
            d["joints_canonical"][own] = [float(v) for v in (c - of) @ Rf.T]
        d["confidence"][own] = conf
        d.setdefault("provenance", {})[own] = prov
        comp = d.setdefault("completeness", {})
        if own in (comp.get("missing_joints") or []):
            comp["missing_joints"] = [m for m in comp["missing_joints"] if m != own]
        rb = d.setdefault("recovery", {})
        rb.setdefault("joints", {})[own] = dict(
            kind="mirror",
            confidence=conf,
            input_confidence=in_conf,
            input_position=[float(v) for v in x],
            moved_pct_bl=dp,
            verified_by=ver2,
            evidence=dict(mev, input_check=lo.get("evidence")),
            by="mandible_mirror",
        )
        rb["n_recovered"] = len(rb["joints"])
        mev["placed"] = True
        moved.add(own)
        log[own] = dict(lo, recovered=True, confidence=conf, provenance=prov)


def check(d, limbs_dir, reg_markers=None, names_idx=None, mirror=None, V_reg=None):
    """d: joint product (after RECOVER); limbs_dir: <limbs>/<name>; reg_markers: (55, 3) virtual markers of the first
    registration (scan frame, um) or None; names_idx: {joint name: row}. Returns (d, log): d is modified in place for
    accepted bases. mirror: options of the mirror placement (None = off, see MIRROR_DEFAULTS); V_reg: the first
    registration's mesh (scan frame, um), needed by the mirror placement."""
    setup()
    from fitter_3d.antscan_registration.parts.limbrec.recover import (
        DEFAULTS as RD,
    )  # the coxa-socket tolerances of the recovery step, not a copy

    SOCK_MIRROR_BL, SOCK_REG_BL, IDENT_MARGIN_BL = RD["sock_mirror_bl"], RD["sock_reg_bl"], RD["ident_margin_bl"]
    BL = float(d.get("body_length_um") or 0.0)
    log = {}
    if BL <= 0:
        return d, log
    meta = {}
    lj = os.path.join(limbs_dir or "", "limbs.json")
    if limbs_dir and os.path.isfile(lj):
        meta = json.load(open(lj)).get("limbs", {})
    usable0 = {n: _usable(d, n) for n in ("ma_l", "ma_r")}  # as the input holds them (not what this check accepts)
    miss0 = list((d.get("completeness") or {}).get("missing_joints") or [])
    for own, other, limb in SIDES:
        x = _pos(d, own)
        if x is None or usable0[own]:
            continue
        ev = dict(input_confidence=(d.get("confidence") or {}).get(own))
        why = []
        q = meta.get(limb) or {}
        ev["centreline"] = q.get("status")
        if q.get("status") in (None, "no_path"):
            why.append("no centreline for this mandible")
        ver = []
        xo = _pos(d, other)
        if xo is not None and other not in miss0:
            ev["mirror_pct"] = float(np.linalg.norm(x - _mirror(d, xo)) / BL * 100)
            ev["mirror_partner"] = "usable" if usable0[other] else "below the cut"
            if ev["mirror_pct"] <= 100 * SOCK_MIRROR_BL:
                ver.append("socket (mirror)" if usable0[other] else "socket (mirror of the partner base below the cut)")
        if reg_markers is not None:
            m_own, m_oth = reg_markers[names_idx[own]], reg_markers[names_idx[other]]
            ev["registration_pct"] = float(np.linalg.norm(x - m_own) / BL * 100)
            ev["registration_other_pct"] = float(np.linalg.norm(x - m_oth) / BL * 100)
            if ev["registration_pct"] <= 100 * SOCK_REG_BL:
                ver.append("socket (registration)")
            if ev["registration_pct"] > ev["registration_other_pct"] + 100 * IDENT_MARGIN_BL:
                why.append("nearer to the other mandible's registered socket")
        if not any(v in ("socket (mirror)", "socket (registration)") for v in ver):
            why.append("no socket evidence within tolerance (a usable partner's mirror image or the registration)")
        ev["verified_by"] = ver
        if why:
            log[own] = dict(recovered=False, reasons=why, evidence=ev)
            continue
        conf = min(0.30 + 0.05 * (len(ver) - 1), 0.35)
        prov = f"recovered (lowconf; verified: {', '.join(ver)})"
        d["confidence"][own] = conf
        d.setdefault("provenance", {})[own] = prov
        comp = d.setdefault("completeness", {})
        if own in (comp.get("missing_joints") or []):
            comp["missing_joints"] = [m for m in comp["missing_joints"] if m != own]
        rb = d.setdefault("recovery", {})
        rb.setdefault("joints", {})[own] = dict(
            kind="lowconf",
            confidence=conf,
            input_confidence=ev["input_confidence"],
            input_position=[float(v) for v in x],
            moved_pct_bl=0.0,
            verified_by=ver,
            evidence=ev,
            by="mandible_check",
        )
        rb["n_recovered"] = len(rb["joints"])
        log[own] = dict(recovered=True, confidence=conf, provenance=prov, evidence=ev)
    if mirror is not None and reg_markers is not None and V_reg is not None:
        _mirror_place(
            d, log, meta, reg_markers, names_idx, V_reg, usable0, BL, SOCK_REG_BL, IDENT_MARGIN_BL, mirror, limbs_dir
        )
    return d, log
