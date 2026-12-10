"""BASE-ROUTE (option of the joint method, OFF by default): coxa bases from the medial route of the coxa.

Why. PATHS ends a leg centreline where it first touches TRUNK's ball-opened trunk core and runs a STRAIGHT extension
(paths_A cfg ext_pct, 6 % BL) towards the core centroid; ALONG places the coxa base `co` on that centreline with a core
prior that puts it about 1.6 % BL beyond the core entry. A coxa about as thick as the opening radius becomes part of
the opened core (the centreline then misses the true base by 4 to 5 % BL), and on a coxa whose base is not where the
centreline first touches the core `co` is wrong whatever its arc. The trochanter joint `tr` (distal end of the coxa)
is placed reliably.

What, per state and per leg (step `folds`, after FOLDS; the trunk grid and the limb product of the same state):
  route    min-cost medial route (cost 1 / D^2, D = distance to the surface, the PATHS cost) on TRUNK's own occupancy
           grid, from the voxel of largest D within 3 voxels of the placed `tr` to the trunk-path voxels of the
           mesosoma (T_X with T_part == 1); skimage MCP_Geometric, one field per state, box = trunk core + starts
           + MARGIN_PCT.
  neck     D along the route (3-sample smoothing); trunk-tube entry e = first route point within ENTRY_K x T_r of a
           trunk-path sample; trochanter zone i_t = least D within TR_ZONE_PCT of arc from the start; the neck is the
           LAST local minimum i in (i_t, e + ENTRY_MARGIN_PCT] with depth >= LAST_MIN_DEPTH, depth = min(max D on
           [i_t, i), max D after i) / D[i] (else the deepest valley).
  accept   depth >= DEPTH_MIN, and the route's first DEV_ARC_PCT of arc stays within DEV_MAX_PCT of the limb's own
           centreline (a route that starts in a touching neighbour is rejected).
  shared   two accepted necks within SHARE_PCT of each other: the limb with the longer route arc reached the trunk
           through the other limb's coxa. Its `co` is NOT moved; its confidence is capped at INTRUDER_CONF (an
           EXCLUSION of a doubtful joint, not a fix; recorded as such). Only a limb the options would otherwise move
           is excluded (after the front gate, front='never' and mid_hind='never'; REVIEW-TB M2): a base the options
           leave alone keeps ALONG's confidence. Every accepted neck still counts as the other limb (a neck that a
           moved limb shares with a limb left alone is that limb's base, not the moved limb's).
  front    (options['front'] == 'gross', the default) the FRONT legs (L1, R1) take the neck only when ALONG's `co` is
           grossly off: the neck lies more than FRONT_GROSS_PCT from ALONG's `co`, or the opened trunk core covers more
           than FRONT_CORE_FRAC of the straight segment ALONG `co` -> `tr`, or ALONG placed no `co`. Reason (BUILD-BASE,
           development registrations): the template's front coxa is eccentric to its base marker (the skin-weight ring centroid
           of the registration's marker regressor lies 0.30 coxa lengths medial of the centre of the coxa's proximal
           fifth in the rest mesh), so a front `co` at the true junction centre puts the registered front coxa body
           about 2 % BL lateral of the true one; ALONG's medially biased `co` partly compensates. 'always' = every leg
           (as the experimental v6), 'never' = front legs untouched. options['mid_hind']: 'neck' (default) or 'never'
           (mid and hind legs untouched; e.g. for AntScan scans, where the annotated mid / hind bases lie about
           0.3 to 0.6 % BL deeper than the neck and which convention is right is not settled).
  moved    `co` = neck point; confidence = that state's `tr` confidence (the neck is routed from `tr`: a wrong `tr`
           gives a wrong neck, a right `tr` a right one; the valley depth above DEPTH_MIN does not predict the error
           on the development data); provenance 'scan_feature (base_route ...)'; joint_detail.<co>.base_route keeps
           the old position and confidence (the ensemble uses them, see ensemble_cap: a moved base keeps a confidence
           above ALONG's only when it is the picked placement and >= TR_AGREE_MIN states agree on `tr`).
Antennal sockets are not touched. Nothing here reads truth, names or per-specimen constants; constants are in % BL or
dimensionless.

  apply(prop, trunk_dir, limbs_dir, name, options) -> (new prop, report)       (the per-state rule)
  ensemble_cap(...)                                                              (the ensemble's confidence rule)
"""

import copy
import json
import os

import numpy as np

VERSION = "base_route 1.0 (BUILD-BASE 2026-11-18; from DIAG-BASE-JOINTS v6 with the VERIFY corrections)"
LEGS = ("L1", "L2", "L3", "R1", "R2", "R3")
FRONT = ("L1", "R1")

ENTRY_K = 1.2  # trunk tube = balls of ENTRY_K x T_r around the trunk path samples (dimensionless)
MARGIN_PCT = 6.0  # crop box margin around the opened trunk core and the start points (% BL; = PATHS' extension)
ENTRY_MARGIN_PCT = 1.0  # the neck may lie this far (arc, % BL) beyond the trunk-tube entry
LAST_MIN_DEPTH = 1.1  # the LAST valley at least this deep is the neck (else the deepest valley)
TR_ZONE_PCT = 2.0  # the trochanter neck lies within this arc (% BL) of the route start (the placed tr)
DEPTH_MIN = 1.05  # a valley shallower than this (no coxa-trunk neck on the route): co stays
DEV_ARC_PCT = 2.0  # the route's first DEV_ARC_PCT of arc (from tr) ...
DEV_MAX_PCT = 1.5  # ... must stay within this distance (% BL) of the limb's own centreline, else co stays
SHARE_PCT = 0.5  # two limbs whose necks lie this close (% BL) share one entry into the trunk
INTRUDER_CONF = 0.15  # confidence cap of the co of the limb that reached that entry through the other's coxa
FRONT_GROSS_PCT = 2.0  # front legs: the neck replaces ALONG's co only when it lies farther than this (% BL) ...
FRONT_CORE_FRAC = 0.25  # ... or when the opened trunk core covers more than this share of ALONG's co -> tr segment
TR_AGREE_PCT = 1.0  # ensemble: states agree on tr when within this (% BL) of the states' tr medoid ...
TR_AGREE_MIN = 3  # ... and a moved co may keep a confidence above ALONG's only when at least this many states agree

DEFAULT_OPTIONS = {"front": "gross", "mid_hind": "neck"}
FRONT_RULES = ("gross", "always", "never")
MID_HIND_RULES = ("neck", "never")


def omni(ch, j):
    return f"l_{ch[1]}_{j}_{ch[0].lower()}"


def check_options(options):
    """options dict (None = defaults) -> complete dict; ValueError for unknown keys or values."""
    o = dict(DEFAULT_OPTIONS)
    for k, v in (options or {}).items():
        if k not in DEFAULT_OPTIONS:
            raise ValueError(f"base_route: unknown option {k!r} (known: {sorted(DEFAULT_OPTIONS)})")
        o[k] = v
    if o["front"] not in FRONT_RULES:
        raise ValueError(f"base_route: front must be one of {FRONT_RULES}, not {o['front']!r}")
    if o["mid_hind"] not in MID_HIND_RULES:
        raise ValueError(f"base_route: mid_hind must be one of {MID_HIND_RULES}, not {o['mid_hind']!r}")
    return o


# ------------------------------------------------------------------------------------------------ TRUNK grid + route
class Grid:
    """TRUNK's occupancy grid of one state (trunk.npz), its distance field and the trunk path."""

    def __init__(self, trunk_dir, name):
        from scipy import ndimage
        from scipy.spatial import cKDTree

        d = os.path.join(trunk_dir, name)
        z = np.load(os.path.join(d, "trunk.npz"))
        tj = json.load(open(os.path.join(d, "trunk.json")))
        self.shape = tuple(int(x) for x in z["shape"])
        self.occ = np.unpackbits(z["occ"])[: int(np.prod(self.shape))].reshape(self.shape).astype(bool)
        self.lo, self.pitch = np.asarray(z["lo"], float), float(z["pitch"])
        self.R, self.o = np.asarray(z["R"], float), np.asarray(z["origin"], float)
        self.TX, self.Tr, self.Tp = np.asarray(z["T_X"], float), np.asarray(z["T_r"], float), np.asarray(z["T_part"])
        self.tpart = np.asarray(z["tpart"])
        self.BL = float(tj["BL_um"])
        self.D = ndimage.distance_transform_edt(self.occ)
        self.tree = cKDTree(self.TX)
        self._mcp = {}

    def ijk(self, P):
        q = (np.atleast_2d(np.asarray(P, float)) - self.o) @ self.R.T
        return np.clip(np.rint((q - self.lo) / self.pitch).astype(int), 0, np.array(self.shape) - 1)

    def xyz(self, ijk):
        return (self.lo + np.asarray(ijk, float) * self.pitch) @ self.R + self.o

    def box(self, pts):
        m = int(np.ceil(MARGIN_PCT / 100 * self.BL / self.pitch))
        P = np.vstack([np.argwhere(self.tpart >= 0), self.ijk(pts)])
        return np.maximum(P.min(0) - m, 0), np.minimum(P.max(0) + m + 1, np.array(self.shape))

    def start_voxel(self, p):
        """the voxel of largest D within 3 voxels of p (a joint on the surface may sit just outside the occupancy)."""
        q = self.ijk(p)[0]
        lo, hi = np.maximum(q - 3, 0), np.minimum(q + 4, np.array(self.shape))
        sub = self.D[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]
        if sub.max() <= 0:
            return None
        return tuple(np.array(np.unravel_index(int(np.argmax(sub)), sub.shape)) + lo)

    def field(self, part, box):
        """min-cost field from the trunk-path voxels of `part` inside the box (cached per part and box)."""
        from skimage.graph import MCP_Geometric

        key = (part, tuple(box[0]), tuple(box[1]))
        if key not in self._mcp:
            lo, hi = box
            sl = tuple(slice(a, b) for a, b in zip(lo, hi))
            occ, D = self.occ[sl], self.D[sl]
            t = self.ijk(self.TX[self.Tp == part]) - lo
            ok = np.all((t >= 0) & (t < np.array(occ.shape)), axis=1)
            tgt = [tuple(x) for x in t[ok] if occ[tuple(x)]]
            if not tgt:
                self._mcp[key] = None
            else:
                m = MCP_Geometric(np.where(occ, 1.0 / np.maximum(D, 0.5) ** 2, np.inf))
                cc = m.find_costs(tgt)[0]
                self._mcp[key] = (m, cc, lo)
        return self._mcp[key]

    def route(self, p, part, box):
        f = self.field(part, box)
        s0 = self.start_voxel(p)
        if f is None or s0 is None:
            return None
        m, cc, lo = f
        s = tuple(np.array(s0) - lo)
        if not all(0 <= s[i] < cc.shape[i] for i in range(3)) or not np.isfinite(cc[s]):
            return None
        return np.asarray(m.traceback(s))[::-1] + lo  # start first

    def core_fraction(self, a, b):
        """share of the straight segment a -> b (sampled at half the voxel pitch) inside the opened trunk core."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        n = max(2, int(np.ceil(np.linalg.norm(b - a) / (0.5 * self.pitch))) + 1)
        P = a[None] + np.linspace(0.0, 1.0, n)[:, None] * (b - a)[None]
        q = (P - self.o) @ self.R.T
        k = np.rint((q - self.lo) / self.pitch).astype(int)
        ok = np.all((k >= 0) & (k < np.array(self.shape)), axis=1)
        inside = np.zeros(len(P), bool)
        inside[ok] = self.tpart[tuple(k[ok].T)] >= 0
        return float(inside.mean())


# ------------------------------------------------------------------------------------------------ neck on a route
def arclen(X):
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]


def neck_from_profile(X, D, e, BL):
    """(index, depth) of the coxa-trunk neck on a route X (start = tr) with surface distance D and trunk-tube entry e.
    Candidates: local minima of D (3-sample smoothing) beyond the trochanter zone's least D and up to
    e + ENTRY_MARGIN_PCT; depth = min(max D from the trochanter zone on before i, max D after i) / D[i]. The LAST
    candidate with depth >= LAST_MIN_DEPTH is the neck, else the deepest candidate, else e (depth 1)."""
    n = len(D)
    Ds = np.convolve(np.r_[D[0], D, D[-1]], np.ones(3) / 3, mode="valid")
    s = arclen(X)
    lim = min(n - 2, int(np.searchsorted(s, s[min(e, n - 1)] + ENTRY_MARGIN_PCT / 100 * BL)))
    zt = max(1, int(np.searchsorted(s, TR_ZONE_PCT / 100 * BL)))
    i_t = int(np.argmin(Ds[: min(zt, n - 1) + 1]))
    best, bi, last, last_d = 0.0, None, None, 1.0
    cmax = np.full(n, -np.inf)
    cmax[i_t:] = np.maximum.accumulate(Ds[i_t:])
    rmax = np.maximum.accumulate(Ds[::-1])[::-1]
    for i in range(i_t + 1, lim + 1):
        if Ds[i] <= Ds[i - 1] and Ds[i] <= Ds[i + 1]:
            dep = min(cmax[i - 1], rmax[i + 1]) / max(Ds[i], 1e-6)
            if dep > best:
                best, bi = dep, i
            if dep >= LAST_MIN_DEPTH:
                last, last_d = i, dep
    if last is not None:
        return last, last_d
    if bi is None:
        return min(e, n - 1), 1.0
    return bi, best


def dist_poly(P, X):
    A, B = X[:-1], X[1:]
    AB = B - A
    L2 = np.maximum((AB * AB).sum(1), 1e-12)
    out = np.empty(len(P))
    for i, p in enumerate(P):
        t = np.clip(((p - A) * AB).sum(1) / L2, 0, 1)
        out[i] = np.min(np.linalg.norm(A + t[:, None] * AB - p, axis=1))
    return out


def accept(route, depth, centreline, BL):
    """(ok, reason): a neck is rejected when the route has no coxa-trunk valley (depth < DEPTH_MIN) or when it leaves
    its own limb at once (the route's first DEV_ARC_PCT of arc strays more than DEV_MAX_PCT from the centreline)."""
    if depth < DEPTH_MIN:
        return False, f"no coxa-trunk valley on the route (depth {depth:.2f})"
    if centreline is not None and len(centreline) > 1:
        s = arclen(route)
        dev = float(dist_poly(route[s <= DEV_ARC_PCT / 100 * BL], np.asarray(centreline, float)).max() / BL * 100)
        if dev > DEV_MAX_PCT:
            return False, f"route leaves its own limb ({dev:.2f} % BL off the centreline within {DEV_ARC_PCT:g} % BL)"
    return True, "ok"


def intruders(necks, BL):
    """{limb: other}: when two accepted necks lie within SHARE_PCT of each other, the limb with the longer route arc
    from its tr to the neck passed through the other limb's coxa. necks: {limb: (xyz, arc_um)}."""
    out = {}
    ks = sorted(necks)
    for i, a in enumerate(ks):
        for b in ks[i + 1 :]:
            if np.linalg.norm(np.asarray(necks[a][0]) - np.asarray(necks[b][0])) <= SHARE_PCT / 100 * BL:
                x, y = (a, b) if necks[a][1] > necks[b][1] else (b, a)
                out[x] = y
    return out


def neck_on_route(g, path_ijk, BL=None):
    """the neck on a route given as voxel indices (BL: the product's body length; default the trunk's)."""
    BL = g.BL if BL is None else BL
    X = g.xyz(path_ijk)
    D = g.D[tuple(path_ijk.T)] * g.pitch
    dd, ii = g.tree.query(X, k=min(8, len(g.TX)))
    dd, ii = np.atleast_2d(dd), np.atleast_2d(ii)
    inside = (dd <= ENTRY_K * np.maximum(g.Tr[ii], 0)).any(1)
    e = int(np.argmax(inside)) if inside.any() else len(X) - 1
    k, dep = neck_from_profile(X, D, e, BL)
    return dict(
        xyz=X[k],
        neck_i=int(k),
        entry_i=e,
        d_neck_um=float(D[k]),
        d_bulb_um=float(D[: k + 1].max()),
        depth=float(dep),
        route=X,
        D=D,
        arc_um=float(arclen(X)[k]),
    )


# ------------------------------------------------------------------------------------------------ the per-state rule
def apply(prop, trunk_dir, limbs_dir, name, options=None, grid=None):
    """Per-state BASE-ROUTE on one joint product (status ok). Returns (new product, report). The input is not
    modified. trunk_dir/<name>/trunk.{npz,json}: the state's TRUNK product; limbs_dir/<name>/limbs.npz: its limb
    product (for the acceptance test)."""
    o = check_options(options)
    out = copy.deepcopy(prop)
    rep = {"version": VERSION, "options": o, "legs": {}}
    if prop.get("status") != "ok":
        rep["skipped"] = "product status is not ok"
        return out, rep
    BLp = float(prop["body_length_um"])
    js, cf = prop["joints_scan"], prop["confidence"]
    starts = {ch: js.get(omni(ch, "tr")) for ch in LEGS}
    g = grid if grid is not None else Grid(trunk_dir, name)
    lz = None
    f_limbs = os.path.join(limbs_dir, name, "limbs.npz") if limbs_dir else None
    if f_limbs and os.path.isfile(f_limbs):
        lz = np.load(f_limbs)
    pts = np.array([v for v in starts.values() if v is not None], float)
    res = {}
    if len(pts):
        box = g.box(pts)
        for ch in LEGS:
            p = starts[ch]
            if p is None:
                rep["legs"][ch] = {"action": "none", "why": "no tr"}
                continue
            path = g.route(np.asarray(p, float), 1, box)
            if path is None or len(path) < 3:
                rep["legs"][ch] = {"action": "none", "why": "no route from tr to the mesosoma path"}
                continue
            r = neck_on_route(g, path, BLp)
            C = lz[ch + "_X"] if lz is not None and ch + "_X" in lz.files else None
            ok, why = accept(r["route"], r["depth"], C, BLp)
            if not ok:
                rep["legs"][ch] = {"action": "none", "why": "neck rejected: " + why, "depth": round(r["depth"], 3)}
                out.setdefault("joint_detail", {}).setdefault(omni(ch, "co"), {})["base_route"] = {
                    "version": VERSION,
                    "applied": False,
                    "why": "neck rejected: " + why,
                }
                continue
            res[ch] = r
    else:
        for ch in LEGS:
            rep["legs"][ch] = {"action": "none", "why": "no tr"}
    intr = intruders({ch: (r["xyz"], r["arc_um"]) for ch, r in res.items()}, BLp)
    Rm = np.asarray(prop["frame"]["rotation"], float)
    org = np.asarray(prop["frame"]["origin_scan"], float)
    for ch in LEGS:
        if ch not in res:
            continue
        r = res[ch]
        jco, jtr = omni(ch, "co"), omni(ch, "tr")
        if ch not in FRONT and o["mid_hind"] == "never":  # untouched (no move, no exclusion); its neck still counts
            rep["legs"][ch] = {"action": "none", "why": "mid / hind leg (option mid_hind=never)"}  # for shared entries
            continue
        old, old_c = js.get(jco), cf.get(jco)
        x = np.asarray(r["xyz"], float)
        moved_pct = None if old is None else float(np.linalg.norm(np.asarray(old, float) - x) * 100 / BLp)
        det = {
            "version": VERSION,
            "old_xyz": old,
            "old_conf": old_c,
            "neck_xyz": x.tolist(),
            "neck_from_old_pct": None if moved_pct is None else round(moved_pct, 3),
            "depth": round(float(r["depth"]), 3),
            "d_neck_um": round(r["d_neck_um"], 2),
            "d_bulb_um": round(r["d_bulb_um"], 2),
            "neck_i": r["neck_i"],
            "entry_i": r["entry_i"],
            "n_route": int(len(r["route"])),
        }
        if ch in FRONT and o["front"] == "never":
            det.update(applied=False, why="front leg (option front=never)")
            out.setdefault("joint_detail", {}).setdefault(jco, {})["base_route"] = det
            rep["legs"][ch] = {"action": "none", "why": det["why"]}
            continue
        if ch in FRONT and o["front"] == "gross" and old is not None:
            cfr = g.core_fraction(old, starts[ch])
            det["core_frac_old_seg"] = round(cfr, 3)
            if not (moved_pct > FRONT_GROSS_PCT or cfr > FRONT_CORE_FRAC):
                det.update(
                    applied=False,
                    why=f"front leg: ALONG's co not grossly off (neck {moved_pct:.2f} % BL "
                    f"away <= {FRONT_GROSS_PCT:g}, core share of co->tr {cfr:.2f} <= {FRONT_CORE_FRAC:g})",
                )
                out.setdefault("joint_detail", {}).setdefault(jco, {})["base_route"] = det
                rep["legs"][ch] = {"action": "none", "why": det["why"]}
                continue
        if ch in intr:  # only a leg the options would move (REVIEW-TB M2: never one the gate or front=never keeps)
            c_new = round(min(float(old_c or 0.0), INTRUDER_CONF), 3)
            out["confidence"][jco] = c_new
            det.update(
                applied=False,
                excluded=True,
                conf_capped_to=INTRUDER_CONF,
                why=f"route enters the trunk through the base of {intr[ch]} (shared entry): co kept, "
                "confidence capped (an exclusion, not a fix)",
            )
            out.setdefault("joint_detail", {}).setdefault(jco, {})["base_route"] = det
            rep["legs"][ch] = {"action": "excluded", "why": det["why"], "conf": c_new}
            continue
        c_new = float(cf.get(jtr) or 0.0)
        out["joints_scan"][jco] = x.tolist()
        out["joints_canonical"][jco] = (Rm @ (x - org)).tolist()
        out["confidence"][jco] = c_new
        out["provenance"][jco] = "scan_feature (base_route: neck on the medial route tr -> mesosoma path)"
        det.update(applied=True, conf_from=jtr)
        out.setdefault("joint_detail", {}).setdefault(jco, {})["base_route"] = det
        if (out.get("null_reasons") or {}).get(jco) is not None:
            out["null_reasons"].pop(jco, None)
        miss = (out.get("completeness") or {}).get("missing_joints")
        if isinstance(miss, list) and jco in miss:
            out["completeness"]["missing_joints"] = [m for m in miss if m != jco]
            out["completeness"]["complete"] = len(out["completeness"]["missing_joints"]) == 0
        rep["legs"][ch] = {
            "action": "moved",
            "moved_pct": None if moved_pct is None else round(moved_pct, 3),
            "conf": round(c_new, 3),
            "depth": round(float(r["depth"]), 3),
        }
    out["method"] = prop.get("method", "") + f" | {VERSION} (front={o['front']})"
    out["base_route"] = {
        "version": VERSION,
        "options": o,
        "moved": sorted(c for c, v in rep["legs"].items() if v.get("action") == "moved"),
        "excluded": sorted(c for c, v in rep["legs"].items() if v.get("action") == "excluded"),
    }
    return out, rep


def apply_file(prop_file, trunk_dir, limbs_dir, name, options=None):
    """apply() on a product file, written back in place (the folds step's call). Returns the report."""
    P = json.load(open(prop_file))
    if P.get("status") != "ok":
        return {"skipped": "product status is not ok"}
    out, rep = apply(P, trunk_dir, limbs_dir, name, options)
    json.dump(out, open(prop_file, "w"), indent=1, default=float)
    return rep


# ------------------------------------------------------------------------------------------------ the ensemble's rule
def ensemble_cap(nm, ch, clus, S, keep, BL, lfac, g_spread, medoid, picked_moved=True):
    """Confidence rule of the ensemble for a coxa base `nm` of leg `ch` that BASE-ROUTE moved in at least one of the
    agreeing states `clus`. The confidence ALONG's own placements would have given (old positions and confidences of
    the per-state records, the ensemble's formula) is the cap, unless (a) the picked placement (the medoid) is itself a
    moved one, and (b) at least TR_AGREE_MIN of the kept states place `tr` within TR_AGREE_PCT of their medoid (a moved
    co inherits its state's tr: only an agreed tr may raise it). (a): a neck of one state must not raise the confidence
    of an ALONG placement of the others by shrinking their spread (AntScan Prionopelta, front coxa 7 % BL off).
    Returns None (no state moved it) or dict(cap, n_tr_agree, n_moved, picked_moved, allowed)."""
    moved, old = 0, []
    n_null = 0
    for k in clus:
        P = S[k]["prod"]
        if "template" in (P["provenance"].get(nm) or ""):
            continue
        det = ((P.get("joint_detail") or {}).get(nm) or {}).get("base_route") or {}
        if det.get("applied"):
            moved += 1
            v, c = det.get("old_xyz"), det.get("old_conf")
        else:
            v, c = P["joints_scan"].get(nm), P["confidence"].get(nm)
        if v is None:
            n_null += 1
        else:
            old.append((np.asarray(v, float), float(c or 0.0)))
    if not moved:
        return None
    if not old or len(old) < n_null:
        cap = 0.0
    else:
        m, d = medoid([p for p, _ in old])
        sp = float(d.max()) * 100.0 / BL
        cap = float(np.median([c for _, c in old])) * lfac * (len(old) / len(clus)) * g_spread(sp)
    jtr = omni(ch, "tr")
    T = []
    for k in keep:
        P = S[k]["prod"]
        v = P["joints_scan"].get(jtr)
        if v is not None and "template" not in (P["provenance"].get(jtr) or ""):
            T.append(np.asarray(v, float))
    n_agree = 0
    if T:
        m, d = medoid(T)
        n_agree = int((d * 100.0 / BL <= TR_AGREE_PCT).sum())
    return dict(
        cap=round(cap, 3),
        n_tr_agree=n_agree,
        n_moved=moved,
        picked_moved=bool(picked_moved),
        allowed=bool(picked_moved) and n_agree >= TR_AGREE_MIN,
    )
