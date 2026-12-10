"""Fold check of the registered limb bases (diagnostic only: no status code, class or registration reads it).

A registered coxa can fold at its base when the surface stages pull its body against the marker term (an eccentric
base marker, see geomreg.model's option limb_base_marker), and a coxa can end as a flattened sheet that crosses itself.
Per limb base j (the 6 coxae, both scapes; geomreg.model.LIMB_BASES) a fixed region of the template is checked:
vertices with summed skinning weight of j's subtree >= 0.02 and station <= 0.6 along the rest ring marker -> chain
child ring marker (in part lengths); "own" faces = region faces whose three vertices are dominated by j.
  self      pairs of own faces that cross each other (exact segment-triangle test; pairs sharing a vertex skipped): the
            part's skin folded through itself
  hairpin   region edges whose two face normals are more than HAIRPIN_DEG apart (a fold back of the surface)
  spike     region vertices farther than SPIKE_ABS mean incident edge lengths from their one-ring centroid and more than
            SPIKE_REL x the same measure on the rest template
  flag      self >= FLAG_SELF or spike >= FLAG_SPIKE
Cheap: numpy only, about 0.1 s per specimen for the 8 bases.

    python -m fitter_3d.antscan_registration.foldcheck --run OUT --names NAMES [--csv OUT.csv]
writes one row per specimen and limb base (default OUT/limb_base_folds.csv).
"""

import argparse
import csv
import os

import numpy as np

HAIRPIN_DEG = 150.0
SPIKE_ABS = 0.8
SPIKE_REL = 3.0
FLAG_SELF = 6
FLAG_SPIKE = 2
_G = {}


def _setup(tpl):
    key = id(tpl)
    if _G.get("key") == key:
        return _G
    from fitter_3d.geomreg.model import LIMB_BASES

    M = tpl.marker_regressor()
    mk = M @ tpl.V0
    regions = {}
    for n in LIMB_BASES:
        j = tpl.idx[n]
        c = [k for k in tpl.children[j] if not tpl.names[k].startswith("w_")][0]
        d = tpl.W[:, tpl.descendants(j)].sum(1)
        u = mk[c] - mk[j]
        L = np.linalg.norm(u)
        s = (tpl.V0 - mk[j]) @ (u / L) / L
        rv = (d >= 0.02) & (s <= 0.6)
        rf = rv[tpl.F].all(1)
        regions[n] = dict(
            v=np.where(rv)[0],
            e=np.where(rf[tpl.EF].all(1))[0],
            own=np.where(rf & (tpl.dom[tpl.F] == j).all(1))[0],
        )
    nb = [[] for _ in range(tpl.nV)]
    for a, b in tpl.E:
        nb[a].append(b)
        nb[b].append(a)
    deg = np.array([len(x) for x in nb])
    rows = np.repeat(np.arange(tpl.nV), deg)
    cols = np.concatenate([np.asarray(x, int) for x in nb])
    _G.clear()
    _G.update(key=key, regions=regions, rows=rows, cols=cols, deg=deg)
    _G["lap0"] = _lap(tpl.V0)
    return _G


def _lap(V):
    """distance of each vertex from its one-ring centroid in units of its mean incident edge length"""
    g = _G
    cen = np.zeros_like(V)
    np.add.at(cen, g["rows"], V[g["cols"]])
    cen /= g["deg"][:, None]
    el = np.zeros(len(V))
    np.add.at(el, g["rows"], np.linalg.norm(V[g["cols"]] - V[g["rows"]], axis=1))
    el /= g["deg"]
    return np.linalg.norm(V - cen, axis=1) / np.maximum(el, 1e-30)


def _seg_tri(p, q, a, b, c, eps=1e-12):
    """(n,) bool: segment p-q crosses triangle abc (proper crossing; vectorised over rows)"""
    n = np.cross(b - a, c - a)
    dp, dq = ((p - a) * n).sum(1), ((q - a) * n).sum(1)
    cross = (dp * dq) < 0
    t = dp / np.where(np.abs(dp - dq) > eps, dp - dq, 1.0)
    x = p + t[:, None] * (q - p)
    s1 = (np.cross(b - a, x - a) * n).sum(1)
    s2 = (np.cross(c - b, x - b) * n).sum(1)
    s3 = (np.cross(a - c, x - c) * n).sum(1)
    inside = ((s1 >= 0) & (s2 >= 0) & (s3 >= 0)) | ((s1 <= 0) & (s2 <= 0) & (s3 <= 0))
    return cross & inside


def self_crossings(V, F, faces):
    """number of pairs among `faces` (indices into F) that cross each other (pairs sharing an edge are skipped; pairs
    sharing one vertex test only the edges opposite that vertex, as morpho's mesh check does)"""
    faces = np.asarray(faces, int)
    if len(faces) < 2:
        return 0
    T = V[F[faces]]
    lo, hi = T.min(1), T.max(1)
    i, k = np.triu_indices(len(faces), 1)
    ov = ((lo[i] <= hi[k]) & (lo[k] <= hi[i])).all(1)
    i, k = i[ov], k[ov]
    fi, fk = F[faces[i]], F[faces[k]]
    eq = fi[:, :, None] == fk[:, None, :]
    ns = eq.sum((1, 2))
    keep = ns < 2
    i, k, fi, eq, ns = i[keep], k[keep], fi[keep], eq[keep], ns[keep]
    if not len(i):
        return 0
    A, B = T[i], T[k]
    hit = np.zeros(len(i), bool)
    ea, eb = eq.any(2), eq.any(1)  # (n, 3): corner shared with the other face
    for X, Y, sh in ((A, B, ea), (B, A, eb)):
        for c0, (e0, e1) in ((2, (0, 1)), (0, (1, 2)), (1, (2, 0))):
            # with one shared corner only the edge opposite it (it does not touch the shared corner) is tested
            use = (ns == 0) | sh[:, c0]
            hit |= use & _seg_tri(X[:, e0], X[:, e1], Y[:, 0], Y[:, 1], Y[:, 2])
    return int(hit.sum())


def check(tpl, V):
    """{limb base: dict(self, hairpin, spike, flag)} for the registered vertices V (template order)"""
    g = _setup(tpl)
    V = np.asarray(V, float)
    F = tpl.F
    nrm = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-30)
    cosf = (nrm[tpl.EF[:, 0]] * nrm[tpl.EF[:, 1]]).sum(1)
    lap = _lap(V)
    spike = (lap > SPIKE_ABS) & (lap > SPIKE_REL * np.maximum(g["lap0"], 1e-6))
    out = {}
    for n, R in g["regions"].items():
        r = dict(
            self=self_crossings(V, F, R["own"]),
            hairpin=int((cosf[R["e"]] < np.cos(np.radians(HAIRPIN_DEG))).sum()),
            spike=int(spike[R["v"]].sum()),
        )
        r["flag"] = bool(r["self"] >= FLAG_SELF or r["spike"] >= FLAG_SPIKE)
        out[n] = r
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True, help="output folder of the registration pipeline (registration/<name>.npz)")
    ap.add_argument("--names", required=True)
    ap.add_argument("--csv", default=None)
    ap.add_argument("--model", default=None)
    a = ap.parse_args(argv)
    from fitter_3d.antscan_registration import read_names, setup
    from fitter_3d.geomreg.model import template

    tpl = template(setup(a.model))
    out = a.csv or os.path.join(a.run, "limb_base_folds.csv")
    n_flag = 0
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["name", "limb_base", "self", "hairpin", "spike", "flag"])
        for name in read_names(a.names):
            p = os.path.join(a.run, "registration", f"{name}.npz")
            if not os.path.isfile(p):
                continue
            with np.load(p, allow_pickle=True) as z:
                V = np.asarray(z["V_final"], float)
            for b, r in check(tpl, V).items():
                w.writerow([name, b, r["self"], r["hairpin"], r["spike"], int(r["flag"])])
                n_flag += r["flag"]
    print(f"-> {out} ({n_flag} flagged limb bases)")


if __name__ == "__main__":
    main()
