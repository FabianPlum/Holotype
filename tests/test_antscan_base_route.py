"""Tests of the BASE-ROUTE option of the joint method (fitter_3d/antscan_joints/method/assemble/base_route.py), without
scan data:

- the neck on a route profile (last valley beyond the trochanter zone) and the acceptance rules;
- the per-state rule on a hand-made voxel 'ant' (trunk box with a mesosoma path, a coxa joined by a narrow neck): the
  coxa base moves to the neck with the trochanter's confidence; a front leg moves only when ALONG's base is grossly
  off; nothing in the input product is modified;
- the ensemble's confidence rule (a moved base keeps a confidence above ALONG's only when >= 3 states agree on tr; an
  unmoved pick keeps exactly ALONG's confidence, REVIEW-TB M1);
- the shared-entry exclusion caps only a base the options would move (REVIEW-TB M2);
- the plumbing: without the option the folds command and the resume plan are the shipped ones; a product made with
  another setting makes its folds step run again; the same for the trunk and ensemble options (REVIEW-TB B1 b).

    pytest tests/test_antscan_base_route.py            (from the repository root)
"""

import copy
import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import fitter_3d.antscan_joints as AJ  # noqa: E402
from fitter_3d.antscan_joints import run as RUN  # noqa: E402
from tests.test_antscan_joints import rot, write_state  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(AJ.__file__), "method", "assemble"))
import base_route as BR  # noqa: E402


def test_neck_profile_and_acceptance():
    BL = 1000.0
    s = np.arange(0, 200, 1.0)  # 1 um spacing, 20 % BL of route
    X = np.c_[s, np.zeros_like(s), np.zeros_like(s)]
    # tr at the start (trochanter neck, D 6) -> coxa bulb (D 20) -> coxa-trunk neck at 80 um (D 10) -> trunk (D 40)
    D = np.interp(s, [0, 5, 40, 80, 120, 199], [8, 6, 20, 10, 40, 40])
    k, dep = BR.neck_from_profile(X, D, e=110, BL=BL)
    assert abs(s[k] - 80) <= 2 and dep == pytest.approx(2.0, rel=0.05)
    assert BR.accept(X, dep, X + [0, 1.0, 0], BL) == (True, "ok")
    assert not BR.accept(X, 1.02, X, BL)[0]  # no valley: rejected
    assert not BR.accept(X, dep, X + [0, 30.0, 0], BL)[0]  # the route starts 3 % BL off the limb's own centreline
    # two necks in the same place: the limb with the longer route arc is the intruder
    assert BR.intruders({"L2": ((0, 0, 0), 50.0), "L3": ((2, 0, 0), 90.0), "R2": ((500, 0, 0), 50.0)}, BL) == {
        "L3": "L2"
    }


def _synthetic_state(tmp_path, BL=1000.0):
    """TRUNK product of a voxel 'ant' (pitch 4 um): a trunk box (mesosoma path along x) and two legs at y > 0:
    'L2' = a coxa ball (r 40) joined to the trunk by a short cylinder neck (r 14), 'L1' the same further forward.
    Returns (trunk_dir, product, the neck centres)."""
    pitch, shape = 4.0, (120, 90, 50)
    I, J, K = np.meshgrid(*[np.arange(n) for n in shape], indexing="ij")
    P = np.stack([I, J, K], -1) * pitch  # lo = 0, R = identity, origin = 0
    occ = (P[..., 1] < 120) & (P[..., 2] > 40) & (P[..., 2] < 160) & (P[..., 0] > 20) & (P[..., 0] < 460)  # trunk
    necks, trs = {}, {}
    for ch, x0 in (("L2", 200.0), ("L1", 360.0)):
        c = np.array([x0, 178.0, 100.0])  # coxa centre (ball r 40: y 138 .. 218)
        occ |= np.linalg.norm(P - c, axis=-1) < 40
        a, b = np.array([x0, 110.0, 100.0]), np.array([x0, 145.0, 100.0])  # neck cylinder trunk (y < 120) -> coxa
        t = np.clip(((P - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
        occ |= np.linalg.norm(P - (a + t[..., None] * (b - a)), axis=-1) < 14
        necks[ch] = np.array([x0, 130.0, 100.0])  # middle of the exposed neck (y 120 .. 140)
        trs[ch] = c + [0, 36.0, 0]  # the trochanter joint on the far side of the coxa
    tpart = np.where(occ & (P[..., 1] < 100), 1, -1).astype(np.int8)
    TX = np.c_[np.linspace(40, 440, 60), np.full(60, 50.0), np.full(60, 100.0)]
    d = tmp_path / "trunk" / "spec"
    d.mkdir(parents=True)
    np.savez(
        d / "trunk.npz",
        shape=np.array(shape),
        occ=np.packbits(occ.ravel()),
        lo=np.zeros(3),
        pitch=pitch,
        R=np.eye(3),
        origin=np.zeros(3),
        T_X=TX,
        T_r=np.full(60, 50.0),
        T_part=np.ones(60, int),
        tpart=tpart,
    )
    json.dump({"BL_um": BL}, open(d / "trunk.json", "w"))
    names = [f"l_{i}_{j}_{s}" for s in "lr" for i in "123" for j in ("co", "tr")]
    prop = {
        "status": "ok",
        "body_length_um": BL,
        "frame": {"rotation": np.eye(3).tolist(), "origin_scan": [0, 0, 0]},
        "joints_scan": {k: None for k in names},
        "joints_canonical": {k: None for k in names},
        "confidence": {k: 0.0 for k in names},
        "provenance": {k: "null" for k in names},
        "joint_detail": {},
        "completeness": {"missing_joints": [], "flags": []},
        "method": "test",
    }
    for ch in ("L1", "L2"):
        prop["joints_scan"][f"l_{ch[1]}_tr_l"] = trs[ch].tolist()
        prop["confidence"][f"l_{ch[1]}_tr_l"] = 0.8
    return str(tmp_path / "trunk"), prop, necks


def test_per_state_rule_on_a_voxel_ant(tmp_path):
    tdir, prop, necks = _synthetic_state(tmp_path)
    # ALONG's bases: L2 deep in the trunk (1.6 % BL past the neck), L1 0.5 % BL from its neck (not grossly off)
    prop["joints_scan"]["l_2_co_l"] = (necks["L2"] + [0, -60.0, 0]).tolist()
    prop["joints_scan"]["l_1_co_l"] = (necks["L1"] + [0, -5.0, 0]).tolist()
    prop["confidence"].update({"l_2_co_l": 0.2, "l_1_co_l": 0.6})
    before = copy.deepcopy(prop)
    out, rep = BR.apply(prop, tdir, None, "spec")
    assert prop == before  # the input is not modified
    co2 = np.asarray(out["joints_scan"]["l_2_co_l"])
    assert np.linalg.norm(co2 - necks["L2"]) < 0.015 * 1000  # within 1.5 % BL of the neck (coxa-trunk junction)
    assert out["confidence"]["l_2_co_l"] == 0.8 and out["joint_detail"]["l_2_co_l"]["base_route"]["applied"]
    assert out["joint_detail"]["l_2_co_l"]["base_route"]["old_xyz"] == before["joints_scan"]["l_2_co_l"]
    assert out["joints_scan"]["l_1_co_l"] == before["joints_scan"]["l_1_co_l"]  # front leg kept (gross rule)
    assert rep["legs"]["L2"]["action"] == "moved" and rep["legs"]["L1"]["action"] == "none"
    out2, _ = BR.apply(prop, tdir, None, "spec", {"front": "always"})
    assert np.linalg.norm(np.asarray(out2["joints_scan"]["l_1_co_l"]) - necks["L1"]) < 15
    out3, _ = BR.apply(prop, tdir, None, "spec", {"front": "always", "mid_hind": "never"})
    assert out3["joints_scan"]["l_2_co_l"] == before["joints_scan"]["l_2_co_l"]  # mid leg untouched
    assert out3["joints_scan"]["l_1_co_l"] == out2["joints_scan"]["l_1_co_l"]
    with pytest.raises(ValueError):
        BR.apply(prop, tdir, None, "spec", {"frnt": "always"})


def test_ensemble_confidence_rule():
    BL = 1000.0

    def state(tr, co, conf, moved, old=(0.0, 0.0, 0.0), old_conf=0.05):
        det = {"base_route": {"applied": True, "old_xyz": list(old), "old_conf": old_conf}} if moved else {}
        return {
            "prod": {
                "joints_scan": {"l_2_tr_l": list(tr), "l_2_co_l": list(co)},
                "confidence": {"l_2_tr_l": 0.8, "l_2_co_l": conf},
                "provenance": {"l_2_tr_l": "scan_feature", "l_2_co_l": "scan_feature (base_route)"},
                "joint_detail": {"l_2_co_l": det},
            }
        }

    def medoid(Q):
        Q = np.asarray(Q, float)
        Dm = np.linalg.norm(Q[:, None] - Q[None], axis=2)
        m = int(np.argmin(Dm.sum(1)))
        return m, Dm[m]

    g = lambda x: 1.0 / (1.0 + (x / 2.0) ** 2)  # noqa: E731
    keep = ["s0", "s1", "s2", "s3"]
    trs = [(100, 0, 0), (101, 0, 0), (102, 0, 0), (100, 3, 0)]  # 4 states agree on tr within 1 % BL
    S = {k: state(t, (80, 0, 0), 0.8, True, old=(60 + i * 30, 0, 0)) for i, (k, t) in enumerate(zip(keep, trs))}
    r = BR.ensemble_cap("l_2_co_l", "L2", keep, S, keep, BL, 1.0, g, medoid)
    assert r["allowed"] and r["n_tr_agree"] == 4 and r["n_moved"] == 4
    assert r["cap"] == pytest.approx(0.05 * g(6.0), abs=1e-3)  # ALONG's old placements spread 6 % BL
    S["s2"] = state((150, 0, 0), (80, 0, 0), 0.8, True)
    S["s3"] = state((100, 40, 0), (80, 0, 0), 0.8, True)
    r = BR.ensemble_cap("l_2_co_l", "L2", keep, S, keep, BL, 1.0, g, medoid)
    assert not r["allowed"] and r["n_tr_agree"] == 2
    S = {k: state(t, (80, 0, 0), 0.8, True, old=(60 + i * 30, 0, 0)) for i, (k, t) in enumerate(zip(keep, trs))}
    r = BR.ensemble_cap("l_2_co_l", "L2", keep, S, keep, BL, 1.0, g, medoid, picked_moved=False)
    assert not r["allowed"]  # the medoid is an ALONG placement: other states' necks may not raise its confidence
    S0 = {k: state(t, (80, 0, 0), 0.8, False) for k, t in zip(keep, trs)}
    assert BR.ensemble_cap("l_2_co_l", "L2", keep, S0, keep, BL, 1.0, g, medoid) is None  # option off: no rule


def test_shared_entry_excludes_only_a_moved_base(monkeypatch):
    """M2: a front base the gate keeps is not capped because its neck coincides with a mid leg's; a front base the
    options would move is still excluded when its route reached the trunk through that mid leg's coxa."""
    BL = 1000.0
    tr = {"L1": (100.0, 50.0, 0.0), "L2": (60.0, 50.0, 0.0)}
    names = [f"l_{i}_{j}_{s}" for s in "lr" for i in "123" for j in ("co", "tr")]

    class Grid:  # every route is the tr point repeated; the neck per leg comes from `necks`
        def box(self, pts):
            return None

        def route(self, p, part, box):
            return np.tile(np.asarray(p, float), (5, 1))

        def core_fraction(self, a, b):
            return 0.0

    def run(co1, arcs):
        necks = {tr["L1"]: ((5.0, 0.0, 0.0), arcs[0]), tr["L2"]: ((6.0, 0.0, 0.0), arcs[1])}

        def neck(g, path, BL=None):
            x, arc = necks[tuple(path[0])]
            return dict(
                xyz=np.array(x), arc_um=arc, depth=2.0, route=path, d_neck_um=1.0, d_bulb_um=2.0, neck_i=1, entry_i=2
            )

        monkeypatch.setattr(BR, "neck_on_route", neck)
        monkeypatch.setattr(BR, "accept", lambda *a: (True, "ok"))
        prop = {
            "status": "ok",
            "body_length_um": BL,
            "frame": {"rotation": np.eye(3).tolist(), "origin_scan": [0, 0, 0]},
            "joints_scan": {k: None for k in names},
            "joints_canonical": {k: None for k in names},
            "confidence": {k: 0.0 for k in names},
            "provenance": {k: "null" for k in names},
            "joint_detail": {},
            "completeness": {"missing_joints": [], "flags": []},
            "method": "test",
        }
        for ch, p in tr.items():
            prop["joints_scan"][f"l_{ch[1]}_tr_l"] = list(p)
            prop["confidence"][f"l_{ch[1]}_tr_l"] = 0.8
        prop["joints_scan"]["l_1_co_l"], prop["confidence"]["l_1_co_l"] = list(co1), 0.6
        prop["joints_scan"]["l_2_co_l"], prop["confidence"]["l_2_co_l"] = [0.0, 0.0, 0.0], 0.7
        return BR.apply(prop, None, None, "spec", {"front": "gross", "mid_hind": "never"}, grid=Grid())

    # L1's neck 0.5 % BL from ALONG's base (not grossly off) and on L2's neck, L1 the longer route: kept as it is
    out, rep = run((0.0, 0.0, 0.0), (100.0, 50.0))
    assert rep["legs"]["L1"]["action"] == "none" and out["confidence"]["l_1_co_l"] == 0.6
    # ALONG's base 5.5 % BL off (the gate would move it), the route reached the trunk through L2: excluded
    out, rep = run((-50.0, 0.0, 0.0), (100.0, 50.0))
    assert rep["legs"]["L1"]["action"] == "excluded" and out["confidence"]["l_1_co_l"] == BR.INTRUDER_CONF
    assert out["joints_scan"]["l_1_co_l"] == [-50.0, 0.0, 0.0]
    # ... and moved when L2's route is the longer one (L2 is left alone: mid_hind=never)
    out, rep = run((-50.0, 0.0, 0.0), (50.0, 100.0))
    assert rep["legs"]["L1"]["action"] == "moved" and out["joints_scan"]["l_1_co_l"] == [5.0, 0.0, 0.0]
    assert out["confidence"]["l_2_co_l"] == 0.7 and out["joints_scan"]["l_2_co_l"] == [0.0, 0.0, 0.0]


def test_unmoved_pick_keeps_along_confidence(tmp_path):
    """M1: one state's neck must not lower the confidence of an ALONG placement the ensemble picks."""
    sys.path.insert(0, os.path.join(os.path.dirname(AJ.__file__), "method", "ensemble"))
    import ensemble as EN

    rng = np.random.default_rng(5)
    R, o, BL, n, j = rot(rng), rng.normal(0, 300, 3), 2000.0, "spec", "l_1_co_l"

    def states(work, moved):
        st = []
        for k in AJ.STATES:
            sd = f"{work}/{k}"
            write_state(sd, n, R, o, BL)
            if moved and k == "s0":  # this state's BASE-ROUTE neck lies 3 % BL from ALONG's base
                f = f"{sd}/proposals/{n}/{n}_joints.json"
                P = json.load(open(f))
                old = P["joints_scan"][j]
                P["joints_scan"][j] = (np.asarray(old) + 0.03 * BL * R[1]).tolist()
                P.setdefault("joint_detail", {})[j] = {
                    "base_route": {"applied": True, "old_xyz": old, "old_conf": P["confidence"][j]}
                }
                json.dump(P, open(f, "w"))
            st.append((k, sd))
        return st

    off, _, _ = EN.ensemble(n, states(tmp_path / "off", False), s3_dir=None)
    on, _, _ = EN.ensemble(n, states(tmp_path / "on", True), s3_dir=None)
    br = on["joint_detail"][j]["ens"]["base_route"]
    assert not br["picked_moved"] and br["conf_uncapped"] < off["confidence"][j]  # the neck widened the spread
    assert on["confidence"][j] == off["confidence"][j] and on["joints_scan"][j] == off["joints_scan"][j]


def test_plumbing_off_by_default(tmp_path):
    w, n = str(tmp_path), "spec"
    c0 = RUN.cmd_of(w, "s0", "folds", n, "m.stl")
    assert "--base-route" not in c0 and c0[-2:] == ["--grid", RUN.FOLDS_GRID]  # the shipped command
    opts = RUN.check_base_route('{"front": "gross"}')
    c1 = RUN.cmd_of(w, "s0", "folds", n, "m.stl", {"base_route": opts})  # the run options dict (with TRUNK's keys)
    assert c1[: len(c0)] == c0 and c1[len(c0) :] == [
        "--base-route",
        "--base-route-opts",
        json.dumps(opts, sort_keys=True),
    ]
    with pytest.raises(Exception):
        RUN.check_base_route('{"front": "sometimes"}')
    for k in ("s0",):  # every step done; the folds product made WITHOUT the option
        for s in AJ.STEPS:
            if s in AJ.STAGES:
                f = f"{w}/states/{k}/{s}/{n}/stage_done.json"
            elif s == "thin":
                f = f"{w}/states/{k}/steps/{n}_thin.json"
            else:
                f = f"{w}/states/{k}/{'thin' if s == 'assemble' else 'final'}/proposals/{n}/{n}_joints.json"
            os.makedirs(os.path.dirname(f), exist_ok=True)
            json.dump({"status": "ok"}, open(f, "w"))
    fin, _ = RUN.stale_plan(w, [n], ["s0"])
    assert (n, "s0", "folds") in fin  # option off: the shipped plan
    fin, _ = RUN.stale_plan(w, [n], ["s0"], base_route=opts)
    assert (n, "s0", "folds") not in fin and (n, "s0", "assemble") in fin  # made without the option: folds again
    f = f"{w}/states/s0/final/proposals/{n}/{n}_joints.json"
    json.dump({"status": "ok", "base_route": {"options": opts}}, open(f, "w"))
    assert (n, "s0", "folds") in RUN.stale_plan(w, [n], ["s0"], base_route=opts)[0]
    assert (n, "s0", "folds") not in RUN.stale_plan(w, [n], ["s0"])[0]
    # the trunk and ensemble options are recorded in the markers too (REVIEW-TB B1 b)
    topt, eopt = {"b1_deep_rel": 0.47, "b1_deep_ratio": 1.5}, {"trunk_midplane": "split"}
    e = f"{w}/proposals/{n}/{n}_joints.json"
    os.makedirs(os.path.dirname(e))
    json.dump({"status": "ok"}, open(e, "w"))
    fin, ens = RUN.stale_plan(w, [n], ["s0"], base_route=opts)
    assert (n, "s0", "trunk") in fin and ("ens", n) in ens
    assert ("ens", n) not in RUN.stale_plan(w, [n], ["s0"], base_route=opts, ens=eopt)[1]
    fin, ens = RUN.stale_plan(w, [n], ["s0"], base_route=opts, trunk=topt)
    assert not any(x in fin for x in [(n, "s0", s) for s in AJ.STEPS]) and ("ens", n) not in ens
    json.dump({"status": "ok", "trunk_options": topt}, open(f"{w}/states/s0/trunk/{n}/stage_done.json", "w"))
    json.dump({"status": "ok", "ensemble_options": eopt}, open(e, "w"))
    fin, ens = RUN.stale_plan(w, [n], ["s0"], base_route=opts, trunk=topt, ens=eopt)
    assert all((n, "s0", s) in fin for s in AJ.STEPS) and ("ens", n) in ens
    assert (n, "s0", "trunk") not in RUN.stale_plan(w, [n], ["s0"], base_route=opts)[0]  # and back without
