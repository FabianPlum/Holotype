"""Tests of the trunk-joint options of fitter_3d/antscan_joints (all off by default), without scan data:

- --trunk-midplane split (steps.py ensemble, method/trunk/midplane.py): a neck the four states place two against two on
  either side of a mirror-symmetric mesosoma is projected onto the estimated plane before the ensemble, the joint
  becomes confident, the input state products stay byte for byte (also behind directory links, REVIEW-TB B1) and the
  per-state copies in OUT/states_midplane reproduce the picked position (the registration intake's states_match); a
  copy target outside the output is refused; an options-off rerun reproduces the off product; a joint inside the dead
  band, states whose planes disagree, or a joint all states place on the same side (split mode) move nothing;
- the deep-constriction choice of b_a_1 (trunk.CFG b1_deep_rel / b1_deep_ratio) on a synthetic radius profile;
- --trunk-pool-neck: a neck split two against two by one rule along a uniform tube is pooled and marked; placements
  made by different rules are not pooled.

    pytest tests/test_antscan_trunk_options.py      (from the repository root)
"""

import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import fitter_3d.antscan_joints as AJ  # noqa: E402
from fitter_3d.antscan_registration import intake as IN  # noqa: E402
from tests.test_antscan_joints import rot, write_state  # noqa: E402

PKG = os.path.dirname(AJ.__file__)
NAME, BL = "synth_trunk", 2000.0


def add_core(sd, R, o, shift_y=0.0, pitch=10.0):
    """trunk.npz of a state with an opened trunk core: a mirror-symmetric ellipsoidal mesosoma (tpart 1) between b_a_1
    (x = -0.05 BL) and the neck (x = 0.30 BL), symmetric about canonical y = shift_y (scan = canonical @ R + o)."""
    f = f"{sd}/trunk/{NAME}/trunk.npz"
    z = dict(np.load(f))
    lo = np.array([-0.10, -0.12, -0.12]) * BL
    n = np.ceil(np.array([0.45, 0.24, 0.24]) * BL / pitch).astype(int)
    g = lo + np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing="ij"), -1) * pitch
    c, ax = np.array([0.125 * BL, shift_y, 0.0]), np.array([0.18, 0.07, 0.08]) * BL
    inside = (((g - c) / ax) ** 2).sum(-1) <= 1.0
    tp = np.full(n, -1, np.int8)
    tp[inside] = 1
    z.update(tpart=tp, lo=lo, pitch=pitch, R=R, origin=o)
    np.savez(f, **z)


def set_neck(sd, R, o, y, x=0.30):
    """move b_t = b_h of a state product to canonical (x BL, y BL, 0)."""
    f = f"{sd}/proposals/{NAME}/{NAME}_joints.json"
    P = json.load(open(f))
    p = (np.array([x, y, 0.0]) * BL @ R + o).tolist()
    P["joints_scan"]["b_t"] = P["joints_scan"]["b_h"] = p
    json.dump(P, open(f, "w"))


def make(work, ys, shifts=(0.0, 0.0, 0.0, 0.0), xs=(0.30, 0.30, 0.30, 0.30), rules=None, seed=3):
    rng = np.random.default_rng(seed)
    R, o = rot(rng), rng.normal(0, 300, 3)
    for i, k in enumerate(AJ.STATES):
        sd = f"{work}/states/{k}/final"
        write_state(sd, NAME, R, o, BL)
        add_core(sd, R, o, shifts[i] * BL)
        set_neck(sd, R, o, ys[i], xs[i])
        if rules is not None:
            f = f"{sd}/trunk/{NAME}/trunk.json"
            t = json.load(open(f))
            t["joint_rules"] = {"neck": rules[i]}
            json.dump(t, open(f, "w"))
    return R, o


def ensemble(work, *opts):
    r = subprocess.run(
        [
            sys.executable,
            os.path.join(PKG, "steps.py"),
            "ensemble",
            "--names",
            NAME,
            "--work",
            str(work),
            "--states",
            ",".join(AJ.STATES),
            "--sub",
            "final",
            "--out",
            str(work),
            *opts,
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    return json.load(open(f"{work}/proposals/{NAME}/{NAME}_joints.json"))


def states(work):
    return [json.load(open(f"{work}/states/{k}/final/proposals/{NAME}/{NAME}_joints.json")) for k in AJ.STATES]


def copies(work):
    return [json.load(open(f"{work}/states_midplane/{k}/final/proposals/{NAME}/{NAME}_joints.json")) for k in AJ.STATES]


def tree_bytes(root):
    return {
        os.path.join(dp, f): open(os.path.join(dp, f), "rb").read()
        for dp, _, fs in os.walk(root, followlinks=True)
        for f in fs
    }


def test_midplane_projects_a_split_lateral_neck(tmp_path):
    ys = (0.024, 0.024, -0.024, -0.024)  # 2.4 % BL to either side: the hollow-ring split of the shell meshes
    R, o = make(tmp_path / "off", ys)
    off = ensemble(tmp_path / "off")
    assert off["confidence"]["b_h"] < 0.3  # the 2-2 split collapses the frozen ensemble's confidence
    # the inputs live elsewhere; the run's states folder is a directory link to them (production layout)
    R, o = make(tmp_path / "inputs", ys)
    (tmp_path / "on").mkdir()
    os.symlink(tmp_path / "inputs" / "states", tmp_path / "on" / "states")
    before = tree_bytes(tmp_path / "inputs")
    on = ensemble(tmp_path / "on", "--trunk-midplane", "split")
    y = (np.asarray(on["joints_scan"]["b_h"]) - o) @ R[1]
    assert abs(y) < 0.002 * BL  # onto the mesosoma's mirror plane (canonical y = 0)
    assert on["confidence"]["b_h"] > 0.8 and on["joints_scan"]["b_t"] == on["joints_scan"]["b_h"]
    rec = on["ensemble"]["trunk_midplane"]
    assert rec["joints"]["neck"]["agreement_pct_bl"] < 0.35 and set(rec["changed_states"]) == set(AJ.STATES)
    assert on["ensemble_options"] == {"trunk_midplane": "split"}
    assert tree_bytes(tmp_path / "inputs") == before  # the inputs are never written (B1)
    cp = copies(tmp_path / "on")
    assert all("trunk_midplane" in s for s in cp)
    assert IN.states_match(on, cp) == 1.0  # the registration's intake finds the picked position in the copies
    ensemble(tmp_path / "on", "--trunk-midplane", "split")  # a second pass: the same copies
    assert copies(tmp_path / "on") == cp
    # options off on the tree that ran with the option: the off product, and no copies are left
    again = ensemble(tmp_path / "on")
    assert again["joints_scan"] == off["joints_scan"] and again["confidence"] == off["confidence"]
    assert not os.path.exists(f"{tmp_path}/on/states_midplane/s0/final/proposals/{NAME}")
    # a copy target that resolves into the input tree is refused; nothing is written there
    (tmp_path / "bad").mkdir()
    os.symlink(tmp_path / "inputs" / "states", tmp_path / "bad" / "states")
    os.symlink(tmp_path / "inputs" / "states", tmp_path / "bad" / "states_midplane")
    bad = ensemble(tmp_path / "bad", "--trunk-midplane", "split")
    assert bad["status"] == "failed" and "refused" in bad["error"]
    assert tree_bytes(tmp_path / "inputs") == before


def test_midplane_dead_band_and_plane_agreement_guard(tmp_path):
    # within the dead band (0.3 % BL < 0.5): nothing moves, no state product is rewritten, the product equals the off run
    ys = (0.003, 0.003, -0.003, -0.003)
    make(tmp_path / "off", ys)
    make(tmp_path / "on", ys)
    off = ensemble(tmp_path / "off")
    on = ensemble(tmp_path / "on", "--trunk-midplane", "split")
    assert on["ensemble"]["trunk_midplane"]["changed_states"] == []
    assert on["joints_scan"] == off["joints_scan"] and on["confidence"] == off["confidence"]
    assert copies(tmp_path / "on") == states(tmp_path / "on")  # byte copies of the unmoved state products
    # the states' planes disagree (one state's core 1 % BL to the side): nothing moves although the joint is lateral
    make(tmp_path / "dis", (0.024, 0.024, -0.024, -0.024), shifts=(0.0, 0.01, 0.0, 0.0))
    d = ensemble(tmp_path / "dis", "--trunk-midplane", "split")
    j = d["ensemble"]["trunk_midplane"]["joints"]["neck"]
    assert j["agreement_pct_bl"] > 0.35 and "disagree" in j["why"] and not j["moved"]
    assert not any("trunk_midplane" in s for s in copies(tmp_path / "dis"))
    # all four states on the same side (a turned head of a real scan): split mode leaves it, mesosoma mode projects
    make(tmp_path / "one", (0.015, 0.015, 0.015, 0.015))
    d = ensemble(tmp_path / "one", "--trunk-midplane", "split")
    j = d["ensemble"]["trunk_midplane"]["joints"]["neck"]
    assert "two-sided" in j["why"] and not j["moved"]
    assert not any("trunk_midplane" in s for s in copies(tmp_path / "one"))
    make(tmp_path / "one_m", (0.015, 0.015, 0.015, 0.015))
    d = ensemble(tmp_path / "one_m", "--trunk-midplane", "mesosoma")
    assert len(d["ensemble"]["trunk_midplane"]["joints"]["neck"]["moved"]) == 4


def test_b1_deep_choice_on_a_radius_profile():
    sys.path.insert(0, os.path.join(PKG, "method", "trunk"))
    import trunk as T

    s = np.linspace(0.0, BL, 701)

    # gaster-first radius profile (piecewise linear, um): gaster bulb, waist constrictions at 30 / 38 %, the
    # propodeum-petiole constriction at 45 % (radius `deep` x 300), mesosoma with a groove at 63 % (`groove` x 300)
    # between a propodeal and a promesonotal bulb, neck at 82 %, head; the legs attach behind the groove (the
    # promesonotal bulb then is the mesosoma bulb and the groove lies inside the frozen waist search interval)
    def profile(groove, deep):
        k = [
            (0, 5),
            (5, 200),
            (15, 300),
            (25, 200),
            (30, 60),
            (34, 200),
            (38, 40),
            (41, 200),
            (45, deep * 300),
            (50, 250),
            (57, 290),
            (63, groove * 300),
            (69, 300),
            (76, 260),
            (82, 60),
            (90, 280),
            (98, 200),
            (100, 5),
        ]
        return np.interp(s, [x * BL / 100 for x, _ in k], [y for _, y in k])

    att = np.where((s > 0.64 * BL) & (s < 0.78 * BL), 10.0, 0.0)

    def b1(r, **cfg):
        old = dict(T.CFG)
        T.CFG.update(cfg)
        try:
            f, rw, rs = T.profile_features(s, r, att, BL)
            J, info = T.place_trunk_joints(s, r, rw, rs, f, BL)
        finally:
            T.CFG.clear()
            T.CFG.update(old)
        return J["b_a_1"][0] / BL, info

    r = profile(groove=0.50, deep=0.08)
    a0, i0 = b1(r)
    assert abs(a0 - 0.63) < 0.01 and "b_a_1_deep_choice" not in i0  # frozen: the groove (rel 0.54 <= 0.6)
    a1, i1 = b1(r, b1_deep_rel=0.47)
    assert abs(a1 - 0.45) < 0.01 and i1["b_a_1_deep_choice"]["reselected"]  # option: the deep constriction
    # two near-equal candidates (rel 0.43 behind 0.59, ratio 1.35 < 1.5): left to the frozen rule
    r2 = profile(groove=0.55, deep=0.40)
    a2, _ = b1(r2)
    a3, i3 = b1(r2, b1_deep_rel=0.47)
    c = i3["b_a_1_deep_choice"]
    assert a3 == a2 and abs(c["deep_pctBL"] - 45) < 1 and c["ratio"] < 1.5 and not c["reselected"]


def test_pool_neck_one_rule_only(tmp_path):
    xs = (0.31, 0.31, 0.29, 0.29)  # 2 % BL apart along the (uniform) trunk tube, two against two
    make(tmp_path / "off", (0, 0, 0, 0), xs=xs, rules=["neck_constriction"] * 4)
    off = ensemble(tmp_path / "off")
    make(tmp_path / "one", (0, 0, 0, 0), xs=xs, rules=["neck_constriction"] * 4)
    one = ensemble(tmp_path / "one", "--trunk-pool-neck")
    assert one["joint_detail"]["b_h"]["ens"].get("pooled") and one["confidence"]["b_h"] > off["confidence"]["b_h"]
    assert IN.states_match(one, states(tmp_path / "one")) == 1.0  # pooled joints are not counted
    make(tmp_path / "mix", (0, 0, 0, 0), xs=xs, rules=["neck_constriction"] * 2 + ["neck_no_head_bulb_min"] * 2)
    mix = ensemble(tmp_path / "mix", "--trunk-pool-neck")
    assert not mix["joint_detail"]["b_h"]["ens"].get("pooled")
    assert mix["joints_scan"]["b_h"] == off["joints_scan"]["b_h"]
    assert "different rules" in mix["ensemble"]["trunk_pooled"]["b_h"]["why"]
