"""Tests of the registration options `tube_tip_tol_bl` (leg tip joint as a tube-warp anchor beside the centreline's free
end) and `f_reach_gate` / `f_reach_robust` / `f_reach_coxa` / `f_reach_dir` / `f_reach_labels` (fine stage of the
trunk parts): numpy / torch only, no scan, no truth, no network; a few seconds on the CPU.

    pytest tests/test_fitter_3d_geomreg_reach_options.py        (from the repository root; CPU)
"""

import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fitter_3d.geomreg import geom, snap, surface, tubes
from fitter_3d.geomreg.model import template

PKL = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "3D_model_prep", "OmniAnt_25PCs_joint_limited.pkl"
)
pytestmark = pytest.mark.skipif(not os.path.isfile(PKL), reason="model pkl not found")
BL = 1.3


@pytest.fixture(scope="module")
def tpl():
    return template(PKL)


def leg_limb(tpl, limb="L1", r=0.01, tip_offset=0.0):
    """limb product of one leg whose centreline runs exactly through the rest template's stations (root first), radius
    r tapering to 0 over the last 5 points (as the joint method's centrelines do at the free end); the tip joint is put
    tip_offset beside the free end (perpendicular to the last centreline step), the way a claw tip lies"""
    st = tpl.limb_stations(4)[limb]
    M = np.stack([s_["w"] for s_ in st["stations"]]) @ tpl.V0
    X = np.concatenate([np.linspace(M[q], M[q + 1], 20, endpoint=False) for q in range(len(M) - 1)] + [M[-1:]])
    s = geom.polyline_arclen(X)
    rr = np.full(len(X), r)
    rr[-5:] = np.linspace(r, 0.0, 5)
    js = st["joints"]
    P = tpl.marker_regressor() @ tpl.V0
    t = X[-1] - X[-2]
    n = np.cross(t, [0.0, 0.0, 1.0])
    P[js[-1]] = X[-1] + tip_offset * n / np.linalg.norm(n)
    arcs = np.zeros(len(js))
    dist = np.zeros(len(js))
    for a, j in enumerate(js):
        d = np.linalg.norm(X - P[j], axis=1)
        arcs[a], dist[a] = s[d.argmin()], d.min()
    return dict(X=X, s=s, r=rr, joints=js, arcs=arcs, dist=dist, core_s=0.0)


def test_options_off_by_default_and_known():
    """the options exist, are off by default, and check_opts accepts them (unknown keys stay an error)"""
    assert surface.OPTS["tube_tip_tol_bl"] is None
    assert surface.OPTS["f_reach_gate"] is None and surface.OPTS["f_reach_robust"] is None
    assert surface.OPTS["f_reach_coxa"] is False and surface.OPTS["f_reach_dir"] == "both"
    assert surface.OPTS["f_reach_labels"] == "compatible"
    surface.check_opts(
        {
            "tube_tip_tol_bl": 0.02,
            "f_reach_gate": [0.06, 0.03],
            "f_reach_robust": 0.01,
            "f_reach_coxa": True,
            "f_reach_dir": "s2t",
            "f_reach_labels": "own",
        }
    )
    with pytest.raises(ValueError):
        surface.check_opts({"f_reach_gates": [0.06, 0.03]})


def test_tip_tolerance_accepts_a_tip_beside_the_free_end_only(tpl):
    """a tip 1.2 % BL beside the centreline's free end: rejected by the frozen rule (radius 0 there, floor 0.6 % BL),
    accepted with tip_tol_bl 0.02, rejected again at 0.01; a tip that projects onto the middle of the tarsus is never
    accepted; the other joints of the chain are not touched by the option"""
    L = leg_limb(tpl, tip_offset=0.012 * BL)
    ok0 = tubes.usable_joints(L, BL)
    assert ok0[:-1].all() and not ok0[-1]
    ok2 = tubes.usable_joints(L, BL, tip_tol_bl=0.02)
    assert ok2.all() and np.array_equal(ok2[:-1], ok0[:-1])
    assert not tubes.usable_joints(L, BL, tip_tol_bl=0.01)[-1]
    # a wrong tip: 1.2 % BL beside the MIDDLE of a thin tarsus (foot point 4 % BL proximal of the free end; radius
    # 0.3 % BL, so the frozen rule rejects it too)
    Lm = dict(L)
    Lm["arcs"] = L["arcs"].copy()
    Lm["arcs"][-1] = L["s"][-1] - 0.04 * BL
    Lm["r"] = np.full_like(L["r"], 0.003 * BL)
    assert not tubes.usable_joints(Lm, BL)[-1]
    assert not tubes.usable_joints(Lm, BL, tip_tol_bl=0.02)[-1]
    # legs only
    assert tubes.leg_tip_tol("L1", 0.02) == 0.02 and tubes.leg_tip_tol("AL", 0.02) is None
    assert tubes.leg_tip_tol("R3", None) is None


def test_tube_warp_warps_the_tarsus_with_the_tip_tolerance(tpl):
    """the defect in miniature: the scan tarsus is thicker than the template's; the tip joint lies on a 'claw' beside
    the centreline's end. Frozen: the tarsus segment is not warped (rigid continuation, template girth). With the
    option: it is warped, its girth follows the scan, and every vertex outside the tarsus is unchanged"""
    L = leg_limb(tpl, r=0.03, tip_offset=0.012 * BL)
    spec = SimpleNamespace(tpl=tpl, BL=BL, limbs=SimpleNamespace(limbs={"L1": L}), support=np.ones(tpl.nJ, bool))
    A, b = np.tile(np.eye(3), (tpl.nJ, 1, 1)), np.zeros((tpl.nJ, 3))
    V = snap.blend(tpl, tpl.V0, A, b)
    off, _, i_off = tubes.tube_warp(spec, V, per_bone=4, radial=True, warp_coxa=False)
    on, _, i_on = tubes.tube_warp(spec, V, per_bone=4, radial=True, warp_coxa=False, tip_tol_bl=0.02)
    assert "l_1_ta_l" not in i_off["L1"]["segments"] and "tip_by_tip_tol" not in i_off["L1"]
    assert "l_1_ta_l" in i_on["L1"]["segments"] and i_on["L1"]["tip_by_tip_tol"] is True
    ta = tpl.dom == tpl.idx["l_1_ta_l"]
    # girth of the tarsus about the centreline: the warp scales it towards the scan radius
    tX = L["X"]

    def girth(Vx):
        return np.median(np.min(np.linalg.norm(Vx[ta][:, None] - tX[None], axis=2), axis=1))

    assert girth(on) > 1.5 * girth(off)
    # vertices without weight on the leg chain are unchanged; within the chain the proximal segments move only by the
    # warp's shared numerics (the tangent step and the radial-scale median filter see the added tarsus stations)
    js = [tpl.idx[n] for n in ("l_1_co_l", "l_1_tr_l", "l_1_fe_l", "l_1_ti_l", "l_1_ta_l", "l_1_pt_l")]
    w_chain = tpl.W[:, js].sum(1)
    assert np.array_equal(on[w_chain == 0], off[w_chain == 0])
    prox = (tpl.W[:, js[:3]].sum(1) == w_chain) & (w_chain > 0)  # coxa, femur, tibia only
    assert np.linalg.norm(on[prox] - off[prox], axis=1).max() < 0.002 * BL


def test_reach_weights_reweight_only_the_masked_pairs():
    """reach_w: the masked pairs get the robust weight at the same median but the larger floor; the others keep
    theirs; an empty mask returns the weights unchanged"""
    r = torch.tensor([0.001, 0.002, -0.001, 0.03, 0.04, 0.0015])
    floor = 0.0015
    w = surface.robust_w(r, floor)
    mask = torch.tensor([False, False, False, True, True, False])
    w2 = surface.reach_w(r, mask, w, 0.01)
    assert torch.equal(w2[~mask], w[~mask])
    assert (w2[mask] > 5 * w[mask]).all()  # a 3-4 % residual: about 0.01 at the floor 0.0015, 0.2-0.3 at 0.01
    s = max(1.4826 * float(r.abs().median()), 0.01) * 2.0
    assert torch.allclose(w2[mask], 1.0 / (1.0 + (r[mask] / s) ** 2))
    assert torch.equal(surface.reach_w(r, torch.zeros(6, dtype=torch.bool), w, 0.01), w)
