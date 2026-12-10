"""Tests of the tube-warp option `tube_root_pose` (geomreg.surface.OPTS; tubes.chain_pose, tubes.tube_warp
root_pose_maps): numpy only, no scan, no truth, no network; a few seconds on the CPU.

The defect it removes: the root ring of a limb tube (scape base, 0.14 skinning weight on the head) and the root joint's
marker ring are dragged sideways in the linear blend when the trunk part's map and the limb's map disagree; the tube
warp then measures the root ring against a root station that is off the limb axis and carries it off the limb.

pytest tests/test_fitter_3d_geomreg_tube_root_pose.py        (from the repository root; CPU)
"""

import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fitter_3d.geomreg import geom, snap, surface, tubes
from fitter_3d.geomreg.model import LIMB_CHAINS, template

PKL = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "3D_model_prep", "OmniAnt_25PCs_joint_limited.pkl"
)
pytestmark = pytest.mark.skipif(not os.path.isfile(PKL), reason="model pkl not found")


@pytest.fixture(scope="module")
def tpl():
    return template(PKL)


def identity_maps(tpl):
    return np.tile(np.eye(3), (tpl.nJ, 1, 1)), np.zeros((tpl.nJ, 3))


def scape_root_ring(tpl, side="l"):
    """checks.tubes_static's ring 0 of the scape: the sixth of the an_1 vertices nearest the an_1 joint"""
    j = tpl.idx[f"an_1_{side}"]
    ids = np.where(tpl.dom == j)[0]
    u = tpl.J0[tpl.idx[f"an_2_{side}"]] - tpl.J0[j]
    s = (tpl.V0[ids] - tpl.J0[j]) @ (u / np.linalg.norm(u))
    return ids[s < np.quantile(s, 1 / 6)]


def antenna_spec(tpl, side="l"):
    """a specimen whose antenna centreline runs exactly through the rest template's stations (root first), so that a
    correct warp leaves the antenna where the antenna's own maps (identity) put it"""
    limb = "AL" if side == "l" else "AR"
    st = tpl.limb_stations(4)[limb]
    M = np.stack([s_["w"] for s_ in st["stations"]]) @ tpl.V0
    X = np.concatenate([np.linspace(M[q], M[q + 1], 20, endpoint=False) for q in range(len(M) - 1)] + [M[-1:]])
    s = geom.polyline_arclen(X)
    js = st["joints"]
    mk = tpl.marker_regressor() @ tpl.V0
    arcs = np.array([s[np.argmin(np.linalg.norm(X - mk[j], axis=1))] for j in js])
    L = dict(X=X, s=s, r=np.full(len(X), 0.01), joints=js, arcs=arcs, dist=np.zeros(len(js)), core_s=0.0)
    BL = 1.3
    return SimpleNamespace(tpl=tpl, BL=BL, limbs=SimpleNamespace(limbs={limb: L}), support=np.ones(tpl.nJ, bool))


def test_option_is_off_by_default_and_known():
    """the option exists, is off by default, and check_opts accepts it (unknown keys are an error)"""
    assert surface.OPTS["tube_root_pose"] is False
    surface.check_opts({"tube_root_pose": True})
    with pytest.raises(ValueError):
        surface.check_opts({"tube_root_poses": True})


def test_chain_pose_poses_the_limb_by_its_own_maps(tpl):
    """chain_pose: vertices without chain weight are untouched; the root joint's marker ring lands exactly where the
    root bone's map puts the root marker (the joint target of the start); pure chain vertices keep the blend"""
    rng = np.random.default_rng(3)
    from scipy.spatial.transform import Rotation

    A = np.stack(
        [Rotation.from_rotvec(rng.normal(0, 0.3, 3)).as_matrix() * rng.uniform(0.8, 1.2) for _ in range(tpl.nJ)]
    )
    b = rng.normal(0, 0.05, (tpl.nJ, 3))
    V = snap.blend(tpl, tpl.V0, A, b)
    js = [tpl.idx[n] for n in LIMB_CHAINS["AL"]][::-1]
    Vc = tubes.chain_pose(tpl, V, js, (A, b))
    sw = tpl.W[:, js].sum(1)
    assert np.array_equal(Vc[sw == 0], V[sw == 0])
    pure = np.isclose(sw, 1.0, atol=1e-12)
    assert np.abs(Vc[pure] - V[pure]).max() < 1e-12
    j = tpl.idx["an_1_l"]
    root_station = tpl.marker_regressor()[j] @ Vc
    assert np.abs(root_station - (A[j] @ tpl.mk0[j] + b[j])).max() < 1e-12
    # in the plain blend the same station is off by a sizeable fraction of the maps' disagreement
    assert np.linalg.norm(tpl.marker_regressor()[j] @ V - (A[j] @ tpl.mk0[j] + b[j])) > 1e-3


def test_root_pose_keeps_the_scape_root_ring_on_the_scape(tpl):
    """the defect in miniature: the head's map is shifted against the antenna's (identity) map by delta; the antenna
    centreline is exactly the antenna's own pose. Frozen warp: the root ring is carried off the scape (a large share of
    delta); with root_pose_maps it stays within the residual of the final chain-weight blend (0.14 x 0.14 delta)"""
    A, b = identity_maps(tpl)
    delta = np.array([0.0, 0.0, 0.05])  # about 4 % of the template's body length
    b[tpl.idx["b_h"]] = delta
    V = snap.blend(tpl, tpl.V0, A, b)
    spec = antenna_spec(tpl, "l")
    r0 = scape_root_ring(tpl, "l")
    off, _, _ = tubes.tube_warp(spec, V, per_bone=4, radial=False, warp_coxa=False)
    on, _, _ = tubes.tube_warp(spec, V, per_bone=4, radial=False, warp_coxa=False, root_pose_maps=(A, b))
    d_off = np.median(np.linalg.norm(off[r0] - tpl.V0[r0], axis=1)) / np.linalg.norm(delta)
    d_on = np.median(np.linalg.norm(on[r0] - tpl.V0[r0], axis=1)) / np.linalg.norm(delta)
    assert d_off > 0.15, d_off
    assert d_on < 0.05, d_on
    # vertices outside the antenna chain are not moved by the option
    other = tpl.W[:, [tpl.idx[n] for n in LIMB_CHAINS["AL"]]].sum(1) == 0
    assert np.array_equal(on[other], off[other])


def test_root_pose_leaves_legs_alone_without_coxa_warp(tpl):
    """legs: the coxa (root segment) is not warped by default (warp_coxa False), so the option must not change a leg"""
    A, b = identity_maps(tpl)
    b[tpl.idx["b_t"]] = np.array([0.0, 0.02, 0.03])
    V = snap.blend(tpl, tpl.V0, A, b)
    st = tpl.limb_stations(4)["L1"]
    M = np.stack([s_["w"] for s_ in st["stations"]]) @ tpl.V0
    X = np.concatenate([np.linspace(M[q], M[q + 1], 20, endpoint=False) for q in range(len(M) - 1)] + [M[-1:]])
    s = geom.polyline_arclen(X)
    mk = tpl.marker_regressor() @ tpl.V0
    js = st["joints"]
    arcs = np.array([s[np.argmin(np.linalg.norm(X - mk[j], axis=1))] for j in js])
    L = dict(X=X, s=s, r=np.full(len(X), 0.01), joints=js, arcs=arcs, dist=np.zeros(len(js)), core_s=0.0)
    spec = SimpleNamespace(tpl=tpl, BL=1.3, limbs=SimpleNamespace(limbs={"L1": L}), support=np.ones(tpl.nJ, bool))
    off, _, _ = tubes.tube_warp(spec, V, per_bone=4, radial=True, warp_coxa=False)
    on, _, _ = tubes.tube_warp(spec, V, per_bone=4, radial=True, warp_coxa=False, root_pose_maps=(A, b))
    assert np.array_equal(on, off)


def test_root_pose_leaves_stray_skin_weight_alone(tpl):
    """REVIEW-SCAPE correction: vertices with antenna weight that are not mesh-connected to the antenna (on the
    shipped template 13 ventral head vertices carry up to 0.033 an_1_l weight; the right side has none) are not
    re-posed by the scape's map: with the option on they keep the blended position V"""
    A, b = identity_maps(tpl)
    b[tpl.idx["b_h"]] = np.array([0.0, 0.0, 0.05])
    V = snap.blend(tpl, tpl.V0, A, b)
    stray = tubes._stray_islands(tpl, [tpl.idx[n] for n in LIMB_CHAINS["AL"]])
    assert stray.sum() > 0 and not tubes._stray_islands(tpl, [tpl.idx[n] for n in LIMB_CHAINS["AR"]]).any()
    assert not np.isin(tpl.dom[stray], [tpl.idx[n] for n in LIMB_CHAINS["AL"]]).any()  # they lie on another part
    on, _, _ = tubes.tube_warp(
        antenna_spec(tpl, "l"), V, per_bone=4, radial=False, warp_coxa=False, root_pose_maps=(A, b)
    )
    assert np.array_equal(on[stray], V[stray])
