"""Registration option limb_base_marker (FCOXA): the limb-base marker rows by the isoline rule of geomreg.model.

pytest tests/test_fitter_3d_geomreg_limb_base_marker.py        (from the repository root; CPU)
"""

import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from fitter_3d.geomreg import model as GM  # noqa: E402
from fitter_3d.geomreg import surface  # noqa: E402

PKL = os.path.join(ROOT, "3D_model_prep", "OmniAnt_25PCs_joint_limited.pkl")
needs_pkl = pytest.mark.skipif(not os.path.isfile(PKL), reason="model pkl not found")


def tube(n_ring=48, n_z=41, r=1.0, h=4.0):
    """open tube along z (axis x = y = 0): vertices (n_z * n_ring, 3), faces"""
    th = np.linspace(0, 2 * np.pi, n_ring, endpoint=False)
    z = np.linspace(0, h, n_z)
    V = np.array([[r * np.cos(a), r * np.sin(a), zz] for zz in z for a in th])
    F = []
    for i in range(n_z - 1):
        for k in range(n_ring):
            a, b = i * n_ring + k, i * n_ring + (k + 1) % n_ring
            F += [[a, b, a + n_ring], [b, b + n_ring, a + n_ring]]
    return V, np.array(F), th


def test_isoline_row_is_not_pulled_by_a_wide_blend_band():
    """a blend band four times wider on the +x side: the area-weighted ring centroid moves to +x, the isoline row stays
    on the tube axis (the ring's band, length-weighted), with non-negative weights summing to 1"""
    V, F, _ = tube()
    ang = np.arctan2(V[:, 1], V[:, 0])
    width = 0.15 + 0.45 * (1 + np.cos(ang)) / 2  # 0.15 on the -x side, 0.6 on the +x side
    d = 1 / (1 + np.exp(-(V[:, 2] - 2.0) / width))
    m = (d > 0.25) & (d < 0.75)
    ring = (m * (1 - np.abs(2 * d - 1) + 0.05)) @ V / (m * (1 - np.abs(2 * d - 1) + 0.05)).sum()
    row = GM.isoline_row(V, F, d)
    c = row @ V
    assert row.min() >= 0 and abs(row.sum() - 1) < 1e-12
    assert ring[0] > 0.1  # the band-area bias the rule removes
    assert abs(c[0]) < 0.02 and abs(c[1]) < 1e-9 and abs(c[2] - 2.0) < 0.05


def test_option_is_off_by_default_and_checked():
    assert surface.OPTS["limb_base_marker"] is False and "limb_base_marker" in surface.NEW_OPTS
    surface.check_opts({"limb_base_marker": "isoline"})
    surface.check_opts({"limb_base_marker": False})
    with pytest.raises(ValueError):
        surface.check_opts({"limb_base_marker": "slab"})
    assert sorted(GM.LIMB_BASES) == sorted([f"l_{k}_co_{s}" for k in "123" for s in "rl"] + ["an_1_l", "an_1_r"])


@needs_pkl
def test_template_rule_changes_only_the_limb_bases():
    A, B = GM.template(PKL), GM.template(PKL, "isoline")
    assert GM.template(PKL, False) is A and GM.template(PKL, limb_base_marker="isoline") is B and A is not B
    MA, MB = A.marker_regressor(), B.marker_regressor()
    lb = [A.idx[n] for n in GM.LIMB_BASES]
    other = np.setdiff1d(np.arange(A.nJ), lb)
    assert np.array_equal(MA[other], MB[other])
    assert (MB[lb] >= 0).all() and np.allclose(MB[lb].sum(1), 1.0)
    # the front coxa marker moves off the midline contact (laterally: |y| grows) by more than the hind one
    y = lambda T, n: abs((T.marker_regressor()[T.idx[n]] @ T.V0)[1])  # noqa: E731
    dy1, dy3 = y(B, "l_1_co_l") - y(A, "l_1_co_l"), abs(y(B, "l_3_co_l") - y(A, "l_3_co_l"))
    assert dy1 > 0.005 and dy1 > 2 * dy3
    assert np.allclose(B.mk0, MB @ B.V0)


@needs_pkl
def test_pipeline_parts_measure_with_the_registration_rule():
    """SKEL-REG's template (status, morphometrics, recovery) follows partconf's rule with the core's rows, and a
    registration file read with another rule is refused"""
    from fitter_3d.antscan_registration import set_limb_base_marker, setup
    from fitter_3d.antscan_registration.parts import partconf
    from fitter_3d.antscan_registration.parts.skelreg.model import template as skel

    setup(PKL)
    try:
        M0 = skel("medial").marker_regressor()
        assert set_limb_base_marker("isoline") == "isoline"
        M1 = skel("medial").marker_regressor()
        lb = [GM.template(PKL).idx[n] for n in GM.LIMB_BASES]
        assert np.array_equal(M1[lb], GM.template(PKL, "isoline").marker_regressor()[lb])
        assert np.array_equal(np.delete(M1, lb, 0), np.delete(M0, lb, 0))
        assert np.allclose(skel("medial").J0, M1 @ skel("medial").V0)

        class Z:
            files = ()

        with pytest.raises(ValueError):
            partconf.check_marker_rule(Z(), "a ring-marker registration")
        with pytest.raises(ValueError):
            set_limb_base_marker("slab")
    finally:
        set_limb_base_marker(None)
    assert skel("medial").marker_regressor() is M0


@needs_pkl
def test_registration_records_the_rule_and_stays_native(tmp_path):
    """with the option on, the start and the surface stages use the rule's markers, the route file records the rule,
    and the model's own forward of the written parameters + deform_verts is still the registered mesh (the LBS pivots
    are not moved: the start rotates a bone about its marker and betas_trans absorbs the offset)"""
    from fitter_3d.geomreg import native, pipeline
    from tests.test_fitter_3d_geomreg_pipeline import FAST, make_specimen

    tpl = GM.template(PKL)
    name, V, d = make_specimen(str(tmp_path), tpl, seed=2)
    arrays, info = pipeline.register_specimen(
        name,
        f"{tmp_path}/{name}/{name}_envelope.stl",
        f"{tmp_path}/{name}/{name}_joints.json",
        None,
        opts=dict(FAST, limb_base_marker="isoline"),
        device="cpu",
        model_pkl=PKL,
    )
    assert arrays is not None, info.get("error")
    assert str(arrays["limb_base_marker"]) == "isoline" and info["surface"]["opts"]["limb_base_marker"] == "isoline"
    p = {k: np.asarray(arrays[k], np.float64) for k in pipeline.STAGE_KEYS}
    assert np.abs(native.forward_np(tpl, p)[0] - arrays["V_final_norm"]).max() < 1e-4
    with pytest.raises(ValueError):  # a template of another rule under the option is refused by the surface stage
        sp = pipeline.SP.Specimen(
            name, f"{tmp_path}/{name}/{name}_envelope.stl", f"{tmp_path}/{name}/{name}_joints.json", tpl=tpl
        )
        st = native.closed_form_start(tpl, sp.P, sp.w, BL=sp.BL, head_front=sp.head_front)
        surface.register(sp, st, dict(FAST, limb_base_marker="isoline"))


def test_recipe_key_and_membership():
    from fitter_3d.antscan_registration import recipes as RC

    keys = RC.option_keys([], geom_opts={"limb_base_marker": "isoline", "tube_root_pose": True})
    assert keys == ["LBM=isoline", "SCAPE"]
    assert RC.option_keys([], geom_opts={"limb_base_marker": False}) == []
    # INTEG-3: the AntScan recipe takes the rule on the coxae; the artist recipe is decided in the tunosemi phase
    assert RC.RECIPES["antscan-best"]["geom_opts"]["limb_base_marker"] == "isoline_coxae"
    assert "limb_base_marker" not in RC.RECIPES["artist-best"]["geom_opts"]


@needs_pkl
def test_fold_check_is_quiet_on_the_template_and_finds_a_folded_coxa():
    """the diagnostic fold check (antscan_registration.foldcheck): nothing on the rest template; a front coxa whose
    proximal skin is pushed through its opposite side is found (self-crossings) and flagged"""
    from fitter_3d.antscan_registration import foldcheck as FK

    tpl = GM.template(PKL)
    r0 = FK.check(tpl, tpl.V0)
    assert not any(r["flag"] or r["self"] or r["spike"] for r in r0.values())
    j = tpl.idx["l_1_co_l"]
    own = np.where(tpl.dom == j)[0]
    c = tpl.V0[own].mean(0)
    side = own[(tpl.V0[own] - c)[:, 1] > 0]  # the half of the coxa skin on its +y side, pushed through to the far side
    V = tpl.V0.copy()
    V[side, 1] = c[1] - 1.5 * (V[side, 1] - c[1])
    r = FK.check(tpl, V)["l_1_co_l"]
    assert r["self"] >= FK.FLAG_SELF and r["flag"]
    assert not FK.check(tpl, V)["l_1_co_r"]["flag"]
