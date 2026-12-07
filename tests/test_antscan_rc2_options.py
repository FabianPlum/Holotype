"""RC2 options of regpipe-2.2-rc2 (both off by default): the registration option `start_trunk_clip` (the closed-form
start's validity limits of the waist / gaster bones) and the status option `COXA_BASE_OVERHANG` (a coxa whose own
skin reaches far behind its base marker goes to review), and their label keys.

    pytest tests/test_antscan_rc2_options.py        (from the repository root; CPU, seconds)
"""

import os

import numpy as np
import pytest

import fitter_3d.antscan_registration as regpipe
from fitter_3d.geomreg import model as GM
from fitter_3d.geomreg import native, surface

PKL = os.environ.get("ANTSCAN_TEST_MODEL", regpipe.DEFAULT_MODEL)
pytestmark = pytest.mark.skipif(not os.path.isfile(PKL), reason="model pkl not found")
CLIP = (0.125, 5.0)


def _targets(tpl, stretch=None):
    """joint targets = the rest markers; `stretch` {bone: factor} lengthens the chord bone -> chain child by moving the
    child's whole subtree along the chord"""
    P = tpl.mk0.copy()
    for b, f in (stretch or {}).items():
        j = tpl.idx[b]
        c = [k for k in tpl.children[j] if not tpl.names[k].startswith("w_")][0]
        P[[c] + list(tpl.descendants(c))] += (f - 1.0) * (tpl.mk0[c] - tpl.mk0[j])
    w = np.array([0.0 if n.startswith("w_") else 1.0 for n in tpl.names])
    return P, w


def _start(tpl, P, w, **opts):
    return native.closed_form_start(tpl, P, w, R_prior=np.eye(3), BL=native.chord_body_length(tpl), opts=opts)


def test_trunk_clip_keeps_a_long_waist_supported_and_changes_nothing_else():
    tpl = GM.template(PKL)
    jw, jf = tpl.idx["b_a_1"], tpl.idx["l_2_fe_l"]
    # a waist 4.5 x the template's (two-segmented waist with a long peduncle) and a femur 4.5 x (garbage joints)
    P, w = _targets(tpl, {"b_a_1": 4.5, "l_2_fe_l": 4.5})
    off, on = _start(tpl, P, w), _start(tpl, P, w, scale_clip_trunk=CLIP)
    s_off, s_on = off.sig[jw] * off.s, on.sig[jw] * on.s  # the root scale moves with the stretched targets
    assert "b_a_1" in off.info["clipped"] and not off.support[jw] and off.sig[jw] == 4.0
    assert "b_a_1" not in on.info["clipped"] and on.support[jw] and s_on > s_off
    for st in (off, on):  # a limb bone keeps the ordinary limits
        assert "l_2_fe_l" in st.info["clipped"] and not st.support[jf] and st.sig[jf] == 4.0
    # beyond the wider limits: refused and set at the ordinary limit, exactly as without the option
    P, w = _targets(tpl, {"b_a_1": 12.0})
    a, b = _start(tpl, P, w), _start(tpl, P, w, scale_clip_trunk=CLIP)
    assert "b_a_1" in b.info["clipped"] and not b.support[jw] and b.sig[jw] == 4.0
    for k in ("G", "sig", "a", "support", "clipped", "psi"):
        assert np.array_equal(getattr(a, k), getattr(b, k)), k
    # inside the ordinary limits the option changes nothing, bit for bit
    P, w = _targets(tpl, {"b_a_1": 3.0})
    a, b = _start(tpl, P, w), _start(tpl, P, w, scale_clip_trunk=CLIP)
    for k in ("G", "sig", "a", "support", "clipped", "psi"):
        assert np.array_equal(getattr(a, k), getattr(b, k)), k
    assert a.how == b.how and a.s == b.s


def test_start_trunk_clip_reaches_the_start_only_when_given(tmp_path, monkeypatch):
    from fitter_3d.antscan_registration import recipes as RC
    from fitter_3d.geomreg import pipeline
    from tests.test_fitter_3d_geomreg_pipeline import make_specimen

    assert surface.OPTS["start_trunk_clip"] is None and "start_trunk_clip" in surface.NEW_OPTS
    assert native.OPTS["scale_clip_trunk"] is None
    surface.check_opts({"start_trunk_clip": [0.125, 5.0]})
    for bad in ([2.0, 8.0], [0.125, 0.9], "wide", [0.1]):
        with pytest.raises(ValueError):
            surface.check_opts({"start_trunk_clip": bad})
    seen = []

    def stop(tpl, P, w, **kw):
        seen.append(dict(kw.get("opts") or {}))
        raise RuntimeError("stop after the start's arguments")

    monkeypatch.setattr(native, "closed_form_start", stop)
    tpl = GM.template(PKL)
    name, _, _ = make_specimen(str(tmp_path), tpl, seed=1)
    args = (f"{tmp_path}/{name}/{name}_envelope.stl", f"{tmp_path}/{name}/{name}_joints.json", None)
    for opts in (
        {},
        {"start_trunk_clip": [0.125, 5.0]},
        {"start_trunk_clip": [0.125, 5.0], "start": {"scale_clip_trunk": (0.2, 6.0)}},
    ):
        arrays, info = pipeline.register_specimen(name, *args, opts=opts, device="cpu", model_pkl=PKL)
        assert arrays is None and "stop after" in info["error"]
    assert seen == [{}, {"scale_clip_trunk": (0.125, 5.0)}, {"scale_clip_trunk": (0.2, 6.0)}]
    # the recipe holds it, and the label names it
    assert RC.RECIPES["antscan-best"]["geom_opts"]["start_trunk_clip"] == [0.125, 5.0]
    assert "start_trunk_clip" not in RC.RECIPES["artist-best"]["geom_opts"]
    assert "STC=0.125/5" in RC.option_keys((), geom_opts={"start_trunk_clip": [0.125, 5.0]})
    assert RC.option_keys((), geom_opts={"start_trunk_clip": None}) == []


@pytest.fixture(scope="module")
def S(tmp_path_factory):
    regpipe.setup(PKL, cache=str(tmp_path_factory.mktemp("regpipe_cache")))
    from fitter_3d.antscan_registration.parts.rs import status

    return status


def test_coxa_base_overhang_flags_only_a_coxa_whose_rim_lies_far_behind_its_base(S, tmp_path):
    from fitter_3d.antscan_registration import recipes as RC

    assert S.OPTION_K["COXA_BASE_OVERHANG"] is None and "COXA_BASE_OVERHANG" not in S.DEFAULT_K
    t = S.tpl()
    Mreg = t.marker_regressor()
    V = t.V0 * 2000.0  # 'scan frame', micrometres
    j, c = t.idx["l_1_co_l"], t.idx["l_1_tr_l"]
    mk = Mreg @ V
    u = mk[c] - mk[j]
    s = (V - mk[j]) @ u / float(u @ u)
    own = np.where(t.dom == j)[0]
    rim = own[s[own] <= np.quantile(s[own], 0.1)]  # the coxa's proximal rim, pulled 0.8 coxa lengths back (the base
    V[rim] -= 0.8 * u  # marker, whose rows hold rim vertices, follows by a part of that)
    np.savez(tmp_path / "spec.npz", V_final=V)
    E = dict(name="spec", src=str(tmp_path), src_format="route", markers=(Mreg @ V).tolist())
    ov = S.coxa_base_overhang(E)
    assert len(ov) == 6 and ov["l_1_co_l"] > 0.4, ov
    assert all(abs(v) < 0.02 for n, v in ov.items() if n != "l_1_co_l")
    seg = {n: [0, ["joint-supported"]] for n in ov}
    seg["l_1_co_r"] = [7, ["recovered (estimated)"]]
    assert S.apply_base_overhang(dict(seg), dict(name="none"), {}) is None  # off: nothing read, nothing changed
    rec = S.apply_base_overhang(seg, E, {"COXA_BASE_OVERHANG": 0.3})
    assert rec["flagged"] == ["l_1_co_l"] and rec["limit"] == 0.3 and set(rec["overhang"]) == set(ov)
    assert seg["l_1_co_l"][0] == 3 and "short of its junction" in seg["l_1_co_l"][1][0]
    assert seg["l_1_co_l"][1][-1] == "joint-supported"
    assert all(v == [0, ["joint-supported"]] for n, v in seg.items() if n not in ("l_1_co_l", "l_1_co_r"))
    assert seg["l_1_co_r"][0] == 7  # only measurable segments are judged
    # the recipe holds it, and the label names it
    assert RC.RECIPES["antscan-best"]["K"]["COXA_BASE_OVERHANG"] == 0.3
    assert "OVH0.3" in RC.option_keys((), K={"COXA_BASE_OVERHANG": 0.3})
