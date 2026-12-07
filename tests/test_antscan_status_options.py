"""Tests of the status options (rs.status.OPTION_K; all off by default). Seconds, no scan data.

    pytest tests/test_antscan_status_options.py        (from the repository root)

What they carry: (1) with the options off nothing changes -- they are not in DEFAULT_K, so the K dict a status run stores
is the one of regpipe-1.1, a recovered coxa base / leg tip stays `recovered_estimated` (7), a route claim still wins
over a surface-verified segment (ROUTE_KEEP_SURFACE was dropped after its review), and the one command accepts the
options in --K and still refuses unknown keys;
(2) a recovered coxa base is measurable (2) only with BOTH kinds of socket evidence (the first registration's marker
within 3 % BL and the mirror image of the partner base within 3.5 % BL), never with one; (3) a recovered leg tip is
measurable only on the observed tip of a TRUSTED named centreline; (4) two coxae whose product bases coincide: the
clearly longer one is flagged and the shorter one keeps the base; with the trochanters in reverse order both legs are
flagged; a pair with a joint below cover04.LOWCONF_MIN is ignored, and trochanters reversed by less than JTOL_BL are
not a reversal (the two corrections of the review).
"""

import json
import os

import numpy as np
import pytest

import fitter_3d.antscan_registration as regpipe

PKL = os.environ.get("ANTSCAN_TEST_MODEL", regpipe.DEFAULT_MODEL)
pytestmark = pytest.mark.skipif(not os.path.isfile(PKL), reason="model pkl not found")


@pytest.fixture(scope="module")
def S(tmp_path_factory):
    regpipe.setup(PKL, cache=str(tmp_path_factory.mktemp("regpipe_cache")))
    from fitter_3d.antscan_registration.parts.rs import status

    return status


def _write(tmp_path, d, name="p_joints.json"):
    p = tmp_path / name
    p.write_text(json.dumps(d))
    return str(p)


def _product(tmp_path, reg_pct, partner_offset_pct, BL=1000.0):
    """a joint product (identity frame) whose recovered l_2_co_r has the given registration distance and whose partner
    l_2_co_l lies so that its mirror image is partner_offset_pct % BL away from l_2_co_r"""
    x = np.array([10.0, -50.0, 0.0])
    xo = np.array([10.0 + partner_offset_pct * BL / 100, 50.0, 0.0])  # mirror (y -> -y) then offset along x
    return _write(
        tmp_path,
        dict(
            body_length_um=BL,
            frame=dict(rotation=np.eye(3).tolist(), origin_scan=[0, 0, 0]),
            joints_scan={"l_2_co_r": x.tolist(), "l_2_co_l": xo.tolist()},
            completeness=dict(missing_joints=[]),
            recovery=dict(
                joints={
                    "l_2_co_r": dict(
                        kind="lowconf",
                        verified_by=["tube", "partner length", "socket (registration)"],
                        evidence=dict(socket={"registration": reg_pct}),
                    )
                }
            ),
        ),
    )


def _E(S, jfile, rec, tip_dist=0.004, lim_conf=0.99, lim_status="path"):
    t = S.tpl()
    seg = {
        "l_2_co_r": dict(bone=t.idx["l_2_co_r"], child=t.idx["l_2_tr_r"], chain="l_2_r"),
        "l_1_ta_l": dict(
            bone=t.idx["l_1_ta_l"], child=t.idx["l_1_pt_l"], chain="l_1_l", tip_observed=True, tip_dist=tip_dist
        ),
    }
    return dict(
        jfile=jfile,
        recovered_joints=rec,
        segments=seg,
        limbs={"L1": dict(conf=lim_conf, status=lim_status, flags=[]), "R2": dict(conf=0.99, status="path", flags=[])},
    )


REC = {
    "l_2_co_r": dict(kind="lowconf", verified_by=["tube", "partner length", "socket (registration)"]),
    "l_1_pt_l": dict(kind="lowconf", verified_by=["tube", "partner length"]),
}


def _codes(S, E, K):
    out = {"l_2_co_r": [0, ["joint-supported"]], "l_1_ta_l": [0, ["joint-supported"]]}
    S.apply_recovered(out, E, dict(S.DEFAULT_K, **K))
    return {k: v[0] for k, v in out.items()}


def test_options_off_by_default_change_nothing(S, tmp_path):
    from fitter_3d.antscan_common import UsageError
    from fitter_3d.antscan_registration import run as RUN

    assert not set(S.OPTION_K) & set(S.DEFAULT_K)  # a run without them stores regpipe-1.1's K dict
    assert S.options_given({}) == {} and S.options_given(dict(S.OPTION_K)) == {}
    E = _E(S, _product(tmp_path, 1.7, 1.0), REC)
    assert _codes(S, E, {}) == {"l_2_co_r": 7, "l_1_ta_l": 7}
    assert S.coincident_coxae(E, dict(S.DEFAULT_K)) == []
    # a route claim still wins over a surface-verified segment (ROUTE_KEEP_SURFACE is not part of this version)
    Er = dict(segments={"l_1_ta_l": dict(route_part_status="unregistered", chart_ok=True)})
    out = {"l_1_ta_l": [1, ["surface-verified (traced tube on its own centreline)"]]}
    S.apply_route_claims(out, Er, dict(S.DEFAULT_K))
    assert out["l_1_ta_l"][0] == 4
    RUN.check_K(
        {"REC_ROOT_SOCKETS": 2, "REC_TIP_ON_CENTRELINE": True, "COINCIDENT_COXA_BASES": 1.25, "LIMB_TRUST": 0.6}
    )
    for bad in ({"REC_ROOT_SOCKET": 2}, {"ROUTE_KEEP_SURFACE": True}):
        with pytest.raises(UsageError):
            RUN.check_K(bad)


def test_root_sockets_need_two_kinds(S, tmp_path):
    K = {"REC_ROOT_SOCKETS": 2}
    assert _codes(S, _E(S, _product(tmp_path, 1.7, 1.0), REC), K)["l_2_co_r"] == 2  # registration + mirror
    assert _codes(S, _E(S, _product(tmp_path, 3.2, 1.0), REC), K)["l_2_co_r"] == 7  # registration beyond 3 % BL
    assert _codes(S, _E(S, _product(tmp_path, 1.7, 5.0), REC), K)["l_2_co_r"] == 7  # mirror beyond 3.5 % BL
    out = {"l_2_co_r": [0, ["joint-supported"]]}
    S.apply_recovered(out, _E(S, _product(tmp_path, 1.7, 1.0), REC), dict(S.DEFAULT_K, **K))
    assert "two kinds of socket evidence" in out["l_2_co_r"][1][0] and "registration 1.70" in out["l_2_co_r"][1][0]


def test_tip_on_trusted_centreline_only(S, tmp_path):
    K = {"REC_TIP_ON_CENTRELINE": True}
    jf = _product(tmp_path, 1.7, 1.0)
    assert _codes(S, _E(S, jf, REC), K)["l_1_ta_l"] == 2
    assert _codes(S, _E(S, jf, REC, lim_conf=0.5), K)["l_1_ta_l"] == 7  # centreline not trusted
    assert _codes(S, _E(S, jf, REC, lim_status="partial"), K)["l_1_ta_l"] == 7  # tip of the centreline not observed
    assert _codes(S, _E(S, jf, REC, tip_dist=0.02), K)["l_1_ta_l"] == 7  # registered tip 2 % BL from it
    assert _codes(S, _E(S, jf, REC), K)["l_2_co_r"] == 7  # the tip option does not touch a coxa base


def test_coincident_coxa_bases(S, tmp_path):
    """frame: x towards the head. Left mid and hind coxa bases at one place (a hind base put on the mid socket): the
    longer hind coxa is flagged, the mid one keeps the base. Then the same with the trochanters swapped (the fore leg's
    chain on the mid leg): every measurable segment of both legs is flagged."""
    K = dict(S.DEFAULT_K, COINCIDENT_COXA_BASES=1.25)
    base = {
        "l_2_co_l": [0.0, 50.0, 0.0],
        "l_3_co_l": [-5.0, 50.0, 0.0],  # 0.5 % BL apart (BL 1000)
        "l_2_tr_l": [-10.0, 100.0, -50.0],
        "l_3_tr_l": [-100.0, 100.0, -50.0],
    }  # hind coxa ~1.7 x longer
    d = dict(body_length_um=1000.0, frame=dict(rotation=np.eye(3).tolist(), origin_scan=[0, 0, 0]), joints_scan=base)
    cc = S.coincident_coxae(dict(jfile=_write(tmp_path, d)), K)
    assert len(cc) == 1 and cc[0]["longer"] == "3" and cc[0]["shorter"] == "2" and not cc[0]["reversed"]
    out = {f"l_{k}_{c}_l": [0, ["joint-supported"]] for k in "123" for c in ("co", "tr", "fe", "ti", "ta")}
    S._apply_coincident(out, cc)
    assert out["l_3_co_l"][0] == 3 and out["l_2_co_l"][0] == 0 and out["l_3_tr_l"][0] == 0
    # swapped trochanters: the fore leg's trochanter behind the mid leg's
    sw = {
        "l_1_co_l": [30.0, 50.0, 0.0],
        "l_2_co_l": [30.5, 50.0, 0.0],
        "l_1_tr_l": [-20.0, 100.0, -60.0],
        "l_2_tr_l": [25.0, 100.0, -60.0],
    }
    cc2 = S.coincident_coxae(dict(jfile=_write(tmp_path, dict(d, joints_scan=sw), "q_joints.json")), K)
    assert len(cc2) == 1 and cc2[0]["reversed"]
    out2 = {f"l_{k}_{c}_l": [0, ["joint-supported"]] for k in "123" for c in ("co", "tr", "fe", "ti", "ta")}
    out2["l_2_co_l"] = [4, ["duplicate tube claim"]]
    S._apply_coincident(out2, cc2)
    assert all(out2[f"l_{k}_{c}_l"][0] == 3 for k in "12" for c in ("tr", "fe", "ti", "ta"))
    assert out2["l_2_co_l"][0] == 4 and all(out2[f"l_3_{c}_l"][0] == 0 for c in ("co", "tr", "fe", "ti", "ta"))


def test_coincident_review_corrections(S, tmp_path):
    """REVIEW-STATUS M1: a pair with one of its four joints below cover04.LOWCONF_MIN (0.15) is no evidence, and a
    trochanter order reversed by only 0.5 % BL (inside JTOL_BL, 1.5 %) is not a reversal"""
    K = dict(S.DEFAULT_K, COINCIDENT_COXA_BASES=1.25)
    js = {
        "l_1_co_l": [30.0, 50.0, 0.0],
        "l_2_co_l": [30.5, 50.0, 0.0],
        "l_1_tr_l": [20.0, 100.0, -60.0],
        "l_2_tr_l": [25.0, 100.0, -60.0],  # tr_dx = -5 um = -0.5 % BL
    }
    d = dict(body_length_um=1000.0, frame=dict(rotation=np.eye(3).tolist(), origin_scan=[0, 0, 0]), joints_scan=js)
    cc = S.coincident_coxae(dict(jfile=_write(tmp_path, d, "c1_joints.json")), K)
    assert len(cc) == 1 and not cc[0]["reversed"]
    lowc = dict(d, confidence={"l_1_co_l": 0.9, "l_2_co_l": 0.05, "l_1_tr_l": 0.9, "l_2_tr_l": 0.9})
    assert S.coincident_coxae(dict(jfile=_write(tmp_path, lowc, "c2_joints.json")), K) == []
    assert S.coincident_coxae(dict(jfile=str(tmp_path / "gone_joints.json")), K) == []  # stale path: no evidence
