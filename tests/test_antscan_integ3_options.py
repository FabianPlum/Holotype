"""INTEG-3 options of regpipe-2.2-rc2: `f_reach_unsup` (no reach next to an unsupported trunk part), the limb-base marker
rule `isoline_coxae`, lever E1 on coxa bases that BASE-ROUTE moved, and the version label / record.

    pytest tests/test_antscan_integ3_options.py        (from the repository root; CPU, about 20 s)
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
REACH = {"f_reach_gate": [0.06, 0.03], "f_reach_robust": 0.01, "f_reach_dir": "s2t", "f_reach_labels": "own"}


@needs_pkl
def test_reach_unsup_excludes_only_vertices_next_to_an_unsupported_part(tmp_path):
    """REACH on a synthetic specimen whose head has no usable joint (rigid, unsupported): with f_reach_unsup the
    supported vertices within the reach gate's start of the head do not reach; without the head unsupported nothing is
    excluded; the option is off by default and recorded only when on"""
    from fitter_3d.geomreg import pipeline
    from tests.test_fitter_3d_geomreg_pipeline import FAST, make_specimen

    assert surface.OPTS["f_reach_unsup"] is False and "f_reach_unsup" in surface.NEW_OPTS
    tpl = GM.template(PKL)
    head = {n for n in tpl.names if n == "b_h" or n.startswith(("an_", "ma_"))}
    usable = [n for n in tpl.names if n not in head]
    out = {}
    for tag, us in (("headless", usable), ("all", None)):
        name, _, _ = make_specimen(str(tmp_path / tag), tpl, seed=3, usable=us)
        args = (f"{tmp_path}/{tag}/{name}/{name}_envelope.stl", f"{tmp_path}/{tag}/{name}/{name}_joints.json", None)
        for ru in (False, True):
            arrays, info = pipeline.register_specimen(
                name, *args, opts=dict(FAST, **REACH, f_reach_unsup=ru), device="cpu", model_pkl=PKL
            )
            assert arrays is not None, info.get("error")
            out[tag, ru] = info["surface"]
    assert "b_h" in out["headless", True]["rigid_unsupported_bones"]
    assert out["headless", True]["reach_vertices_unsup_excluded"] > 0
    assert out["headless", True]["opts"]["f_reach_unsup"] is True
    assert "reach_vertices_unsup_excluded" not in out["headless", False]
    assert "f_reach_unsup" not in out["headless", False]["opts"]  # NEW_OPTS: at its default not recorded
    assert not [b for b in out["all", True]["rigid_unsupported_bones"] if b.startswith("b_")]
    assert out["all", True].get("reach_vertices_unsup_excluded", 0) == 0


@needs_pkl
def test_isoline_coxae_moves_the_coxa_markers_only():
    A, C, B = GM.template(PKL), GM.template(PKL, "isoline_coxae"), GM.template(PKL, "isoline")
    MA, MC, MB = A.marker_regressor(), C.marker_regressor(), B.marker_regressor()
    cox = [A.idx[n] for n in GM.LIMB_BASES if "_co_" in n]
    assert len(cox) == 6
    other = np.setdiff1d(np.arange(A.nJ), cox)
    assert np.array_equal(MC[other], MA[other]) and np.array_equal(MC[cox], MB[cox])
    assert not np.array_equal(MC[cox], MA[cox])


def _H(root_bl, short, j="l_1_co_l"):
    """honesty evidence of one joint-supported front coxa whose base BASE-ROUTE moved (the centreline test alone would
    flag it: 4.2 % BL off the line, beyond its root end)"""
    jt = j.replace("_co_", "_tr_")
    base = dict(usable=True, j_d_bl=0.042, j_end=2, lim_status="path", lim_conf=1.0, lim_disagree=False)
    return dict(
        joints={j: dict(base, base_route=dict(root_bl=root_bl, short=short)), jt: dict(base, j_d_bl=0.001, j_end=0)},
        segments={j: dict(bone=j, child=jt, arc=None)},
    )


def test_e1_judges_a_moved_base_by_its_route_evidence():
    from fitter_3d.antscan_registration.parts.rs import honesty as HN

    K = {"HONESTY": "e1"}
    for root_bl, short, flagged in ((0.042, 1.8, False), (0.20, 1.2, True), (0.05, 0.39, True)):
        E = dict(honesty=_H(root_bl, short), _jsup={"l_1_co_l": True})
        out = {"l_1_co_l": [0, ["joint-supported"]]}
        rec = HN.apply_honesty(out, E, K)
        assert (out["l_1_co_l"][0] == 3) is flagged
        assert rec["e1_base_route"]["l_1_co_l"]["off"] is flagged
        assert "_e1_base_route" not in E
    # the switch off: the centreline test of 0.3 (4.2 % BL off the line > 2.19 %) flags it, no base-route record
    E = dict(honesty=_H(0.042, 1.8), _jsup={"l_1_co_l": True})
    out = {"l_1_co_l": [0, ["joint-supported"]]}
    rec = HN.apply_honesty(out, E, dict(K, E1_BASE_ROUTE=False))
    assert out["l_1_co_l"][0] == 3 and "e1_base_route" not in rec


def test_version_label_and_record_carry_the_options():
    from fitter_3d.antscan_registration import BASE_VERSION, VERSION
    from fitter_3d.antscan_registration import levers as LV
    from fitter_3d.antscan_registration import recipes as RC

    assert VERSION == "regpipe-2.2-rc2" and BASE_VERSION == "regpipe-1.1"
    assert RC.version_label([]) == BASE_VERSION and RC.record(BASE_VERSION, []) is None
    r = RC.recipe("antscan-best")
    keys = RC.option_keys(LV.parse(r["levers"]), r["K"], r["recover_opts"], r["mandible_mirror"], r["geom_opts"])
    assert RC.version_label(keys, "antscan-best") == "regpipe-2.2-rc2+antscan-best"
    rec = RC.record("x", keys, "antscan-best", geom_opts=r["geom_opts"], joint_products={"n_products": 0})
    assert rec["geom_options"]["limb_base_marker"] == "isoline_coxae" and rec["geom_options"]["f_reach_unsup"] is True
    assert rec["joint_options"]["base_route_opts"] == {"front": "gross", "mid_hind": "never"}
    assert rec["joint_products"] == {"n_products": 0} and "LBM=isoline_coxae" in keys and "RU" in keys
