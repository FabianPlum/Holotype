"""Tests of the release candidate regpipe-2.2-rc2: the recipes and the version label (recipes.py), and the status
levers ported from regpipe-2.1-exp (levers.py: A5, C1a, G, UT). Seconds, CPU, no scan data (evidence dicts and a
specimen posed from the model itself).

    pytest tests/test_antscan_candidate_options.py        (from the repository root)

What they carry: (1) with every option off nothing is recorded, the version label is regpipe-1.1 and run.json's args
hold no new key; (2) the two recipes hold exactly the options named in recipes.py (the joint-method options of TRUNK
and BASE in none of them), an explicit option wins over the recipe, the label names the recipe only when the options
are exactly the recipe's; (3) A5 flags the shorter side of a left/right pair and what lies distal of it; (4) C1a
records what C1's segment rule would do and changes no segment; (5) G rescues a doubted head end to partial, never
model grade; (6) UT's bundle keeps every decision of the plain bundle and moves only the covered bones.
"""

import copy
import json
import os

import numpy as np
import pytest

import fitter_3d.antscan_registration as regpipe
from fitter_3d.antscan_registration import levers as LV
from fitter_3d.antscan_registration import recipes as RC
from fitter_3d.antscan_registration import run as RUN

PKL = os.environ.get("ANTSCAN_TEST_MODEL", regpipe.DEFAULT_MODEL)
pytestmark = pytest.mark.skipif(not os.path.isfile(PKL), reason="model pkl not found")
LIMBS = ("L1", "L2", "L3", "R1", "R2", "R3", "AL", "AR")


@pytest.fixture(scope="module")
def S(tmp_path_factory):
    regpipe.setup(PKL, cache=str(tmp_path_factory.mktemp("regpipe_cache")))
    from fitter_3d.antscan_registration.parts.rs import status

    return status


def _args(tmp_path, *extra):
    (tmp_path / "names.txt").write_text("x\n")
    (tmp_path / "j").mkdir(exist_ok=True)
    base = ["--names", str(tmp_path / "names.txt"), "--joints", str(tmp_path / "j"), "--limbs", "none"]
    a = RUN.parse(base + ["--env", str(tmp_path), "--out", str(tmp_path / "o")] + list(extra))
    RUN.check_options(a)
    return a


def test_everything_off_is_regpipe11(S, tmp_path):
    a = _args(tmp_path)
    assert LV.active(a) == () and RC.option_keys(LV.active(a), {}, None, None, {}) == []
    assert RC.version_label([]) == regpipe.BASE_VERSION == "regpipe-1.1" and RC.record("regpipe-1.1", []) is None
    assert not set(RUN.run_args(a)) & set(RUN.NEW_DEFAULTS)  # run.json args of regpipe-1.1
    assert not set(S.LEVER_K) & set(S.DEFAULT_K) and not set(S.OPTION_K) & set(S.DEFAULT_K)
    assert S.status_version({}) == S.VERSION


def test_recipes_membership_labels_and_explicit_wins(tmp_path):
    ab, art = RC.RECIPES["antscan-best"], RC.RECIPES["artist-best"]
    assert LV.parse(ab["levers"]) == ("A5", "E1", "E2", "G", "C1a", "UM", "UT")
    assert LV.parse(art["levers"]) == ("G", "C1a", "UM", "UT")
    for r in (ab, art):
        k_rc2 = {"COXA_BASE_OVERHANG": 0.3} if r is ab else {}  # RC2: AntScan only
        assert r["K"] == {"REC_ROOT_SOCKETS": 2, "REC_TIP_ON_CENTRELINE": True, "COINCIDENT_COXA_BASES": 1.25, **k_rc2}
        assert set(r["recover_opts"]) == {
            "split_len",
            "serial_both_lost",
            "tr_relocate",
            "keep_pending_base",
            "knee_apex_pin",
        }
        assert r["mandible_mirror"] == {} and r["geom_opts"]["tube_root_pose"] is True
        assert {k: r["geom_opts"][k] for k in ("tube_tip_tol_bl", "f_reach_dir", "f_reach_labels", "f_reach_coxa")} == {
            "tube_tip_tol_bl": 0.02,
            "f_reach_dir": "s2t",
            "f_reach_labels": "own",
            "f_reach_coxa": True,
        }  # REACH; the gate and robust floor differ: AntScan [0.06, 0.03] / 0.01, artist [0.08, 0.04] / 0.02
        assert r["joints"] == {  # TRUNK / BASE as reviewed (REVIEW-TB) with the INTEG-2 corrections
            "trunk_b1_deep_rel": 0.47,
            "trunk_b1_deep_ratio": 1.5,
            "trunk_midplane": "split",
            "trunk_pool_neck": True,
            "base_route": True,
            "base_route_opts": {"front": "gross", "mid_hind": "never"},
        }
    assert ab["geom_opts"]["f_reach_gate"] == [0.06, 0.03] and art["geom_opts"]["f_reach_robust"] == 0.02
    a = _args(tmp_path, "--recipe", "antscan-best")
    assert a.lr_side == "shorter" and a.honesty == "all" and a.headend_check and a.truncation_advisory
    assert a.um_flag == "doc" and a.untwist and not a.truncation_test and a.verify_root == "off"
    keys = RC.option_keys(
        LV.active(a),
        json.loads(a.K),
        json.loads(a.recover_opts),
        json.loads(a.mandible_mirror),
        json.loads(a.geom_opts),
    )
    assert RC.version_label(keys, "antscan-best") == "regpipe-2.2-rc2+antscan-best"
    assert "SCAPE" in keys and "RG=0.06/0.03" in keys and "RS2" in keys and "TIP" in keys and "CC1.25" in keys
    # an explicit option wins over the recipe (JSON merged key by key) and the label says so
    a = _args(
        tmp_path,
        "--recipe",
        "artist-best",
        "--K",
        '{"REC_ROOT_SOCKETS": null}',
        "--geom-opts",
        '{"tube_root_pose": false}',
    )
    K = json.loads(a.K)
    assert K["REC_ROOT_SOCKETS"] is None and K["COINCIDENT_COXA_BASES"] == 1.25
    assert json.loads(a.geom_opts)["tube_root_pose"] is False and json.loads(a.geom_opts)["f_reach_robust"] == 0.02
    keys = RC.option_keys(
        LV.active(a), K, json.loads(a.recover_opts), json.loads(a.mandible_mirror), json.loads(a.geom_opts)
    )
    assert "SCAPE" not in keys and RC.version_label(keys, "artist-best").startswith("regpipe-2.2-rc2+artist-best|")


def _evidence(S):
    """a specimen whose 34 limb segments are joint-supported and symmetric and whose trunk is fine"""
    from fitter_3d.antscan_registration.parts import cover04 as CV

    t = S.tpl()
    segs = {}
    for ch, ss in CV.chains().items():
        for sg in ss:
            segs[sg["name"]] = dict(
                chain=ch, bone=sg["bone"], child=sg["child"], length=100.0, conf_b=0.9, conf_c=0.9, usable_b=True,
                usable_c=True, dmark_b=0.001, dmark_c=0.001, jsup=True, prov_b="scan_feature", prov_c="scan_feature",
                dmark_any_b=0.001, dmark_any_c=0.001, tube="ok", chart_ok=True, on_own=1.0, own_defined=1.0,
                on_other=0.0, on_other_who={}, dup_with={}, asym=0.0, route_part_status="ok", tip_dist=0.0,
                tip_observed=True, kink_deg=None, r_min_rel=None,
            )  # fmt: skip
    parts = {
        pn: dict(usable=True, conf=0.9, prov="scan_feature", d_scan_med_bl=0.001, obs_share=1.0, route_part_status="ok", nv=10)
        for pn in t.names
        if not pn.startswith(("l_", "an_", "w_"))
    }  # fmt: skip
    return dict(
        name="x", BL=1000.0, segments=segs, limbs={k: dict(conf=0.9, status="path", flags=[]) for k in LIMBS},
        parts=parts, jp_flags=[], lr_consistent=True, route_status="ok", jp_status="ok", volumes={},
        recovered_joints={}, markers=np.zeros((t.nJ, 3)).tolist(),
        seg_pop={n: [float(np.log(100.0)), 0.1] for n in segs},  # population prediction: 100 um, sd 0.1 (log)
    )  # fmt: skip


def test_a5_flags_the_shorter_side_and_what_lies_distal(S):
    E = _evidence(S)
    for s, L in (("l_2_fe_l", 50.0), ("l_2_fe_r", 100.0)):
        E["segments"][s]["length"] = L
    E["segments"]["l_2_fe_l"]["asym"] = E["segments"]["l_2_fe_r"]["asym"] = float(np.log(2.0))
    E["segments"]["l_2_fe_r"]["conf_c"] = 0.4  # regpipe-1.1 would flag the longer side (its weaker joints)

    def codes(d, *n):
        return [int(d["segments"][x][0]) for x in n]

    d0 = S.decide_one(copy.deepcopy(E))
    assert codes(d0, "l_2_fe_l", "l_2_fe_r") == [0, 3] and "levers" not in d0
    d = S.decide_one(copy.deepcopy(E), {"LR_SIDE": "shorter"})
    assert codes(d, "l_2_fe_l", "l_2_ti_l", "l_2_ta_l", "l_2_fe_r", "l_2_ti_r") == [3, 3, 3, 0, 0]
    assert d["levers"]["lr_side"][0]["decision"] == "shorter" and d["levers"]["lr_side"][0]["shorter"] == "l_2_fe_l"


def test_c1a_records_what_c1_would_do_and_changes_nothing():
    from fitter_3d.antscan_registration import tarsus as TA

    tres = dict(
        truncation={
            "L1": dict(testable=True, flag=True, reasons=["whole tarsus 0.80x its partner's"], evidence={"lr": -0.22}),
            "R1": dict(testable=True, flag=False, reasons=[], evidence={"lr": 0.22}),
            "AR": dict(testable=False, flag=False, reasons=[], why="no centreline"),
        }
    )
    seg = {"l_1_ti_l": [0, ["a"]], "l_1_ta_l": [2, ["b"]], "l_1_ti_r": [0, ["c"]], "l_1_ta_r": [0, ["d"]]}
    c1 = copy.deepcopy(seg)
    TA.seg_hook(copy.deepcopy(tres))(c1, {})
    adv, adv_t = copy.deepcopy(seg), copy.deepcopy(tres)
    TA.advisory_hook(adv_t)(adv, {})
    assert adv == seg  # C1a changes no segment
    blk = TA.advisory_block(adv_t)
    demoted = sorted(s for s in seg if c1[s][0] == 3)
    assert demoted and sorted(s for v in blk["truncation"].values() for s in v["would_review"]) == demoted
    assert {L: v["verdict"] for L, v in blk["truncation"].items()} == dict(L1="flag", R1="pass", AR="untestable")


def test_g_rescues_a_doubted_head_end_to_partial_only(S):
    from fitter_3d.antscan_registration import grade as GR

    names = S.seg_names()
    E = dict(
        jp_flags=["head_end_low_confidence(0.4) [state s0]"], lr_consistent=True, route_status="ok", jp_status="ok"
    )
    E.update(segments={n: dict(chart_ok=False) for n in names}, volumes={})
    seg, code = {n: [0, []] for n in names}, np.zeros(S.tpl().nJ, int)
    base = S.decide_specimen(E, seg, code, {}, S.DEFAULT_K)
    assert base["head_end"]["state"] == "doubtful" and "registration_check" not in base["head_end"]
    r = S.decide_specimen(dict(E, headend_check=dict(verdict="right")), seg, code, {}, S.DEFAULT_K)
    assert r["head_end"]["state"] == "doubtful_confirmed_by_registration" and r["specimen_class"] != "do_not_use"
    w = S.decide_specimen(dict(E, headend_check=dict(verdict="wrong")), seg, code, {}, S.DEFAULT_K)
    assert w["head_end"]["state"] == "doubtful_judged_wrong" and w["specimen_class"] == "do_not_use"
    spec = dict(specimen_class="complete", n_limb_segments=34, n_measurable=34, trunk_not_measurable=[], reasons=[])
    spec["head_end"] = dict(state="doubtful_confirmed_by_registration", roll_doubt=[])
    fq = dict(n_trunk_filled=0, n_abnormal=0, n_abnormal_gt10=0, gated_bones=[])
    ok = dict(tubes={"scape_r": dict(zigzag_excess_deg=20.0)}, head_roll=dict(best_deg=0.0, contrast=1.0))
    g = GR.decide(spec, {f"an_{k}_{s}": [0, []] for k in (1, 2) for s in "lr"}, None, fq, ok, dict(status="ok"))
    assert g["specimen_class"] == "partial" and g["failed"] == ["M9_head_end"]


def test_ut_bundle_keeps_every_decision(S):
    """a posed specimen with a mirror-filled and population-filled tarsi: the twist-free bundle has the plain bundle's
    decisions; outside the covered bones (and their leaf children) no kept vertex moves"""
    from fitter_3d.antscan_registration import fill as FI
    from fitter_3d.antscan_registration.parts import partconf
    from fitter_3d.antscan_registration.parts import uc1_unpose as U
    from fitter_3d.geomreg import native as GN
    from fitter_3d.geomreg.model import template as GT

    t, tpl = U.template(), GT(partconf.model())
    rng = np.random.default_rng(3)
    p = dict(global_rot=np.array([0.2, -0.1, 0.3]), joint_rot=rng.normal(0, 0.35, (t.nJ - 1, 3)),
             betas=np.zeros(tpl.nB), log_beta_scales=np.zeros((t.nJ, 3)), trans=np.array([0.1, 0.0, -0.2]),
             betas_trans=np.zeros((t.nJ, 3)), log_scale=np.array([0.3]), rotation_mask=np.ones((t.nJ - 1, 3)))  # fmt: skip
    Vn, _ = GN.forward_np(tpl, {k: np.asarray(v, float) for k, v in p.items()}, deform=False, weights=tpl.W_raw)
    vs = np.zeros(t.nV, int)
    for n in ("l_1_ta_l", "l_1_pt_l", "l_2_ta_l", "l_2_pt_l", "l_2_ta_r", "l_2_pt_r"):
        vs[t.dom == t.idx[n]] = 4
    items = [dict(name="a", V_scan=Vn * 1500.0, vertex_status=vs)]
    b0, _ = FI.make_bundle(items)
    b2, q2 = FI.make_bundle(items, untwist=True, exploratory={"version": "x"})
    assert set(b2) - set(b0) == {"untwist_version", "untwist_bones", "exploratory"}
    for k in ("vertex_status", "valid", "measurable", "filled", "gated", "stuck"):
        assert np.array_equal(b0[k], b2[k]), k
    touch = np.zeros(t.nV, bool)
    for j in U.untwist_bones(t):
        touch |= t.W[:, j] > 0
        c = t.chain_kid[j]
        if c >= 0 and t.chain_kid[c] < 0:
            touch |= t.W[:, c] > 0
    other = ~touch & ~b0["filled"][0]
    assert np.abs(b2["verts"][0, other].astype(float) - b0["verts"][0, other]).max() < 1e-6
    assert not np.array_equal(b0["verts"], b2["verts"]) and "n_stuck_untwist_unfixed" in q2[0]
