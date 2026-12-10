"""Load-bearing tests of the recovery options (limbrec.recover split_len / serial_both_lost / tr_relocate /
keep_pending_base, mandible.py mirror placement). Seconds, no scan data: synthetic chains and products.

    cd <code copy> && python -m pytest -q tests/test_recover_options.py
"""

import numpy as np
import pytest

from fitter_3d.antscan_registration.parts.limbrec import priors as PR
from fitter_3d.antscan_registration.parts.limbrec import recover as LR


def _population(seed=0, n=60):
    """synthetic population: log lengths = common size + per-key offsets + noise (rank-1 structure)"""
    rng = np.random.default_rng(seed)
    base = np.linspace(5.0, 7.0, len(PR.KEYS))
    size = rng.normal(0, 0.3, n)[:, None]
    A = base[None, :] + size + rng.normal(0, 0.05, (n, len(PR.KEYS)))
    return PR.Population([f"s{i}" for i in range(n)], A, {k: [0.02] * 10 for k in PR.KEYS})


def test_options_off_by_default():
    for k in ("split_len", "serial_both_lost", "tr_relocate", "keep_pending_base", "knee_apex_pin"):
        assert LR.DEFAULTS[k] is False
    assert set(LR.OPTION_KEYS) <= set(LR.DEFAULTS)
    assert "tr" not in LR.DEFAULTS["relocate_types"]  # the frozen relocation set is untouched


def test_predict_diff_is_difference_of_conditional_means():
    pop = _population()
    K = PR.KEYS
    obs = {k: float(v) for k, v in zip(K, pop.A[0]) if k not in ("leg2_femur", "leg2_tibia")}
    m1, _ = pop.predict(obs, "leg2_femur")
    m2, _ = pop.predict(obs, "leg2_tibia")
    md, sd = pop.predict_diff(obs, "leg2_femur", "leg2_tibia")
    assert md == pytest.approx(m1 - m2, abs=1e-9)
    assert sd >= PR.SD_MIN


class _Prod:
    def __init__(self, P, usable):
        self.P, self.u = P, usable

    def usable(self, n):
        return n in self.u

    def pos(self, n):
        return None if n not in self.P else np.asarray(self.P[n], float)


class _Pop:
    """stand-in population: the split ratio femur/tibia is expected at log(1.0) with sd 0.1"""

    def predict_diff(self, obs, t1, t2, without=None):
        return 0.0, 0.1

    def partner_tol(self, key):
        return 0.1


class _Sp:
    pass


def _leg(scale=1.0, knee_shift=0.0):
    """a bent leg L2: tr at the origin, femur 1000 um along +x, tibia 1000 um along -z (90 deg knee), scaled; the knee
    moved by knee_shift x femur length back towards tr. Centreline sampled every 10 um along the true leg."""
    tr = np.zeros(3)
    knee = np.array([1000.0, 0, 0]) * scale
    ti = knee + np.array([0, 0, -1000.0]) * scale
    X = np.concatenate([np.linspace(tr, knee, 100), np.linspace(knee, ti, 100)[1:]])
    kn = knee + (tr - knee) * knee_shift
    P = {"l_2_tr_l": tr, "l_2_fe_l": kn, "l_2_ti_l": ti}
    P.update({n.replace("_l", "_r"): x * np.array([1, -1, 1]) for n, x in P.items()})  # mirror-symmetric partner
    return P, X


def _judge(P, X, cfg_extra=None):
    sp = _Sp()
    sp.cfg = {**LR.DEFAULTS, "split_len": True, **(cfg_extra or {})}
    sp.pop, sp.row, sp.name, sp.BL = _Pop(), {}, "x", 4000.0  # femur ~ 1/3 BL: a 15 % knee shift = 4.9 % BL
    sp.prod = _Prod(P, {"l_2_tr_l", "l_2_ti_l", "l_2_tr_r", "l_2_ti_r"})
    sp.limbs = {"L2": dict(X=X)}
    pos = {n: P[n] for n in ("l_2_tr_l", "l_2_fe_l", "l_2_ti_l")}
    info = {"l_2_fe_l": dict(source="product", kind="lowconf", agree=False, has_fit=False)}
    return LR.Judge(sp, "L2", pos, info, E={"segments": {}})


def _segs(P, mu_log):
    """population-referenced, traced segments femur / tibia whose absolute length check fails"""
    out = []
    for a, b in (("l_2_tr_l", "l_2_fe_l"), ("l_2_fe_l", "l_2_ti_l")):
        L = float(np.linalg.norm(P[b] - P[a]))
        sdev = float(np.log(L) - mu_log)
        out.append(
            dict(
                length_um=L,
                rigid=True,
                len_ok=abs(sdev) <= 0.2,
                len_src="population",
                len_dev=abs(sdev),
                len_tol=0.2,
                len_signed=sdev,
                tube_ok=True,
                step_ok=True,
                ok=abs(sdev) <= 0.2,
            )
        )
    return out


def test_split_accepts_long_limb_at_apex_and_refuses_moved_knee():
    mu = float(np.log(1000.0))  # the population expects 1000 um segments
    # 1.3x longer limb (outside the absolute gate), knee at the bend: accepted by the split, pinned by the apex
    P, X = _leg(scale=1.3)
    j = _judge(P, X)
    prox, dist = _segs(P, mu)
    assert not prox["len_ok"] and not dist["len_ok"]
    ev = j.split_check(2, "l_2_fe_l", prox, dist)
    assert ev["ok"] and ev["apex"]["ok"] and prox["len_src"] == "population split" and prox["ok"] and dist["ok"]
    # the same limb with the knee moved 15 % of the femur towards the trochanter on BOTH sides (a mirror-consistent
    # error the partner veto cannot see): the split ratio (log(0.85/1.0x)) still passes, the apex pin refuses it
    P, X = _leg(scale=1.3, knee_shift=0.15)
    P["l_2_fe_r"] = P["l_2_fe_l"] * np.array([1, -1, 1])
    j = _judge(P, X)
    prox, dist = _segs(P, mu)
    ev = j.split_check(2, "l_2_fe_l", prox, dist)
    assert ev is not None and not ev["ok"] and not ev["apex"]["ok"]
    assert dist["len_src"] == "population" and not dist["ok"]  # nothing relaxed (the tibia stays refused)
    # a chain-fit alternative that disagrees with the product joint: the split does not apply (frozen path)
    P, X = _leg(scale=1.3)
    j = _judge(P, X)
    j.info["l_2_fe_l"]["has_fit"] = True
    prox, dist = _segs(P, mu)
    ev = j.split_check(2, "l_2_fe_l", prox, dist)
    assert ev["ok"] is False and "guard" in ev and not prox["ok"]


def test_split_ratio_catches_one_tarsomere_offset():
    """serial_both_lost's evidence: moving ta one tarsomere distally moves a whole tarsomere's length from the tarsus
    rest to the basitarsus; the population split of the ti -> pt chord refuses it, the true position passes."""
    sp = _Sp()
    sp.cfg = dict(LR.DEFAULTS)
    sp.pop, sp.row, sp.name = _Pop(), {}, "x"  # expected log(L_basi / L_rest) = 0, sd 0.1 -> tol 0.25
    j = LR.Judge.__new__(LR.Judge)
    j.sp, j.ch = sp, "L3"
    basi, rest, t2 = 1000.0, 1000.0, 300.0  # the tarsus rest = 4 tarsomeres, the first 300 um long
    right = j.split_ratio(4, dict(length_um=basi), dict(length_um=rest))
    off = j.split_ratio(4, dict(length_um=basi + t2), dict(length_um=rest - t2))
    assert right["ok"] and not off["ok"]
