"""THE ONE PLACE that lists the options of regpipe-2.2-rc2 (VERSION), the two recipes and the version label.

Every option is OFF by default; with none on, every step and output is regpipe-1.1's bit for bit (version strings
included). `--recipe NAME` of the registration command (and of the joint method's command for its own part) switches a
whole set on; an option given explicitly on the command line wins over the recipe (a JSON option given explicitly is
merged over the recipe's: explicit keys win).

Option families (where they act; how they are given):
  LEVERS      status levers of regpipe-2.1-exp (levers.py: A1, A5, C1, C1a, E1, E2, G, UM, UT)        --levers LIST
  K           status options of rs.status.OPTION_K (BUILD-STATUS, reviewed):                        --K JSON
                REC_ROOT_SOCKETS 2 (a recovered coxa base with two kinds of socket evidence is measurable),
                REC_TIP_ON_CENTRELINE true (a recovered leg tip on the observed tip of its trusted centreline),
                COINCIDENT_COXA_BASES 1.25 (two same-side coxae on one socket: the longer one is flagged; with the
                REVIEW-STATUS corrections: confident joints only, reversal beyond JTOL_BL),
                COXA_BASE_OVERHANG 0.3 (RC2: a measurable coxa whose own skin reaches more than 0.3 coxa lengths
                farther behind its base marker than on the template goes to review: base inside the coxa, short of
                the junction; antscan-best)
  RECOVER     options of the recovery step (BUILD-RECOVER + the REVIEW-RECOVER apex guard):           --recover-opts JSON
                split_len, serial_both_lost, tr_relocate, keep_pending_base, knee_apex_pin
              mirror placement of mandible bases ({} = on with defaults)                              --mandible-mirror JSON
  GEOM        registration-core options (geomreg.surface.OPTS; listed in surface.NEW_OPTS, so that the registration
              log records them only when one differs from its default):                                 --geom-opts JSON
                tube_root_pose (BUILD-SCAPE + the REVIEW-SCAPE stray-island guard);
                tube_tip_tol_bl, f_reach_gate, f_reach_robust, f_reach_coxa, f_reach_dir, f_reach_labels (REACH:
                the tarsus warp anchored on a leg tip beside the centreline's end; the fine stage reaches trunk bulk
                the template lacks, e.g. petiole nodes)
                limb_base_marker "isoline" | "isoline_coxae" (FCOXA / INTEG-3: limb-base marker rows by the isoline
                rule of geomreg.model; antscan-best: isoline_coxae), f_reach_unsup (INTEG-3: no reach next to an
                unsupported trunk part; antscan-best), start_trunk_clip (RC2: validity limits of the closed-form
                start's length ratio for the waist / gaster bones, [0.125, 5] in place of [0.25, 4]; antscan-best)
  JOINTS      options of the joint method (fitter_3d.antscan_joints.run --recipe reads RECIPES[<name>]["joints"];
              TRUNK and BASE, reviewed by REVIEW-TB, corrected by INTEG-2): fix A (--trunk-b1-deep-rel 0.47
              --trunk-b1-deep-ratio 1.5), --trunk-midplane split (per-state copies, inputs never written),
              --trunk-pool-neck, --base-route with {"front": "gross", "mid_hind": "never"} (front legs only, with the
              M1 / M2 corrections). Not in any recipe: --trunk-midplane mesosoma (misfires on real asymmetry) and the
              BASE default (mid / hind bases move against the AntScan annotation convention; on artist meshes it
              improves the joints but not the surfaces: the tunosemi phase decides). The joint options act on the
              joint products, which are inputs of the registration: they do not enter the registration's version
              label (the joint products record them: trunk stage_done.json `trunk_options`, `ensemble_options`,
              `base_route`).

Hook point for a further registration-core option (as FCOXA's marker rule and INTEG-3's f_reach_unsup): its key goes into
geomreg.surface.OPTS (default off) and surface.NEW_OPTS (check_opts knows it then), a short label key into GEOM_KEYS
below, and its value into RECIPES[<name>]["geom_opts"].
"""

import json

from . import BASE_VERSION, VERSION
from . import levers as LV

# --------------------------------------------------------------------------------------------------- the recipes
_STATUS_K = {"REC_ROOT_SOCKETS": 2, "REC_TIP_ON_CENTRELINE": True, "COINCIDENT_COXA_BASES": 1.25}
# RC2 (AntScan): a coxa whose own skin reaches far behind its base marker is not measurable (rs.status.OPTION_K)
_STATUS_K_RC2 = {**_STATUS_K, "COXA_BASE_OVERHANG": 0.3}
_RECOVER = {
    "split_len": True,
    "serial_both_lost": True,
    "tr_relocate": True,
    "keep_pending_base": True,
    "knee_apex_pin": True,
}
# the joint-method part (REVIEW-TB verdicts with the INTEG-2 corrections): fix A, midplane split, neck pooling, front-only
# BASE-ROUTE
# REACH (registration core), as recommended by REACH for AntScan scans ("TRsoc") and artist meshes ("A1")
_REACH = {
    "tube_tip_tol_bl": 0.02,
    "f_reach_gate": [0.06, 0.03],
    "f_reach_robust": 0.01,
    "f_reach_dir": "s2t",
    "f_reach_labels": "own",
    "f_reach_coxa": True,
}
_REACH_ARTIST = {**_REACH, "f_reach_gate": [0.08, 0.04], "f_reach_robust": 0.02}
# INTEG-3 (AntScan): FCOXA's limb-base marker rule on the six coxae (the front coxa ring sits 0.19 coxa lengths off the
# coxa's axis; REACH alone moved the front markers away from the annotations and folded the front coxa bases), and
# no reach next to an unsupported trunk part (a head without usable joints pulled the mesosoma 2-5 % BL forward)
_ANTSCAN_GEOM_INTEG3 = {"limb_base_marker": "isoline_coxae", "f_reach_unsup": True}
# RC2 (AntScan): the start's validity limits of the waist / gaster bones. The first waist bone's length ratio reaches the
# ordinary limit 4 with correct joints, and the isoline rule's smaller root scale pushed one over it: its waist became
# an unregistered rigid block (model grade -> partial). On 916 production scans 4 first waist bones with confident
# joints lie at 4.0-4.7 and 10 second waist bones at 0.19-0.25; the ratios 5.3-6.7 belong to misplaced waist joints
# (confidence 0.31-0.37) and stay refused
_ANTSCAN_GEOM_RC2 = {"start_trunk_clip": [0.125, 5.0]}
_JOINTS = {
    "trunk_b1_deep_rel": 0.47,
    "trunk_b1_deep_ratio": 1.5,
    "trunk_midplane": "split",
    "trunk_pool_neck": True,
    "base_route": True,
    "base_route_opts": {"front": "gross", "mid_hind": "never"},
}
RECIPES = {
    # AntScan micro-CT envelopes (K4 joint products): the frozen candidate of regpipe-2.1-exp (candidate21 + UT), the
    # reviewed status, recovery and scape fixes, REACH's AntScan setting with INTEG-3's two registration options, RC2's
    # waist limits of the start and coxa-overhang status rule, and the reviewed joint-method options (_JOINTS; no
    # mesosoma mode, no BASE default: its mid / hind bases move against the AntScan annotation convention).
    "antscan-best": dict(
        levers="candidate21,UT",
        K=_STATUS_K_RC2,
        recover_opts=_RECOVER,
        mandible_mirror={},
        geom_opts={"tube_root_pose": True, **_REACH, **_ANTSCAN_GEOM_INTEG3, **_ANTSCAN_GEOM_RC2},
        joints=dict(_JOINTS),
    ),
    # clean artist-made meshes: the reviewed status, recovery and scape fixes, which were built on such a set.
    # Of the 2.1 levers only those that make no claim about AntScan populations or noise: UM (a definition fix), C1a
    # (advice only), UT (an extra export), G (acts only on a doubted head end, never makes model grade). A5, E1, E2
    # are left out: their references (segment-length prior, joint-to-centreline scatter, population splits) were
    # built from AntScan scans and were never checked on artist proportions.
    # The joint-method part is the same set for now; the BASE default improves the joints of artist meshes but not their
    # surfaces (REVIEW-TB), so the tunosemi phase decides about it. INTEG-3's limb_base_marker / f_reach_unsup and
    # RC2's start_trunk_clip / COXA_BASE_OVERHANG were evaluated on AntScan scans only: the tunosemi phase decides
    # about them too.
    "artist-best": dict(
        levers="G,C1a,UM,UT",
        K=_STATUS_K,
        recover_opts=_RECOVER,
        mandible_mirror={},
        geom_opts={"tube_root_pose": True, **_REACH_ARTIST},
        joints=dict(_JOINTS),
    ),
}

# ------------------------------------------------------------------------------------------ keys of the version label
K_KEYS = {
    "REC_ROOT_SOCKETS": "RS",
    "REC_TIP_ON_CENTRELINE": "TIP",
    "COINCIDENT_COXA_BASES": "CC",
    "COXA_BASE_OVERHANG": "OVH",
}
REC_KEYS = {
    "split_len": "SL",
    "serial_both_lost": "SB",
    "tr_relocate": "TR",
    "keep_pending_base": "KP",
    "knee_apex_pin": "KA",
}
GEOM_KEYS = {  # the short key of every registration option of the label (a further option: add it here)
    "tube_root_pose": "SCAPE",
    "tube_tip_tol_bl": "TIP_TOL",
    "f_reach_gate": "RG",
    "f_reach_robust": "RR",
    "f_reach_coxa": "RC",
    "f_reach_dir": "RD",
    "f_reach_labels": "RL",
    "f_reach_unsup": "RU",
    "limb_base_marker": "LBM",
    "start_trunk_clip": "STC",
}


class RecipeError(ValueError):
    pass


def recipe(name):
    if name not in RECIPES:
        raise RecipeError(f"--recipe: unknown recipe {name!r}; known: {', '.join(RECIPES)}")
    return RECIPES[name]


def _merge_json(given, base):
    """the recipe's JSON dict `base` with the explicitly given JSON text `given` merged over it (explicit keys win)"""
    out = dict(base)
    if given:
        out.update(json.loads(given))
    return json.dumps(out, sort_keys=True)


def apply(a):
    """--recipe NAME -> the options of the namespace `a` of the registration command (an explicit option wins: --levers
    are added to the recipe's, JSON options are merged with explicit keys winning). Returns the recipe dict or None."""
    name = getattr(a, "recipe", None)
    if not name:
        return None
    r = recipe(name)
    a.levers = ",".join(x for x in (r["levers"], getattr(a, "levers", "") or "") if x)
    if r.get("K"):
        a.K = _merge_json(a.K, r["K"])
    if r.get("recover_opts"):
        a.recover_opts = _merge_json(a.recover_opts, r["recover_opts"])
    if r.get("mandible_mirror") is not None:
        a.mandible_mirror = _merge_json(a.mandible_mirror, r["mandible_mirror"])
    if r.get("geom_opts"):
        given = None if a.geom_opts in (None, "", "{}") else a.geom_opts
        a.geom_opts = _merge_json(given, r["geom_opts"])
    return r


def _fmt(v):
    return ("" if v is True else f"{v:g}" if isinstance(v, float) else str(v)) if v is not None else ""


def option_keys(levers_on, K=None, recover_opts=None, mandible_mirror=None, geom_opts=None):
    """the keys of every option that is on, in a fixed order: the 2.1 levers, the status options, the recovery options,
    the mandible mirror, the registration options. Empty: everything is regpipe-1.1's."""
    keys = list(levers_on or ())
    for k, s in K_KEYS.items():
        v = (K or {}).get(k)
        if v not in (None, False):
            keys.append(s + _fmt(v))
    rec = {k: v for k, v in (recover_opts or {}).items() if v not in (None, False)}
    if rec:
        keys.append(
            "REC[" + ",".join(REC_KEYS.get(k, k) + ("" if v is True else f"={v}") for k, v in sorted(rec.items())) + "]"
        )
    if mandible_mirror is not None:
        keys.append(
            "MM"
            + ("[" + ",".join(f"{k}={v}" for k, v in sorted(mandible_mirror.items())) + "]" if mandible_mirror else "")
        )
    from fitter_3d.geomreg.surface import OPTS

    for k, v in sorted((geom_opts or {}).items()):
        if k in OPTS and v == OPTS[k]:
            continue
        if isinstance(v, (list, tuple)):  # e.g. f_reach_gate (start, end): no comma inside a key of the label
            v = "/".join(_fmt(float(x)) for x in v)
        keys.append(GEOM_KEYS.get(k, k) + ("" if v is True else f"={_fmt(v) if isinstance(v, float) else v}"))
    return keys


def version_label(keys, recipe_name=None):
    """the pipeline version written into the outputs: regpipe-1.1 when no option is on (the code path is regpipe-1.1's);
    VERSION+'+'+<recipe> when the options are exactly the recipe's; else VERSION+'+'+<keys> (a recipe with extra or
    changed options: VERSION+'+'+<recipe>+'|'+<keys>)"""
    keys = list(keys or ())
    if not keys:
        return BASE_VERSION
    if recipe_name:
        r = RECIPES[recipe_name]
        own = option_keys(LV.parse(r["levers"]), r["K"], r["recover_opts"], r["mandible_mirror"], r["geom_opts"])
        if own == keys:
            return f"{VERSION}+{recipe_name}"
        return f"{VERSION}+{recipe_name}|{','.join(keys)}"
    return f"{VERSION}+{','.join(keys)}"


def record(label, keys, recipe_name=None, options=None, geom_opts=None, joint_products=None):
    """the record written beside the version label (status json, summary.json, uc1_bundle.json, the bundles' key
    `exploratory`, the stage file's provenance, EXPLORATORY.json): None when no option is on. It carries the
    registration options in effect (`geom_options`, those not at their default), the joint-method options the recipe
    declares (`joint_options`; they act on the joint products, which are inputs) and what the joint products of the run
    record about them (`joint_products`: joint_option_records)"""
    if not keys:
        return None
    from fitter_3d.geomreg.surface import OPTS

    out = dict(
        version=label,
        keys=list(keys),
        recipe=recipe_name,
        options=dict(options or {}),
        note=f"{VERSION}; regpipe-1.1 is the reported method",
    )
    g = {k: v for k, v in sorted((geom_opts or {}).items()) if not (k in OPTS and v == OPTS[k])}
    if g:
        out["geom_options"] = g
    j = (RECIPES.get(recipe_name) or {}).get("joints") if recipe_name else None
    if j:
        out["joint_options"] = dict(j)
    if joint_products is not None:
        out["joint_products"] = joint_products
    return out


def joint_option_records(joints_dir, names):
    """what the joint products of a run record about the joint-method options: how many carry the ensemble's option
    record (`ensemble_options`, per distinct value) and how many a coxa base moved by BASE-ROUTE. A product that the
    options do not change is production's own (no record), so the counts say where the options acted."""
    import os

    ens, moved, n = {}, 0, 0
    for nm in names:
        f = os.path.join(joints_dir, nm, f"{nm}_joints.json")
        if not os.path.isfile(f):
            continue
        n += 1
        try:
            d = json.load(open(f))
        except ValueError:
            continue
        if d.get("ensemble_options"):
            k = json.dumps(d["ensemble_options"], sort_keys=True)
            ens[k] = ens.get(k, 0) + 1
        det = d.get("joint_detail") or {}
        moved += any(((det.get(j) or {}).get("base_route") or {}).get("applied") for j in det if "_co_" in j)
    return dict(n_products=n, ensemble_options=ens, with_base_route_moved=moved)
