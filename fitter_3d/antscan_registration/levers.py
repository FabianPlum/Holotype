"""The status levers of regpipe-2.1-exp, ported into regpipe-2.2-cand (all OFF by default).

One option of the command, `--levers LIST`, switches levers on; the default is none, and with no lever on every step
and every output is regpipe-1.1's. Each lever sets a per-lever option (which can also be given on its own):

  key  what                                                                                   step(s)          option it sets
  A1   a recovered coxa base counts as verified when two socket predictions agree            status           --verify-root two
       (the consumers of lengths keep it an estimate: K ROOT_SCOPE 'status')
  A5   the left/right length rule flags the SHORTER side when the longer side is a           status           --lr-side shorter
       plausible length reference (population prior), else both sides
  C1   truncation test: a leg / antenna that ends early goes to review                       status           --truncation-test
  E1   a joint off its own traced centreline (or beyond its traced tip) -> review            status           --honesty e1
  E2   a joint implausibly placed ALONG its limb -> review (tests L, A, T)                   status           --honesty e2
  G    a doubted head end gets a second opinion: the leg cue (hind / fore femur + tibia)     headend (own     --headend-check
       AND a registration from both ends must agree; rescued -> partial, never model grade   step before the
       (grade M9); the two registrations run only for doubted specimens whose leg cue        status step)
       decides (headend.py, headend-0.3)
  C1a  C1 in ADVISORY mode: the truncation test is computed exactly as C1 computes it and    status           --truncation-advisory
       written per limb into the status json (`truncation_advisory`), summary.csv (one
       column per limb) and truncation_advisory.csv; it changes NO segment code, class,
       length or flag. Dropped when C1 is on: C1 records the same verdicts itself
  UM   the flag of um_per_model_unit follows the flags' definition (1 when a trunk part is   status           --um-flag doc
       in review; regpipe-1.1 writes 0)
  UT   the unposed bundle ALSO written twist-free (OUT/export_untwist/): ti, ta (+pt), an_2    status (export)  --untwist
       (+an_3) swing-only relative to the parent, scape as UC1; this run's decisions kept;
       no decision, class, length, flag, morphometric value or OUT/export/ file changes

Aliases: none, candidate21 (= A5, E1, E2, G, C1a, UM: the frozen candidate of regpipe-2.1-exp; with UT its export), E
(= E1, E2). Not ported from regpipe-2.1-exp (not part of its frozen candidate): B (pin), C2 (tarsus unit), D
(rootless), COL (collapse rule), UTS (untwist stage file) and --reuse-registrations.
--levers only switches levers ON, an explicit per-lever option is never overridden. The version label of the outputs
and the record `exploratory` are built in recipes.py (one place for every option of this version).
"""

LEVERS = ("A1", "A5", "C1", "E1", "E2", "G")
EXTRA = ("C1a", "UM", "UT")
KEYS = LEVERS + EXTRA  # the order of the keys in the version label
CANDIDATE21 = ("A5", "E1", "E2", "G", "C1a", "UM")  # the frozen candidate of regpipe-2.1-exp (UT is its export key)
ALIASES = {"none": (), "candidate21": CANDIDATE21, "E": ("E1", "E2")}
STATUS_ONLY = ("A1", "A5", "C1", "E1", "E2", "C1a", "UM", "UT")  # change nothing before the status step (G registers)


class LeverError(ValueError):
    pass


def parse(text):
    """'A5,C1,E' -> ('A5', 'C1', 'E1', 'E2') in the order of KEYS (C1 makes C1a redundant: C1a is dropped). Keys are
    matched without regard to case. LeverError for an unknown key."""
    canon = {k.upper(): k for k in KEYS}
    keys = set()
    for tok in [t.strip() for t in str(text or "").split(",") if t.strip()]:
        if tok in ALIASES:
            keys |= set(ALIASES[tok])
        elif tok.upper() in canon:
            keys.add(canon[tok.upper()])
        else:
            raise LeverError(
                f"--levers: unknown lever {tok!r}; known: {', '.join(KEYS)}; aliases: {', '.join(ALIASES)}"
            )
    if "C1" in keys:
        keys.discard("C1a")
    return tuple(k for k in KEYS if k in keys)


def apply(a):
    """switch the per-lever options of the argparse namespace `a` on for every lever in a.levers (an option that is
    already on keeps its own value). Returns the active keys (from the options, so that a per-lever option given
    without --levers counts too)."""
    keys = parse(getattr(a, "levers", "") or "")
    if "A1" in keys and getattr(a, "verify_root", "off") == "off":
        a.verify_root = "two"
    if "A5" in keys and getattr(a, "lr_side", "weaker") == "weaker":
        a.lr_side = "shorter"
    if "C1" in keys:
        a.truncation_test = True
    if "G" in keys:
        a.headend_check = True
    if "C1a" in keys:
        a.truncation_advisory = True
    if "UM" in keys and getattr(a, "um_flag", "tree") == "tree":
        a.um_flag = "doc"
    if "UT" in keys:
        a.untwist = True
    hon = getattr(a, "honesty", "off")
    if "E1" in keys or "E2" in keys:
        want = {k for k in ("E1", "E2") if k in keys} | ({"E1", "E2"} if hon == "all" else {hon.upper()} - {"OFF"})
        a.honesty = "all" if want == {"E1", "E2"} else want.pop().lower()
    return active(a)


def active(a):
    """the active lever keys of a namespace with the per-lever options (missing options count as off)"""
    on = []
    vr = getattr(a, "verify_root", "off")
    if vr != "off":
        on.append("A1" if vr == "two" else f"A1[{vr}]")
    ls = getattr(a, "lr_side", "weaker")
    if ls != "weaker":
        on.append("A5" if ls == "shorter" else f"A5[{ls}]")
    if getattr(a, "truncation_test", False):
        on.append("C1")
    hon = getattr(a, "honesty", "off")
    if hon in ("e1", "all"):
        on.append("E1")
    if hon in ("e2", "all"):
        on.append("E2")
    if getattr(a, "headend_check", False):
        on.append("G")
    if getattr(a, "truncation_advisory", False) and not getattr(a, "truncation_test", False):
        on.append("C1a")
    if getattr(a, "um_flag", "tree") != "tree":
        on.append("UM")
    if getattr(a, "untwist", False):
        on.append("UT")
    return tuple(on)
