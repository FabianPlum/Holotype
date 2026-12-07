"""Settings shared by the parts of the registration pipeline (model file, cache folder, limb-base marker rule). They are
set by the pipeline's `setup()` / `set_model()` / `set_limb_base_marker()`; nothing here reads the environment and
importing this module changes nothing."""

MODEL = None  # path of the model .pkl (OmniAnt)
CACHE = None  # folder for the cache of the template's outer surface (None: computed in memory, not written)
USABLE_CONF = 0.3  # a joint with a confidence below this is not used by any part (the intake decides who gets it)
LIMB_BASE_MARKER = None  # registration option limb_base_marker (geomreg.model.LIMB_BASE_RULES); None = ring markers


def model():
    if MODEL is None:
        raise RuntimeError("model path not set: call the pipeline's set_model(path) first")
    return MODEL


def check_marker_rule(z, what):
    """a registration file (npz `z`) records the limb-base marker rule it was made with (key `limb_base_marker`, absent
    = ring markers); measuring it with another rule would put its limb-base markers off the registered parts"""
    made = str(z["limb_base_marker"]) if "limb_base_marker" in getattr(z, "files", ()) else None
    if made != (LIMB_BASE_MARKER or None):
        raise ValueError(
            f"{what}: registration made with limb_base_marker={made!r}, read with {LIMB_BASE_MARKER!r} (pass the "
            "registration's --geom-opts to every step)"
        )
