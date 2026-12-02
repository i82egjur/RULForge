"""Locate method configuration files shipped in the package."""

from pathlib import Path


ROOT = Path(__file__).resolve().parent
_PRESETS = {}
for path in sorted((ROOT / "methods").glob("*/*.json")):
    if path.stem in _PRESETS:
        raise RuntimeError("Duplicate method preset: " + path.stem)
    _PRESETS[path.stem] = path

PRESET_NAMES = tuple(sorted(_PRESETS))


def preset_path(name):
    """Return the configuration path for a method preset identifier."""
    if name == "modular":
        return ROOT / "modular.json"
    try:
        return _PRESETS[name]
    except KeyError:
        raise ValueError("Unknown method preset {!r}".format(name)) from None
