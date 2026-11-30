"""Resolve public families and variants to their original configuration files."""
from pathlib import Path
from .model_family import Family


_MODELS_ROOT = Path(__file__).resolve().parent / "models"
_PRESETS = {}
for path in sorted(_MODELS_ROOT.glob("*/*.json")):
    if path.stem.startswith("_"):
        continue
    if path.stem in _PRESETS:
        raise RuntimeError("Duplicate model preset: " + path.stem)
    _PRESETS[path.stem] = path

HISTORICAL_METHODS = tuple(sorted(_PRESETS))


class ModelNames:
    @staticmethod
    def preset_path(name):
        """Return the authoritative JSON file for a resolved preset identifier."""
        return _MODELS_ROOT.parent / "modular.json" if name == "modular" else _PRESETS[name]

    @staticmethod
    def resolve_method(method, variant=None):
        """Return the actual preset file stem for a public or historical selection."""
        if not isinstance(method, str) or (variant is not None and not isinstance(variant, str)):
            raise TypeError("Method and variant must be names")
        if ":" in method:
            if variant is not None:
                raise ValueError("Specify a variant either in the method selector or as variant=")
            method, variant = method.split(":", 1)
        if method in FAMILIES:
            choices = FAMILIES[method].variants
            selected = next(iter(choices)) if variant is None else variant
            if selected not in choices:
                raise ValueError("Unknown variant {!r} for {!r}. Choose from {}".format(
                    selected, method, ", ".join(choices)))
            return choices[selected]
        if variant is not None:
            raise ValueError("Variant selection requires a public model family; received {!r}".format(method))
        if method in HISTORICAL_METHODS or method == "modular":
            return method
        raise ValueError("Unknown RUL method {!r}. See available_models() .".format(method))


HIDDEN_METHODS = frozenset(("temporal_loss",))
PUBLIC_METHODS = tuple(name for name in HISTORICAL_METHODS
                       if name not in HIDDEN_METHODS)


_FAMILY_OVERRIDES = {
    "contrastive_enhanced": Family("USL", {"default": "contrastive-enhanced"}),
    "contrastive_loss": Family("CBHRL", {"default": "contrastive-loss"}),
    "gcu-transformer": Family("GCU-Transformer", {"default": "transformer"}),
    "lstm-attention": Family("LSTM encoder-decoder with attention", {"default": "attention"}),
    "stacked-lstm-mlp": Family("Stacked LSTM with MLP regressor", {"default": "lstm"}),
    "cnn-regression": Family("Deterministic CNN regressor", {"default": "vae"}),
    "rvae": Family("RVAE", {
        "joint-reconstruction": "rvae",
    }),
    "cvae": Family("CVAE", {
        "feature-gru-frozen": "cvae",
    }),
    "bayesrul": Family("BayesRUL", {
        "heteroscedastic": "bayesrul_hnn",
        "mc-dropout": "bayesrul_mcd",
        "deep-ensemble": "bayesrul_de",
        "local-reparameterization": "bayesrul_lrt",
        "flipout": "bayesrul_fo",
        "radial": "bayesrul_rad",
    }),
}

_DISPLAY_NAMES = {
    "bayesian_lstm": "Bayesian LSTM",
    "cnn_autoencoder": "CNN reconstruction pretraining",
    "gan": "Censored adversarial RUL (SRGAN)",
    "kidm": "KIDM",
    "koopman_vae": "Variational Koopman dynamics",
    "rbm": "Convolutional RBM pretraining",
    "rve": "RVE",
    "sam_svae": "SAM-SVAE",
    "siamese": "Siamese convolutional RUL",
    "similarity": "Health trajectory similarity",
    "ssl": "Paired CNN self-supervision",
    "statistical-pseudo-labels": "Statistical pseudo-label distillation",
}
_grouped = {preset for family in _FAMILY_OVERRIDES.values() for preset in family.variants.values()}
FAMILIES = dict(_FAMILY_OVERRIDES, **{
    name: Family(_DISPLAY_NAMES.get(name, name), {"default": name})
    for name in PUBLIC_METHODS if name not in _grouped
})

PRESET_SELECTIONS = {preset: (family, variant)
                     for family, entry in FAMILIES.items() for variant, preset in entry.variants.items()}


preset_path = ModelNames.preset_path
resolve_method = ModelNames.resolve_method
