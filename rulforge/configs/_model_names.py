"""Resolve public families and variants to their original configuration files."""
from collections import namedtuple
from pathlib import Path


HISTORICAL_METHODS = tuple(sorted(path.stem for path in
                                  (Path(__file__).resolve().parent / "models").glob("*.json")))
HIDDEN_METHODS = frozenset(("temporal_loss", "temporal_legacy_experimental", "proposal"))
PUBLIC_METHODS = tuple(name for name in HISTORICAL_METHODS if name not in HIDDEN_METHODS)

Family = namedtuple("Family", "display_name variants")

_FAMILY_OVERRIDES = {
    "gcu-transformer": Family("GCU-Transformer", {"default": "transformer"}),
    "lstm-attention": Family("LSTM encoder-decoder with attention", {"default": "attention"}),
    "stacked-lstm-mlp": Family("Stacked LSTM with MLP regressor", {"default": "lstm"}),
    "cnn-regression": Family("Deterministic CNN regressor", {"default": "vae"}),
    "rvae": Family("RVAE", {
        "joint-reconstruction": "rvae",
        "latent-kl-readout": "rvae_nahuel",
    }),
    "cvae": Family("CVAE", {
        "feature-gru-frozen": "cvae",
        "latent-mean-lstm": "cvae_corrected",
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
    "contrastive-enhanced": "Anchor and pair refinement",
    "contrastive-loss": "Contrastive BiLSTM (SupCR)",
    "gan": "Censored adversarial RUL (SRGAN)",
    "koopman": "Conditioned Koopman dynamics",
    "koopman_vae": "Variational Koopman dynamics",
    "rbm": "Convolutional RBM pretraining",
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
    raise ValueError("Unknown RUL method {!r}. See available_models() or available_methods().".format(method))
