"""Predefined methodology metadata joined to live preset configuration."""
from importlib import import_module
from inspect import getdoc
import re

from rulforge.architectures.registry import _constructor, selection_name
from rulforge.configs import BAYESRUL_METHODS, bayesrul_reference_config, load_config
from rulforge.configs._model_names import FAMILIES, HISTORICAL_METHODS
from rulforge.trainers.protocols import protocol_name

from ._builders import BUILDERS
from ._networks import GRAPH_MODELS, MODELS


ACTIVE_MODELS = HISTORICAL_METHODS  # Full inventory for historical validation.
ACTIVE_GRAPHS = tuple(GRAPH_MODELS)

# References with no single registered network docstring, and wrapped or
# ambiguous references that need explicit bibliographic treatment.
_REFERENCES = {
    "bayesrul": ("Basora et al., A benchmark on uncertainty quantification for deep learning prognostics.",
                 "https://doi.org/10.1016/j.ress.2024.110513"),
    "contrastive-loss": ("Contrastive BiLSTM-enabled Health Representation Learning for Remaining Useful Life Prediction.",
                         "https://www.sciencedirect.com/science/article/pii/S0951832024002837"),
    "STFA": ("Kong et al. (2022), Spatio-Temporal Fusion Attention for Remaining Useful Life Prediction.",
             "https://doi.org/10.1109/TIM.2022.3184352"),
    "rvae_nahuel": ("Costa and Sánchez, Remaining Useful Life Estimation Using a Recurrent Variational Autoencoder.",
                    "https://doi.org/10.1007/978-3-030-86271-8_5"),
}
_UNVERIFIED = {
    "attention": "No unique source publication identified for the assembled attention model.",
    "transformer": "GCU_Transformer is the implementation name. The exact source paper is unresolved.",
    "rvae": "Scientific attribution of the joint reconstruction and sampled-CRPS recipe is unresolved.",
    "cvae": "The archived Chen et al. (2024) attribution lacks a resolved bibliographic record.",
    "cvae_corrected": "Exact publication attribution for this local CVAE revision remains open.",
    "sam_svae": "An exact source-to-publication mapping for this sequential implementation remains open.",
    "siamese": "No specific published training recipe has been established for the paired convolutional model.",
    "koopman_vae": "Direct paper attribution for this local variational extension is unresolved.",
}

_ADAPTATIONS = {
    "attention": "Sensor-feature attention feeds an LSTM encoder and an additive-attention decoder with a point head.",
    "lstm": "The stacked recurrent vector encoder and point MLP use complete-run normalization.",
    "vae": "The historical configuration fits a deterministic CNN with normalized embeddings and norm-based RMSE.",
    "transformer": "Uses GCU_Transformer with gated time and sensor streams and a point head.",
    "rvae": "Joint reconstruction MSE, sampled latent KL and observed-RUL empirical CRPS. Uses diagonal Gaussian "
            "location and scale, an attention recurrent decoder and an affine readout in one joint stage.",
    "rvae_nahuel": "Native Torch port of the archived Keras model. A sentinel-masked bidirectional LSTM outputs mean "
                  "and log variance. A dense point head fits RUL MSE on one latent draw plus Gaussian KL. "
                  "The local predictor has no reconstruction decoder and returns repeated RUL draws.",
    "cvae": "Independent labelled and unlabelled dense Gaussian branches. Reconstruct with MSE plus KL, then "
            "copy unlabelled encoder weights. The frozen labelled branch supplies deterministic intermediate "
            "features to a GRU trained with RMSE.",
    "cvae_corrected": "Independent dense Gaussian branches with revised geometry. Reconstruct with MSE plus KL, "
                      "copy unlabelled encoder weights, then tune the labelled encoder and LSTM on latent means with MSE.",
    "gan": "Uses the local labelled/censored batch and neighbour-matching pipeline, with an optional generator.",
    "similarity": "Fits a masked health trajectory and reconstructs signals. RUL uses matching against local training histories.",
    "RGCNU": "Retains an internal dispersion branch. The active benchmark fit and evaluation use point MSE and point forecasts.",
    "HierCorrPool": "Bearing datasets use the shared patch feature extractor in place of the historical STFT front end.",
    "STFA": "Uses the C-MAPSS sensor prior and expands a bearing-axis prior over extracted FEMTO1 features.",
    "koopman": "Uses reconstruction for gradient updates, rollout and observable errors for validation, and fits a latent readout.",
    "bayesian_lstm": "Uses the local Flipout recurrent implementation and Gaussian readout with weight-KL regularization.",
    "sam_svae": "Uses separate sensor and label recurrent encoders with a local censored auxiliary-stream sampler.",
    "siamese": "Uses a shared pooled convolutional representation with an auxiliary loss on paired RUL gaps.",
    "koopman_vae": "Combines a stochastic recurrent encoder with latent transition consistency, KL and empirical RUL CRPS.",
    "contrastive-loss": "Uses local paired-view augmentation, optimizer and staged readout. Exact paper-protocol parity is open.",
    "contrastive-enhanced": "Local anchor regression followed by paired refinement with EWC.",
    "cnn_autoencoder": "Paired CNN reconstruction before supervised CNN RUL, with optional domain discrimination.",
    "ssl": "Paired feature-distance pretraining shares the downstream CNN encoder.",
    "rbm": "Contrastive divergence supplies the first CNN convolution weights and hidden biases.",
    "statistical-pseudo-labels": "Local teacher/student distillation fits the student to observed RUL and teacher outputs.",
}

_FINE_TUNING = {
    "vae": "Optimizes the CNN encoder and regression head.",
    "cvae": "Copies the unlabelled encoder and freezes both encoders and decoder while fitting the GRU.",
    "cvae_corrected": "Copies the unlabelled encoder and jointly tunes the labelled encoder and stacked LSTM readout.",
    "contrastive-loss": "Reinitializes the readout. The optimizer remains head-only when encoder gradients are later enabled.",
    "koopman": "Uses reconstruction gradients and fits the RUL readout from labelled reference latents.",
}

# Prediction semantics keyed by the prediction adapter, independent of preset names
# used for serialization.
_FORECASTS = {
    "multitask": "point RUL and failure-window probabilities",
    "bayesian_lstm": "Gaussian mixture from Flipout weight draws",
    "rvae": "empirical RUL draws",
    "rvae_nahuel": "empirical RUL draws",
    "koopman_vae": "empirical RUL draws",
    "sam_svae": "Gaussian RUL at the terminal sequence step",
    "similarity": "point RUL from health-trajectory matching",
    "koopman": "point RUL from a fitted latent readout",
}


def _citation(family, preset, implementation):
    if family in _REFERENCES:
        return dict(zip(("citation", "url"), _REFERENCES[family]))
    if preset in _REFERENCES:
        return dict(zip(("citation", "url"), _REFERENCES[preset]))
    if implementation:
        constructor = _constructor(implementation)
        for item in (constructor, import_module(constructor.__module__)):
            match = re.search(r"^References\n-+\n(.*?)(?=\n\n|\Z)", getdoc(item) or "", re.M | re.S)
            if match:
                citation = " ".join(match[1].split())
                urls = re.findall(r"https?://[^\s]+", citation)
                return dict(citation=citation, url=urls[0].rstrip(".,;") if urls else None)
    return None


def _model_variant(family, variant, preset, dataset):
    config = load_config(preset, dataset)
    profile, arch = config["training"], config["architectures"]
    graph = profile["builder"] == "graph"
    registry = GRAPH_MODELS if graph else MODELS
    model = selection_name(arch.get("model", arch.get("student", "")))
    implementation = registry[model][0] if model in registry else {
        "recurrent_autoencoder": "rulforge.models.rvae.RecurrentVAE",
        "koopman_vae": "rulforge.models.koopman_vae.TFKVAE",
        "contrastive_views": "rulforge.architectures.compositions.EncodedRegressor",
    }.get(profile["builder"])
    reference = _citation(family, preset, implementation)
    if reference:
        preprint_link = "arxiv.org" in (reference["url"] or "")
        reference["source_kind"] = "preprint" if preprint_link else "publication"
        attribution = "preprint-associated adaptation" if preprint_link else "published methodology adaptation"
    elif preset in _UNVERIFIED:
        attribution = "unverified scientific attribution"
    elif preset in ("lstm", "vae"):
        attribution = "baseline"
    elif preset == "rbm":
        attribution = "experimental implementation"
    else:
        attribution = "local variant"
    build = BUILDERS[profile["builder"]]
    origin = implementation or build.__module__ + "." + build.__name__
    adaptations = _ADAPTATIONS.get(preset)
    if graph and adaptations is None:
        adaptations = ("Preset configures graph geometry, optimization and dataset-specific feature processing "
                       "through the shared graph adapter.")
    if profile["builder"] == "catalog_model":
        adaptations = ("Native PyTorch port of the CeRULEo Keras catalog with local window preparation "
                       "and optimizer settings. See third_party/licenses/CeRULEo-MIT.txt.")
    if preset in BAYESRUL_METHODS:
        commit = bayesrul_reference_config()["reference_commit"]
        origin += " (native port of lbasora/bayesrul at {})".format(commit)
        adaptations = ("Uses local N-CMAPSS partitions and native predictive distributions. "
                       "Reference defaults and search spaces are pinned separately in bayesrul_reference.json.")
        prediction = ("single Gaussian RUL" if config["bayesrul"]["method"] == "hnn" else
                      "Gaussian mixture RUL with uncertainty decomposition")
        if config["bayesrul"]["method"] == "de":
            origin = "rulforge.models.bayesrul.DeepEnsemble of " + origin
    else:
        prediction = _FORECASTS.get(profile.get("prediction"), "point RUL")
    selector = family if variant == "default" else family + ":" + variant
    encoder = arch.get("encoder")
    if graph:
        encoder = dict(integrated=model, input="(batch, nodes, time)", representation="graph",
                       implementation=implementation)
    auxiliary = {role: selected for role, selected in arch.items()
                 if role not in ("model", "encoder", "decoder", "regressor")}
    if preset in ("cvae", "cvae_corrected"):
        auxiliary.update(unlabelled_encoder=encoder)
    return dict(
        id=variant, selector=selector, historical_identifier=preset,
        aliases=() if preset == selector else (preset,),
        encoder=encoder, regressor=arch.get("regressor"), decoder=arch.get("decoder"), auxiliary=auxiliary,
        protocol=protocol_name(profile), fine_tuning=profile["fine_tuning"],
        fine_tuning_details=_FINE_TUNING.get(preset), losses=config["losses"],
        prediction=prediction, default_config=config, default_dataset=(
            "NCMAPSS" if preset in BAYESRUL_METHODS else "FD001"),
        reference=reference, attribution=attribution, unresolved_reference=_UNVERIFIED.get(preset),
        provenance=origin, builder=build.__module__ + "." + build.__name__, adaptations=adaptations,
    )


def available_models():
    """List the canonical identifiers of public predefined model families."""
    return tuple(sorted(FAMILIES))


def model_catalog(family=None, *, dataset=None):
    """Describe public model families and the actual configurations they select.

    Parameters
    ----------
    family : str or None, optional
        Canonical family identifier. None returns all public families.
    dataset : str or None, optional
        Apply dataset-specific configuration overrides to each default config.
        None returns the shared-plus-preset defaults.

    Returns
    -------
    dict
        Family metadata including selectable variants, original preset
        identifiers, training and prediction contracts, and provenance.
    """
    families = available_models() if family is None else (family,)
    result = {}
    for name in families:
        if name not in FAMILIES:
            raise ValueError("Unknown public family {!r}. See available_models().".format(name))
        entry = FAMILIES[name]
        variants = {variant: _model_variant(name, variant, preset, dataset)
                    for variant, preset in entry.variants.items()}
        result[name] = dict(id=name, name=entry.display_name, default_variant=next(iter(variants)),
                            variants=variants)
    return result if family is None else result[family]
