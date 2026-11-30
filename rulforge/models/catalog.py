"""Predefined methodology metadata joined to live preset configuration."""
from importlib import import_module
from inspect import getdoc
import re

from rulforge.architectures.registry import selection_name
from rulforge.configs.model_configuration import BAYESRUL_METHODS, load_config
from rulforge.configs._model_names import FAMILIES, HISTORICAL_METHODS, preset_path
from rulforge.learning.protocols import protocol_name



ACTIVE_MODELS = HISTORICAL_METHODS  # Full inventory for historical validation.
ACTIVE_GRAPHS = ('ASTGCNN', 'DVGTformer', 'FC_STGNN', 'GRU_CM', 'HAGCN', 'HierCorrPool', 'LOGO', 'RGCNU', 'STAGNN', 'STFA', 'STGNN', 'ST_Conv')

# References with no single registered network docstring, and wrapped or
# ambiguous references that need explicit bibliographic treatment.
_REFERENCES = {
    "kidm": ("Garmaev and Fink (2024), Deep Koopman Operator-based degradation modelling.",
             "https://doi.org/10.1016/j.ress.2024.110351"),
    "contrastive-enhanced": ("A contrastive learning framework enhanced by unlabeled samples for remaining useful life prediction.",
                             "https://www.sciencedirect.com/science/article/pii/S0951832023000789"),
    "sam_svae": ("Zhang et al. (2026), Remaining useful life prediction based on self-attention mechanism-sequential variational autoencoder.",
                 "https://doi.org/10.1016/j.aei.2025.104242"),
    "CNLSTM": ("Jayasinghe et al. (2019).", "https://doi.org/10.1109/ICIT.2019.8754956"),
    "InceptionTime": ("Ismail Fawaz et al. (2020).", "https://doi.org/10.1007/s10618-020-00710-y"),
    "bayesrul": ("Basora et al., A benchmark on uncertainty quantification for deep learning prognostics.",
                 "https://doi.org/10.1016/j.ress.2024.110513"),
    "contrastive-loss": ("Contrastive BiLSTM-enabled Health Representation Learning for Remaining Useful Life Prediction.",
                         "https://www.sciencedirect.com/science/article/pii/S0951832024002837"),
    "STFA": ("Kong et al. (2022), Spatio-Temporal Fusion Attention for Remaining Useful Life Prediction.",
             "https://doi.org/10.1109/TIM.2022.3184352"),
    "rve": ("Costa and Sánchez (2022), Variational encoding approach for interpretable assessment of "
                    "remaining useful life estimation.", "https://doi.org/10.1016/j.ress.2022.108353"),
}
_UNVERIFIED = {
    "attention": "No unique source publication identified for the assembled attention model.",
    "transformer": "GCU_Transformer is the implementation name. The exact source paper is unresolved.",
    "rvae": "Scientific attribution of the joint reconstruction and sampled-CRPS recipe is unresolved.",
    "cvae": "The archived Chen et al. (2024) attribution lacks a resolved bibliographic record.",
    "sam_svae": "The paper describes dynamic serialization and a control-theoretic latent state space. "
                "The local Gaussian model has attention-weighted recurrent contexts and an auxiliary "
                "reconstruction objective. An exact implementation match remains unverified.",
    "siamese": "No specific published training recipe has been established for the paired convolutional model.",
    "koopman_vae": "This local recurrent implementation has no documented paper match. Published TFK-VAE uses "
                   "time-frequency embeddings and Transformer variational encoding.",
}

_ADAPTATIONS = {
    "attention": "Sensor-feature attention feeds an LSTM encoder and an additive-attention decoder with a point head.",
    "lstm": "Stacked recurrent features feed a point MLP. The trainer normalizes observed RUL "
            "with a training-only scale.",
    "vae": "Fits a deterministic CNN with normalized embeddings and norm-based RMSE.",
    "transformer": "Uses GCU_Transformer with gated time and sensor streams and a point head.",
    "rvae": "Joint reconstruction MSE, sampled latent KL and observed-RUL empirical CRPS. Uses diagonal Gaussian "
            "location and scale, an LSTM decoder and an affine readout in one joint stage.",
    "rve": "Native Torch port of the archived Keras model. A sentinel-masked bidirectional LSTM outputs mean "
                  "and log variance. A dense point head fits RUL MSE on one latent draw plus Gaussian KL. "
                  "The local predictor has no reconstruction decoder and returns repeated RUL draws.",
    "cvae": "Independent labelled and unlabelled dense Gaussian branches. Reconstruct with MSE plus KL, then "
            "copy unlabelled encoder weights. The frozen labelled branch supplies deterministic intermediate "
            "features to a GRU trained with RMSE. The current default sums KL over latent coordinates per time step.",
    "gan": "Uses the local labelled/censored batch and neighbour-matching pipeline, with an optional generator.",
    "similarity": "Fits a masked health trajectory and reconstructs signals. RUL uses matching against local training histories.",
    "RGCNU": "Retains an internal dispersion branch. The active benchmark fit and evaluation use point MSE and point forecasts.",
    "HierCorrPool": "Bearing datasets use the shared patch feature extractor in place of the historical STFT front end.",
    "STFA": "Uses the C-MAPSS sensor prior and expands a bearing-axis prior over extracted FEMTO1 features.",
    "kidm": "Uses reconstruction for gradient updates, rollout and observable errors for validation, and fits a latent readout.",
    "bayesian_lstm": "Uses the local Flipout recurrent implementation and Gaussian readout with weight-KL regularization.",
    "sam_svae": "Attention-weighted forward and backward recurrent contexts condition sequential "
                "Gaussian priors and posteriors. The joint ELBO combines labelled Gaussian RUL and "
                "optional unlabelled sensor reconstruction. Inference uses the supervised latent prior.",
    "siamese": "Uses a shared pooled convolutional representation with an auxiliary loss on paired RUL gaps.",
    "koopman_vae": "Uses consecutive windows for Gaussian KL, later-window mean alignment and empirical RUL CRPS.",
    "contrastive-loss": "Uses within-trajectory observed RUL differences as SupCR targets, then fits a point readout. Exact paper-protocol parity is open.",
    "contrastive-enhanced": "Labelled anchor regression followed by temporal-gap refinement with EWC.",
    "cnn_autoencoder": "Paired CNN reconstruction before supervised CNN RUL, with optional domain discrimination.",
    "ssl": "Within-trajectory temporal distance supplies a label-free target for CNN embedding distance. The downstream CNN then fits observed RUL.",
    "rbm": "Contrastive divergence supplies the first CNN convolution weights and hidden biases.",
    "statistical-pseudo-labels": "Local teacher/student distillation fits the student to observed RUL and teacher outputs.",
}

_FINE_TUNING = {
    "vae": "Optimizes the CNN encoder and regression head.",
    "cvae": "Copies the unlabelled encoder and freezes both encoders and decoder while fitting the GRU.",
    "contrastive-loss": "Reinitializes the readout. The optimizer remains head-only when encoder gradients are later enabled.",
    "kidm": "Uses reconstruction gradients and fits the RUL readout from labelled reference latents.",
}

# Prediction semantics keyed by the prediction adapter, independent of preset names
# used for serialization.
_FORECASTS = {
    "bayesian_lstm": "Gaussian mixture from Flipout weight draws",
    "rvae": "empirical RUL draws",
    "rve": "empirical RUL draws",
    "koopman_vae": "empirical RUL draws",
    "sam_svae": "Gaussian RUL at the terminal sequence step",
    "similarity": "point RUL from health-trajectory matching",
    "kidm": "point RUL from a fitted latent readout",
}


_METHODOLOGY_TAGS = {
    "ssl": ("temporal", "self_supervised"),
    "contrastive-enhanced": ("temporal", "semi_supervised"),
    "contrastive-loss": ("supervised_representation",),
    "kidm": ("reconstruction",),
    "koopman_vae": ("variational",),
    "cnn_autoencoder": ("direct_regression",),
    "similarity": ("health_indicator",),
    "rbm": ("direct_regression",),
}
_UNCERTAINTY = {
    "bayesian_lstm": "weight_posterior",
    "bayesrul_hnn": "conditional_gaussian",
    "bayesrul_mcd": "monte_carlo_dropout",
    "bayesrul_de": "deep_ensemble",
    "bayesrul_lrt": "weight_posterior",
    "bayesrul_fo": "weight_posterior",
    "bayesrul_rad": "weight_posterior",
    "rvae": "latent_sampling",
    "rve": "latent_sampling",
    "koopman_vae": "latent_sampling",
    "sam_svae": "conditional_gaussian",
}


class ModelCatalog:
    @staticmethod
    def _citation(family, preset, implementation):
        if family in _REFERENCES:
            return dict(zip(("citation", "url"), _REFERENCES[family]))
        if preset in _REFERENCES:
            return dict(zip(("citation", "url"), _REFERENCES[preset]))
        if implementation:
            constructor = implementation
            for item in (constructor, import_module(constructor.__module__)):
                match = re.search(r"^References\n-+\n(.*?)(?=\n\n|\Z)", getdoc(item) or "", re.M | re.S)
                if match:
                    citation = " ".join(match[1].split())
                    urls = re.findall(r"https?://[^\s]+", citation)
                    return dict(citation=citation, url=urls[0].rstrip(".,;") if urls else None)
        return None

    @staticmethod
    def _model_variant(family, variant, preset):
        config = load_config(preset)
        profile, arch = config["training"], config["architectures"]
        graph = profile["builder"] == "graph"
        model = selection_name(arch.get("model", arch.get("student", "")))
        constructor = ModelCatalog._model_class(family, preset)
        implementation = constructor._network
        reference = ModelCatalog._citation(family, preset, implementation)
        if reference and preset not in _UNVERIFIED:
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
        origin = implementation.__module__ + "." + implementation.__name__
        adaptations = _ADAPTATIONS.get(preset)
        if graph and adaptations is None:
            adaptations = ("Preset configures graph geometry, optimization and dataset-specific feature processing "
                           "through the shared graph adapter.")
        if profile["builder"] == "catalog_model":
            adaptations = ("Native PyTorch port of the CeRULEo Keras catalog with local window preparation "
                           "and optimizer settings. See third_party/licenses/CeRULEo-MIT.txt.")
        if preset in BAYESRUL_METHODS:
            commit = '2943f4d85a1bb71910c100c956b32c3f6b595ceb'
            origin += " (native port of lbasora/bayesrul at {})".format(commit)
            adaptations = "Uses native Gaussian or Gaussian-mixture predictive distributions."
            prediction = ("single Gaussian RUL" if config["bayesrul"]["method"] == "hnn" else
                          "Gaussian mixture RUL with uncertainty decomposition")
            if config["bayesrul"]["method"] == "de":
                origin = "rulforge.inference.ensemble.DeepEnsemble of " + origin
        else:
            prediction = _FORECASTS.get(profile.get("prediction"), "point RUL")
        selector = family if variant == "default" else family + ":" + variant
        aliases = ()
        tags = _METHODOLOGY_TAGS.get(preset, ())
        if graph:
            tags += ("graph",)
        encoder = arch.get("encoder")
        if graph:
            encoder = dict(integrated=model, input="(batch, nodes, time)", representation="graph",
                           implementation=origin)
        auxiliary = {role: selected for role, selected in arch.items()
                     if role not in ("model", "encoder", "decoder", "regressor")}
        if preset == "cvae":
            auxiliary.update(unlabelled_encoder=encoder)
        return dict(
            id=variant, selector=selector, historical_identifier=preset,
            methodology=preset_path(preset).parent.name,
            methodology_tags=tags, uncertainty=_UNCERTAINTY.get(preset), aliases=aliases,
            encoder=encoder, regressor=arch.get("regressor"), decoder=arch.get("decoder"), auxiliary=auxiliary,
            protocol=protocol_name(profile), fine_tuning=profile["fine_tuning"],
            fine_tuning_details=_FINE_TUNING.get(preset), losses=config["losses"],
            prediction=prediction, default_config=config,
            class_name=constructor.__name__, class_module=constructor.__module__,
            semi_supervised=preset in {"ssl", "contrastive-enhanced", "rbm", "cnn_autoencoder",
                                       "cvae", "sam_svae", "rvae", "koopman_vae", "kidm", "gan"},
            accepts_unlabelled=preset in {"ssl", "contrastive-enhanced", "rbm", "cnn_autoencoder",
                                          "cvae", "sam_svae", "rvae", "koopman_vae", "kidm", "gan"},
            reference=reference, attribution=attribution, unresolved_reference=_UNVERIFIED.get(preset),
            provenance=origin, adaptations=adaptations,
        )

    @staticmethod
    def _model_class(family, preset):
        import rulforge.models as models

        if family == "bayesrul" or preset in BAYESRUL_METHODS:
            return models.BayesRUL
        return next(getattr(models, name) for name in models.__all__
                    if getattr(getattr(models, name), "_preset", None) == preset)

    @staticmethod
    def _survival_models():
        from . import survival
        return {cls._kind: cls for cls in (getattr(survival, name) for name in survival.__all__)}

    @staticmethod
    def _survival_entry(name, cls):
        citation, url = cls._reference
        variant = dict(
            id="default", selector=name, historical_identifier=None, methodology="survival",
            methodology_tags=("right_censoring",), uncertainty="event_time_distribution", aliases=(),
            encoder="lstm", regressor="survival_head",
            decoder=None, auxiliary={}, protocol="survival_likelihood", fine_tuning="joint",
            fine_tuning_details=None, losses={key: key for key in cls._losses},
            prediction="residual survival distribution and point RUL", default_config=None,
            class_name=cls.__name__, class_module=cls.__module__, accepts_unlabelled=False, semi_supervised=False,
            reference=dict(citation=citation, url=url, source_kind="publication"),
            attribution="native equation-based adaptation", unresolved_reference=None,
            provenance=cls.__module__ + "." + cls.__name__, adaptations=None,
        )
        return dict(id=name, name=cls.__name__, default_variant="default", methodologies=("survival",),
                    variants={"default": variant})

    @staticmethod
    def available_models(*, include_survival=False):
        """List preset-backed families, optionally including the class-only survival methods."""
        names = tuple(FAMILIES) + (tuple(ModelCatalog._survival_models()) if include_survival else ())
        return tuple(sorted(names))

    @staticmethod
    def model_catalog(family=None, *, include_survival=False):
        """Describe public model families and the actual configurations they select.

        Parameters
        ----------
        family : str or None, optional
            Canonical family identifier. None returns all public families.
        include_survival : bool
            Include the constructor-configured survival models in the full listing.
            Specific survival families can always be requested by identifier.

        Returns
        -------
        dict
            Family metadata including selectable variants, original preset
            identifiers, training and prediction contracts, and provenance.
        """
        families = ModelCatalog.available_models(include_survival=include_survival) if family is None else (family,)
        survival = ModelCatalog._survival_models() if include_survival or family is not None else {}
        result = {}
        for name in families:
            if name in survival:
                result[name] = ModelCatalog._survival_entry(name, survival[name])
                continue
            if name not in FAMILIES:
                raise ValueError("Unknown public family {!r}. See available_models().".format(name))
            entry = FAMILIES[name]
            variants = {variant: ModelCatalog._model_variant(name, variant, preset)
                        for variant, preset in entry.variants.items()}
            result[name] = dict(id=name, name=entry.display_name, default_variant=next(iter(variants)),
                                methodologies=tuple(dict.fromkeys(item["methodology"] for item in variants.values())),
                                variants=variants)
        return result if family is None else result[family]


available_models = ModelCatalog.available_models
model_catalog = ModelCatalog.model_catalog
