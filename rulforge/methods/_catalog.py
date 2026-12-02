"""Scientific descriptions for the public method catalog."""

from importlib import import_module
from inspect import getdoc
import re


_METHOD_GROUPS = {
    "AE": ("reconstruction", "Window reconstruction and downstream point regression"),
    "CVAE": ("reconstruction", "Semi-supervised Gaussian reconstruction and frozen-feature readout"),
    "RVAE": ("reconstruction", "Gaussian latent inference, signal reconstruction and sampled CRPS"),
    "CBHRL": ("metric_learning", "Supervised contrastive gaps and staged readout"),
    "SSL": ("metric_learning", "Unlabelled temporal gaps and supervised regression"),
    "Siamese": ("metric_learning", "Paired target differences and point regression"),
    "USL": ("metric_learning", "Observed anchors, temporal refinement and EWC"),
    "KIDM": ("latent_dynamics", "Window reconstruction and conditioned Koopman rollouts"),
    "KoopmanVAE": ("latent_dynamics", "Variational representation and sampled RUL prediction"),
    "RBM": ("generative", "Energy-based contrastive divergence and convolutional transfer"),
    "SRGAN": ("generative", "Adversarial generation in supervised and censored RUL learning"),
    "SAMSVAE": ("generative", "Sequential Gaussian ELBO with prediction and optional reconstruction"),
    "DirectRegression": ("deterministic", "Point prediction"),
    "HeteroscedasticRegression": ("probabilistic", "Input-conditioned Gaussian variance"),
    "MCDropoutRegression": ("probabilistic", "Stochastic dropout inference"),
    "DeepEnsembleRegression": ("probabilistic", "Mixture of independently trained Gaussian members"),
    "FlipoutRegression": ("probabilistic", "Bayesian weights with Flipout sampling"),
    "LocalReparameterizationRegression": ("probabilistic", "Bayesian weights with local reparameterization"),
    "RadialVariationalRegression": ("probabilistic", "Radial variational weight posterior"),
    "RVE": ("probabilistic", "Variational latent inference and empirical prediction"),
    "CoxPH": ("continuous", "Cox hazard and partial likelihood"),
    "WeibullRUL": ("continuous", "Continuous Weibull censored likelihood"),
    "DeepHit": ("discrete", "Discrete likelihood and event-time ranking"),
    "DiscreteWeibullRUL": ("discrete", "Discrete Weibull censored likelihood"),
    "StatisticalPseudoLabels": ("distillation", "Teacher and student learning"),
    "Similarity": ("trajectory_matching", "Matching masked scalar health-indicator histories"),
}


def method_taxonomy(name, constructor):
    group, objective = _METHOD_GROUPS[name]
    return dict(family=constructor.__module__.split(".")[2], group=group, objective=objective)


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
    "transformer": "GCUTransformer is the implementation name. The exact source paper is unresolved.",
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
    "transformer": "Uses GCUTransformer with gated time and sensor streams and a point head.",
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


def citation(preset, implementation):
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


def describe_preset(preset, implementation, config):
    """Describe the configured prediction, transfer and source."""
    reference = citation("bayesrul" if preset.startswith("bayesrul_") else preset, implementation)
    if reference and preset not in _UNVERIFIED:
        reference["source_kind"] = "preprint" if "arxiv.org" in (reference["url"] or "") else "publication"
    prediction = _FORECASTS.get(config["training"].get("prediction"), "point RUL")
    if preset.startswith("bayesrul_"):
        prediction = ("single Gaussian RUL" if preset == "bayesrul_hnn"
                      else "Gaussian mixture RUL with uncertainty decomposition")
    return dict(reference=reference, unresolved_reference=_UNVERIFIED.get(preset),
                adaptations=_ADAPTATIONS.get(preset), uncertainty=_UNCERTAINTY.get(preset),
                fine_tuning_details=_FINE_TUNING.get(preset), prediction=prediction)
