"""Data, objectives, stage order and transfer rules for learning protocols."""
from importlib import import_module
from typing import NamedTuple, Optional


class Protocol(NamedTuple):
    """A declarative training contract with a lazily resolved stage factory."""

    trainer: str
    plan_ref: str
    stages: tuple
    data: str
    labels: str
    censoring: str
    sampling: str
    components: str
    objectives: str
    optimized: str
    transfer: str
    modular_defaults: Optional[dict] = None

    @property
    def plan(self):
        """Resolve the stage factory when assembling the training lifecycle."""
        module, attribute = self.plan_ref.split(":")
        target = import_module(module if module.startswith("rulforge.") else "rulforge.learning.plans." + module)
        for part in attribute.split("."):
            target = getattr(target, part)
        return target

    @staticmethod
    def protocol_name(profile):
        """Return the procedure selected by a resolved training profile."""
        if "protocol" in profile:
            return profile["protocol"]
        return _PRESET_PROTOCOLS.get(profile["builder"], "supervised")


PROTOCOLS = {
    "survival_likelihood": Protocol(
        "survival", "rulforge.training.survival:SurvivalTrainer.fit", ("survival",),
        "Sensor trajectories and observed duration, event and landmark metadata",
        "Failure or right-censoring follow-up", "Censoring enters conditional likelihood or comparison masks",
        "Asset-weighted windows or one common landmark cohort",
        "Encoder, optional projector and survival head", "Censored likelihood and formulation-specific terms",
        "Joint encoder, projector and head", "Stores training time grid, censoring fit and Cox baseline"),
    "supervised": Protocol(
        "supervised", "supervised:supervised_plan", ("regression",), "Train, validation and test windows",
        "Observed RUL", "Modular uses observed labels only. Presets can filter to complete runs.",
        "Labelled window batches", "Encoder and scalar point or Gaussian readout, or a preset predictor",
        "Configured RUL objective and validation criterion",
        "Predictor or selected downstream parameters", "Single stage", {}),
    "window_reconstruction": Protocol(
        "reconstruction", "reconstruction:window_reconstruction_plan", ("reconstruction", "regression"),
        "Input-only pretraining windows plus labelled train, validation and test windows",
        "Reconstruction targets are the prepared inputs. Regression uses observed RUL.",
        "Unlabelled windows may come from truncated runs. Regression uses observed labels.",
        "Independent shuffled unlabelled and labelled window batches",
        "Vector encoder, sensor-window decoder and scalar point or Gaussian readout",
        "Window reconstruction loss, then configured RUL objective",
        "Encoder and decoder, then predictor or readout according to fine-tuning policy",
        "Downstream uses the exact same encoder instance", {
            "architectures": {"decoder": "recurrent"},
            "losses": {"pretraining": {"name": "mse"}},
            "pretrain_epochs": 10, "pretrain_lr": 0.001, "pretrain_weight_decay": 0.,
        }),
    "graph_regression": Protocol(
        "supervised", "supervised:supervised_plan", ("regression",), "Segments and optional sensor adjacency",
        "Observed RUL", "No censor-aware objective", "Graph batches",
        "Graph methodology with integrated feature extractor and readout", "Point loss with optional graph penalties",
        "Graph predictor and readout", "Single stage"),
    "supervised_distillation": Protocol(
        "supervised", "supervised:distillation_plan", ("teacher", "distillation"), "Labelled windows",
        "Observed RUL and teacher predictions", "Complete-run sampler", "Labelled windows",
        "Teacher and separate student", "Teacher RUL error, then weighted hard and soft errors",
        "Teacher, then newly initialized student", "Teacher supplies predictions, with independent student weights"),
    "variational_readout": Protocol(
        "supervised", "supervised:supervised_plan", ("regression",), "Labelled windows", "Observed RUL",
        "Complete-run sampler", "Labelled windows with optional sentinel padding",
        "Masked recurrent encoder and sampled latent readout",
        "RUL MSE and latent Gaussian KL", "Encoder and readout", "Single stage"),
    "weight_posterior_regression": Protocol(
        "supervised", "supervised:supervised_plan", ("regression",), "Labelled windows", "Observed RUL",
        "Complete-run sampler", "Labelled windows and sampled weights", "Flipout encoder and Gaussian head",
        "Gaussian regression and weight KL", "Encoder and head", "Single stage"),
    "conditional_gaussian_regression": Protocol(
        "supervised", "weight_uncertainty:gaussian_plan", ("deterministic_pretraining (optional)", "gaussian_regression or member_*"),
        "Labelled windows", "Observed RUL", "No censor-aware objective", "Labelled windows and posterior draws as configured",
        "Gaussian readout with optional dropout, posterior weights or independent ensemble",
        "Optional mean MSE followed by Gaussian NLL or weight ELBO", "Mean-path weights followed by predictive model weights. Ensemble members fit independently.",
        "Optional mean fit retains weights. Ensemble members initialize independently."),
    "joint_variational_reconstruction": Protocol(
        "reconstruction", "reconstruction:recurrent_plan", ("joint_reconstruction",), "Observed and optionally censored windows",
        "Observed RUL for regression and sensor targets for reconstruction", "Masks unobserved RUL",
        "Windows, target and censor mask", "Latent Gaussian encoder, decoder and sampled point readout",
        "Empirical CRPS, window reconstruction and sampled KL", "Encoder, decoder and head", "Single joint stage"),
    "variational_reconstruction_transfer": Protocol(
        "reconstruction", "reconstruction:conditional_plan", ("reconstruction", "regression"), "Complete and censored engine histories",
        "Unlabelled reconstruction and observed RUL for regression", "Censored windows form the unlabelled training pool",
        "Separate labelled and unlabelled batches", "Independent dense variational branches, decoder and recurrent head",
        "Reconstruction MSE plus KL, then point regression", "Unlabelled encoder and decoder, then selected labelled branch parameters",
        "Copies unlabelled encoder weights into the labelled encoder before regression"),
    "sequential_variational": Protocol(
        "reconstruction", "reconstruction:sequential_plan", ("sequential_elbo",), "Labelled and optional unlabelled sequences",
        "Observed RUL on labelled path", "Optional censored auxiliary sequences", "Padded sequence batches",
        "Sensor and label recurrent encoders, latent prior/posterior and Gaussian decoder/readout",
        "Supervised sequential ELBO plus weighted unlabelled ELBO", "Joint model", "Single joint stage"),
    "health_indicator_reconstruction": Protocol(
        "reconstruction", "reconstruction:similarity_plan", ("health_indicator",), "Padded histories and degradation references",
        "Health targets generated by preprocessing", "Uses masked histories and estimates RUL by similarity matching",
        "Window sequences and validity masks", "Attention encoder/decoder and health readout",
        "Masked reconstruction and health error", "Encoder, decoder and health readout",
        "Prediction matches learned health trajectories to training references"),
    "paired_window_reconstruction": Protocol(
        "reconstruction", "paired_reconstruction:paired_reconstruction_plan",
        ("reconstruction", "regression"), "Paired and labelled windows",
        "Window targets and observed downstream RUL", "Sampler uses complete and censored windows for preparation",
        "Pair and domain batches, then labelled windows", "CNN encoder/decoder, optional domain head and CNN readout",
        "Reconstruction with optional domain BCE, then point regression", "Reconstruction model, then predictor",
        "Copies pretrained encoder weights"),
    "pair_distance_pretraining": Protocol(
        "relational", "paired_reconstruction:pair_distance_plan",
        ("pair_distance", "regression"), "Paired and labelled windows",
        "Temporal distance for preparation and observed downstream RUL", "Sampler can use truncated histories for pairs",
        "Window pairs with relative target gap", "Shared CNN encoder and point readout",
        "Pair-distance loss, then point regression", "Encoder, then predictor", "Shares encoder weights"),
    "contrastive_divergence": Protocol(
        "generative", "energy_pretraining:contrastive_divergence_plan",
        ("contrastive_divergence", "regression"), "Paired and labelled windows", "Observed RUL for regression",
        "Preparation uses paired windows", "Window pairs, then labelled windows", "Convolutional RBM and CNN predictor",
        "RBM phase contrast, then point loss", "RBM, then CNN predictor",
        "Copies RBM convolutional filters and hidden biases"),
    "paired_regression": Protocol(
        "relational", "relational:siamese_plan", ("paired_regression",), "Labelled windows and paired histories",
        "Point RUL and temporal gap", "Uses censored histories for relative time gaps",
        "Paired examples with labelled regression targets", "Shared convolutional encoder and point head",
        "Siamese MAE with gap penalty", "Shared encoder and head", "Single stage"),
    "target_distance_contrastive": Protocol(
        "relational", "relational:contrastive_plan", ("contrastive_views", "regression"),
        "Paired views and labelled windows", "Target distance in contrastive batches and observed downstream RUL",
        "Uses label or temporal pairing as prepared by the sampler", "Same-trajectory view pairs and labelled windows",
        "Recurrent encoder, projection, point head", "SupCR, then point loss",
        "Encoder and projection, then staged readout", "Shares encoder and rebuilds regression head"),
    "anchor_pair_refinement": Protocol(
        "relational", "relational:enhanced_plan", ("anchor_regression", "pair_refinement"), "Labelled anchors and paired windows",
        "Point RUL, time gap and anchor targets", "Pair refinement includes truncated histories",
        "Anchor, reference and paired endpoint batches", "Encoder and point head",
        "Point loss, then pair loss with EWC and regression", "Predictor in both stages",
        "Retains weights and estimates Fisher/reference parameters"),
    "diffusion_pretraining": Protocol(
        "relational", "relational:stochastic_temporal_plan", ("stochastic_temporal", "probabilistic_readout"),
        "Trajectory pairs and labelled windows", "Temporal gap, then observed RUL",
        "Temporal pairs can use truncated runs", "Same-trajectory temporal indices and labelled windows",
        "Location/diffusion encoder and Gaussian readout", "Temporal displacement CRPS plus scale penalty, then Gaussian loss",
        "Encoder, then scheduled head and encoder optimizers", "Shared encoder"),
    "adversarial_censoring": Protocol(
        "adversarial", "rulforge.training.adversarial:AdversarialTrainer._stages", ("adversarial",), "Observed and optionally censored histories",
        "Observed RUL, censoring times and neighbour labels", "Explicit censor-aware objective",
        "Labelled batches and neighbour-matched censored batches", "Discriminator/readout and optional conditional generator",
        "Point/evidential regression, censoring/matching and generator objectives",
        "Discriminator and optional generator alternate", "Single stage"),
    "conditioned_dynamics_reconstruction": Protocol(
        "reconstruction", "reconstruction:koopman_plan", ("reconstruction",), "Window sequences over a fixed horizon",
        "Sensor reconstruction targets and observed RUL for the fitted latent readout", "Readout uses the labelled reference stream",
        "Ordered horizon batches", "Encoder, conditioned operator and decoder",
        "Reconstruction for gradients and rolled-out signals and observables for validation", "Parameters reached by reconstruction",
        "Fits a latent least-squares readout at prediction"),
    "variational_latent_dynamics": Protocol(
        "dynamics", "dynamics:dynamics_plan", ("latent_transition",), "Paired trajectory windows",
        "Observed RUL for CRPS and consecutive windows for latent regularization", "Masks unobserved RUL",
        "Ordered pairs with censor masks", "Gaussian encoder, projection, transition operator and RUL head",
        "Empirical CRPS, alignment of the later Gaussian mean with its projection, and KL",
        "Encoder, observable projection and RUL head receive the fitting gradients", "Single joint stage"),
}

# Preset assembly selects the procedure using its existing executable profile.
_PRESET_PROTOCOLS = {
    "survival_likelihood": PROTOCOLS["survival_likelihood"],
    "graph": "graph_regression",
    "distillation": "supervised_distillation",
    "bayesian_rul": "weight_posterior_regression",
    "gaussian_rul": "conditional_gaussian_regression",
    "cvae_rul": "variational_reconstruction_transfer",
    "sequential_vae": "sequential_variational",
    "health_indicator": "health_indicator_reconstruction",
    "cnn_autoencoder": "paired_window_reconstruction",
    "pair_encoder": "pair_distance_pretraining",
    "rbm": "contrastive_divergence",
    "siamese": "paired_regression",
    "contrastive_views": "target_distance_contrastive",
    "contrastive_anchor": "anchor_pair_refinement",
    "stochastic_temporal": "diffusion_pretraining",
    "gan": "adversarial_censoring",
    "kidm": "conditioned_dynamics_reconstruction",
    "koopman_vae": "variational_latent_dynamics",
}


protocol_name = Protocol.protocol_name
