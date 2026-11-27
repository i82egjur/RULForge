"""Learning procedures used by the experiment assembler."""
from collections import namedtuple
from functools import partial

from .adversarial import AdversarialTrainer
from .dynamics import dynamics_plan
from .generative import copy_rbm_filters, energy_loss, pair_distance, paired_cnn_plan, reconstruct_pair, transfer_encoder
from .reconstruction import (
    conditional_plan, koopman_plan, recurrent_plan, sequential_plan, similarity_plan, window_reconstruction_plan,
)
from .relational import contrastive_plan, enhanced_plan, legacy_temporal_plan, ranking_plan, siamese_plan, stochastic_temporal_plan
from .supervised import distillation_plan, supervised_plan
from .weight_uncertainty import gaussian_plan


Protocol = namedtuple("Protocol", "trainer plan stages data labels censoring sampling components objectives "
                      "optimized transfer modular_defaults", defaults=(None,))

PROTOCOLS = {
    "supervised": Protocol(
        "supervised", supervised_plan, ("regression",), "Train, validation and test windows",
        "Observed RUL", "Modular uses observed labels only. Presets can filter to complete runs.",
        "Labelled window batches", "Encoder and scalar point or Gaussian readout, or a preset predictor",
        "Configured RUL objective and validation criterion",
        "Predictor or selected downstream parameters", "Single stage", {}),
    "window_reconstruction": Protocol(
        "reconstruction", window_reconstruction_plan, ("reconstruction", "regression"),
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
        "supervised", supervised_plan, ("regression",), "Segments and optional sensor adjacency",
        "Observed RUL", "No censor-aware objective", "Graph batches",
        "Graph methodology with integrated feature extractor and readout", "Point loss with optional graph penalties",
        "Graph predictor and readout", "Single stage"),
    "multitask_supervised": Protocol(
        "supervised", supervised_plan, ("regression",), "Labelled windows and event thresholds",
        "Observed RUL and derived failure-window labels", "No censor-aware objective", "Labelled windows",
        "Shared encoder and RUL/failure readouts", "RUL error and weighted binary error",
        "Encoder and both readouts", "Single stage"),
    "supervised_distillation": Protocol(
        "supervised", distillation_plan, ("teacher", "distillation"), "Labelled windows",
        "Observed RUL and teacher predictions", "Complete-run sampler", "Labelled windows",
        "Teacher and separate student", "Teacher RUL error, then weighted hard and soft errors",
        "Teacher, then newly initialized student", "Teacher supplies predictions, with independent student weights"),
    "variational_readout": Protocol(
        "supervised", supervised_plan, ("regression",), "Labelled windows", "Observed RUL",
        "Complete-run sampler", "Labelled windows with optional sentinel padding",
        "Masked recurrent encoder and sampled latent readout",
        "RUL MSE and latent Gaussian KL", "Encoder and readout", "Single stage"),
    "weight_posterior_regression": Protocol(
        "supervised", supervised_plan, ("regression",), "Labelled windows", "Observed RUL",
        "Complete-run sampler", "Labelled windows and sampled weights", "Flipout encoder and Gaussian head",
        "Gaussian regression and weight KL", "Encoder and head", "Single stage"),
    "conditional_gaussian_regression": Protocol(
        "supervised", gaussian_plan, ("deterministic_pretraining (optional)", "gaussian_regression or member_*"),
        "Labelled windows", "Observed RUL", "No censor-aware objective", "Labelled windows and posterior draws as configured",
        "Gaussian readout with optional dropout, posterior weights or independent ensemble",
        "Optional mean MSE followed by Gaussian NLL or weight ELBO", "Mean-path weights followed by predictive model weights. Ensemble members fit independently.",
        "Optional mean fit retains weights. Ensemble members initialize independently."),
    "joint_variational_reconstruction": Protocol(
        "reconstruction", recurrent_plan, ("joint_reconstruction",), "Observed and optionally censored windows",
        "Observed RUL for regression and sensor targets for reconstruction", "Masks unobserved RUL",
        "Windows, target and censor mask", "Latent Gaussian encoder, decoder and sampled point readout",
        "Empirical CRPS, window reconstruction and sampled KL", "Encoder, decoder and head", "Single joint stage"),
    "variational_reconstruction_transfer": Protocol(
        "reconstruction", conditional_plan, ("reconstruction", "regression"), "Complete and censored engine histories",
        "Unlabelled reconstruction and observed RUL for regression", "Censored windows form the unlabelled training pool",
        "Separate labelled and unlabelled batches", "Independent dense variational branches, decoder and recurrent head",
        "Reconstruction MSE plus KL, then point regression", "Unlabelled encoder and decoder, then selected labelled branch parameters",
        "Copies unlabelled encoder weights into the labelled encoder before regression"),
    "sequential_variational": Protocol(
        "reconstruction", sequential_plan, ("sequential_elbo",), "Labelled and optional unlabelled sequences",
        "Observed RUL on labelled path", "Optional censored auxiliary sequences", "Padded sequence batches",
        "Sensor and label recurrent encoders, latent prior/posterior and Gaussian decoder/readout",
        "Supervised sequential ELBO plus weighted unlabelled ELBO", "Joint model", "Single joint stage"),
    "health_indicator_reconstruction": Protocol(
        "reconstruction", similarity_plan, ("health_indicator",), "Padded histories and degradation references",
        "Health targets generated by preprocessing", "Uses masked histories and estimates RUL by similarity matching",
        "Window sequences and validity masks", "Attention encoder/decoder and health readout",
        "Masked reconstruction and health error", "Encoder, decoder and health readout",
        "Prediction matches learned health trajectories to training references"),
    "paired_window_reconstruction": Protocol(
        "reconstruction", partial(paired_cnn_plan, representation_loss=reconstruct_pair,
                                  transfer=transfer_encoder, name="reconstruction"),
        ("reconstruction", "regression"), "Paired and labelled windows",
        "Window targets and observed downstream RUL", "Sampler uses complete and censored windows for preparation",
        "Pair and domain batches, then labelled windows", "CNN encoder/decoder, optional domain head and CNN readout",
        "Reconstruction with optional domain BCE, then point regression", "Reconstruction model, then predictor",
        "Copies pretrained encoder weights"),
    "pair_distance_pretraining": Protocol(
        "relational", partial(paired_cnn_plan, representation_loss=pair_distance, name="pair_distance"),
        ("pair_distance", "regression"), "Paired and labelled windows",
        "Temporal distance for preparation and observed downstream RUL", "Sampler can use truncated histories for pairs",
        "Window pairs with relative target gap", "Shared CNN encoder and point readout",
        "Pair-distance loss, then point regression", "Encoder, then predictor", "Shares encoder weights"),
    "contrastive_divergence": Protocol(
        "generative", partial(paired_cnn_plan, representation_loss=energy_loss,
                              transfer=copy_rbm_filters, name="contrastive_divergence"),
        ("contrastive_divergence", "regression"), "Paired and labelled windows", "Observed RUL for regression",
        "Preparation uses paired windows", "Window pairs, then labelled windows", "Convolutional RBM and CNN predictor",
        "RBM phase contrast, then point loss", "RBM, then CNN predictor",
        "Copies RBM convolutional filters and hidden biases"),
    "paired_regression": Protocol(
        "relational", siamese_plan, ("paired_regression",), "Labelled windows and paired histories",
        "Point RUL and temporal gap", "Uses censored histories for relative time gaps",
        "Paired examples with labelled regression targets", "Shared convolutional encoder and point head",
        "Siamese MAE with gap penalty", "Shared encoder and head", "Single stage"),
    "target_distance_contrastive": Protocol(
        "relational", contrastive_plan, ("contrastive_views", "regression"),
        "Paired views and labelled windows", "Target distance in contrastive batches and observed downstream RUL",
        "Uses label or temporal pairing as prepared by the sampler", "Same-trajectory view pairs and labelled windows",
        "Recurrent encoder, projection, point head", "SupCR, then point loss",
        "Encoder and projection, then staged readout", "Shares encoder and rebuilds regression head"),
    "anchor_pair_refinement": Protocol(
        "relational", enhanced_plan, ("anchor_regression", "pair_refinement"), "Labelled anchors and paired windows",
        "Point RUL, time gap and anchor targets", "Pair refinement includes truncated histories",
        "Anchor, reference and paired endpoint batches", "Encoder and point head",
        "Point loss, then pair loss with EWC and regression", "Predictor in both stages",
        "Retains weights and estimates Fisher/reference parameters"),
    "paired_temporal_pretraining": Protocol(
        "relational", legacy_temporal_plan, ("temporal_pairs", "regression"), "Trajectory pairs and labelled windows",
        "Temporal gap, then observed RUL", "Temporal gaps can be computed for truncated runs",
        "Paired endpoints and labelled windows", "Sequence-capable encoder and pooling point readout",
        "Temporal pairwise CRPS, then point regression", "Encoder, then selected downstream parameters",
        "Shared encoder is frozen downstream"),
    "diffusion_pretraining": Protocol(
        "relational", stochastic_temporal_plan, ("stochastic_temporal", "probabilistic_readout"),
        "Trajectory pairs and labelled windows", "Temporal gap, then observed RUL",
        "Temporal pairs can use truncated runs", "Same-trajectory temporal indices and labelled windows",
        "Location/diffusion encoder and Gaussian readout", "Temporal displacement CRPS plus scale penalty, then Gaussian loss",
        "Encoder, then scheduled head and encoder optimizers", "Shared encoder"),
    "ordinal_pretraining": Protocol(
        "relational", ranking_plan, ("initial_regression", "ordinal_pretraining", "fine_tuning"),
        "Labelled windows and trajectory tuplets", "Observed RUL and ordering/temporal coordinates",
        "Tuplets include censoring context", "Regression batches, tuplets and transport reference",
        "Ranking encoder, ranking head and point head", "Point loss, ranking and optional transport, then point fine-tuning",
        "Predictor, ranking module, then progressively unfrozen predictor", "Shares encoder"),
    "adversarial_censoring": Protocol(
        "adversarial", AdversarialTrainer._stages, ("adversarial",), "Observed and optionally censored histories",
        "Observed RUL, censoring times and neighbour labels", "Explicit censor-aware objective",
        "Labelled batches and neighbour-matched censored batches", "Discriminator/readout and optional conditional generator",
        "Point/evidential regression, censoring/matching and generator objectives",
        "Discriminator and optional generator alternate", "Single stage"),
    "conditioned_dynamics_reconstruction": Protocol(
        "reconstruction", koopman_plan, ("reconstruction",), "Window sequences over a fixed horizon",
        "Sensor reconstruction targets and observed RUL for the fitted latent readout", "Readout uses the labelled reference stream",
        "Ordered horizon batches", "Encoder, conditioned operator and decoder",
        "Reconstruction for gradients and rolled-out signals and observables for validation", "Parameters reached by reconstruction",
        "Fits a latent least-squares readout at prediction"),
    "variational_latent_dynamics": Protocol(
        "dynamics", dynamics_plan, ("latent_transition",), "Paired trajectory windows",
        "Observed RUL for CRPS and paired future windows for dynamics", "Masks unobserved RUL",
        "Ordered pairs with censor masks", "Gaussian encoder, projection, transition operator and RUL head",
        "Empirical CRPS, transition consistency and KL", "Joint model", "Single joint stage"),
}

# Preset assembly selects the procedure using its existing executable profile.
_PRESET_PROTOCOLS = {
    "graph": "graph_regression",
    "distillation": "supervised_distillation",
    "nahuel_rvae": "variational_readout",
    "bayesian_rul": "weight_posterior_regression",
    "gaussian_rul": "conditional_gaussian_regression",
    "recurrent_autoencoder": "joint_variational_reconstruction",
    "cvae_rul": "variational_reconstruction_transfer",
    "corrected_cvae": "variational_reconstruction_transfer",
    "sequential_vae": "sequential_variational",
    "health_indicator": "health_indicator_reconstruction",
    "cnn_autoencoder": "paired_window_reconstruction",
    "pair_encoder": "pair_distance_pretraining",
    "rbm": "contrastive_divergence",
    "siamese": "paired_regression",
    "contrastive_views": "target_distance_contrastive",
    "contrastive_anchor": "anchor_pair_refinement",
    "legacy_temporal": "paired_temporal_pretraining",
    "stochastic_temporal": "diffusion_pretraining",
    "ranking": "ordinal_pretraining",
    "gan": "adversarial_censoring",
    "koopman": "conditioned_dynamics_reconstruction",
    "koopman_vae": "variational_latent_dynamics",
}


def protocol_name(profile):
    """Return the procedure selected by a resolved training profile."""
    if "protocol" in profile:
        return profile["protocol"]
    if profile.get("objective") == "multitask":
        return "multitask_supervised"
    return _PRESET_PROTOCOLS.get(profile["builder"], "supervised")
