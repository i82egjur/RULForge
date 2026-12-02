"""Editorial placement and architecture-selection guidance for the Sphinx catalogue."""

# Existing canonical routes that cannot be inferred from the source module or
# a scientific fragment. Keeping these routes also preserves incoming links.
EXISTING_COMPONENT_PATHS = {
    "components/layers/network_contracts": "BaseRULModel EncodedRegressor",
    "components/layers/convolution_attention": "MultiHeadSelfAttention SameConv1d SameConv2d",
    "models/direct_regression/specific_components": "GaussianRUL VariationalAffine WeightPosterior",
    "models/direct_regression/probabilistic/DeepEnsembleRegression": "DeepEnsemble",
    "models/direct_regression/probabilistic/FlipoutRegression": "BayesianLSTMCell LinearFlipout",
    "models/direct_regression/probabilistic/RVE": "MaskedLSTMOutput",
    "models/pseudo_label/StatisticalPseudoLabels": "DistillationRegressor",
    "models/similarity/Similarity": "LSTMAutoencoder SMSAE TrajectorySimilarity predict_health_indicator",
    "models/representation_learning/fine_tuning": "Frozen Joint ParameterSelection Progressive",
    "models/representation_learning/reconstruction/AE": "AutoencoderPretraining",
    "models/representation_learning/generative/SRGAN": "Alternating RULDiscriminator",
    "models/representation_learning/metric_learning/CBHRL": "ReadoutAfterContrastive ScheduledReadout",
    "models/representation_learning/metric_learning/KIDM": "ConditionedOperator LeastSquaresReadout",
    "models/representation_learning/metric_learning/KoopmanVAE": "KoopmanOperator",
}

# Classify exports without a role in the live component registry.
UNREGISTERED_ROLES = {
    "layers": (
        "AutoencoderPretraining BayesianLSTMCell ConditionedOperator DistillationRegressor GaussianRUL "
        "KoopmanOperator LSTMAutoencoder LinearFlipout MaskedLSTMOutput RULDiscriminator SMSAE "
        "VariationalAffine WeightPosterior"
    ),
    "regressors": "LeastSquaresReadout",
    "training": "Alternating Frozen Joint ParameterSelection Progressive ReadoutAfterContrastive ScheduledReadout",
    "inference": "DeepEnsemble SurvivalDistribution TrajectorySimilarity predict_health_indicator",
}

# Functional subtypes where the canonical URL does not describe the role.
SUBTYPES = {
    "AttentionDecoder": "attention",
    "AffineMomentHead": "deterministic",
    "Alternating": "stage_transitions",
    "BayesianHead": "bayesian_weights",
    "CRPSLoss": "probabilistic_regression",
    "CoxLikelihood": "survival",
    "DeepEnsemble": "ensemble_aggregation",
    "DiscreteLikelihood": "survival",
    "EvidentialHead": "evidential",
    "GaussianNet": "gaussian",
    "GaussianProjection": "distribution_parameters",
    "Inception": "convolutional",
    "KoopmanDecoder": "latent_dynamics",
    "LeastSquaresReadout": "deterministic",
    "LinearFlipout": "variational",
    "NLLLoss": "probabilistic_regression",
    "PositiveGaussianHead": "gaussian",
    "ReadoutAfterContrastive": "stage_transitions",
    "ScheduledReadout": "scheduling",
    "Seq2SeqDecoder": "recurrent",
    "SimilarityDecoder": "attention",
    "SquaredErrorLoss": "pointwise_regression",
    "SurvivalHead": "survival",
    "TemporalDisplacementCRPSLoss": "contrastive_and_relational",
    "TrajectorySimilarity": "trajectory_matching",
    "VariationalAffine": "variational",
    "WeibullLikelihood": "survival",
    "WeibullPHHead": "survival",
    "bayesian_gaussian": "variational",
    "evidential_nll": "probabilistic_regression",
    "ewc_penalty": "regularization",
    "gan_censored": "adversarial",
    "graph_smoothness": "regularization",
    "koopman_consistency": "contrastive_and_relational",
    "negative_weight_elbo": "variational",
    "pooling_kl": "regularization",
    "predict_health_indicator": "trajectory_matching",
    "rbm_contrastive_divergence": "contrastive_and_relational",
    "sequential_elbo": "variational",
    "siamese_mae": "contrastive_and_relational",
    "similarity_reconstruction": "reconstruction",
    "supcr_loss": "contrastive_and_relational",
    "BCEWithLogitsLoss": "classification",
    "Frozen": "parameter_selection", "Joint": "parameter_selection",
    "ParameterSelection": "parameter_selection", "Progressive": "parameter_selection",
    "RollingValidationStop": "stopping", "Standard": "optimization",
    "SameConv1d": "convolutional", "SameConv2d": "convolutional",
    "MultiHeadSelfAttention": "attention",
    "ProjectorPipeline": "composition",
    "dropout_inference": "prediction_modes",
    "gaussian_moments": "distribution_summaries", "prediction_interval": "distribution_summaries",
    "variational_mse": "variational",
}
# Selection requirements supplement the existing science on architecture pages.
# The architecture inventory comes from complete_architectures().
ARCHITECTURE_CONSTRAINTS = {
    "CNN": "Fixed fitted window shape. Named selection configures CNN target alignment and its optimizer.",
    "InceptionTime": "Fixed effective window shape and a vector-to-point head.",
    "MVCNN": "Fixed effective window shape across its parallel convolutional views.",
    "LSTM": "A vector readout of known width and a matching point head.",
    "AttentionLSTM": "The decoder needs the encoder's full LSTM state even with a custom projector.",
    "CNLSTM": "The projection and pooling must match the effective window length.",
    "GCUTransformer": "The embedding width must match the attention configuration and windows must fit the positional capacity.",
    "ASTGCNN": "The temporal and flattened graph widths must match the effective window geometry.",
    "DVGTformer": "Both view embedding widths must be divisible by the number of attention heads.",
    "FCSTGNN": "The default expects 50 steps in two patches. Moving graph windows must fit the patch grid.",
    "GRUCM": "The shared graph fit uses fixed window length and sensor count.",
    "HAGCN": "The default expects 50 steps. The fit uses the graph pooling KL penalty.",
    "HierCorrPool": "The default expects 50 steps. The patch grid and temporal pooling widths must agree.",
    "LOGO": "The default expects 50 steps. The fit uses local–global graph smoothness.",
    "RGCNU": "The estimator fits and returns point predictions. The network has an internal dispersion branch.",
    "STAGNN": "The temporal and sensor dimensions must agree with the fixed graph input shape.",
    "STConv": "Convolution and readout geometry must match the effective window length.",
    "STFA": "The default expects 50 steps and uses a 14-sensor prior. Supply an aligned prior for a different sensor layout.",
    "STGNN": "Set the neighbor count to fit the sensor graph. The default uses 10 neighbors before feature-extractor adjustment.",
}

# Source routes remain stable while these groups describe the statistical mechanism.
METHOD_SUBTYPES = {
    "probabilistic": (
        ("conditional_gaussian", "Conditional Gaussian regression",
         "A network predicts the location and scale of a Gaussian for each input.",
         ("HeteroscedasticRegression",)),
        ("stochastic_inference", "Stochastic inference",
         "Prediction repeats a dropout-enabled network to form a distribution over forecasts.",
         ("MCDropoutRegression",)),
        ("ensembles", "Ensembles",
         "Independently fitted members contribute equally weighted conditional forecasts.",
         ("DeepEnsembleRegression",)),
        ("bayesian_weights", "Bayesian weights",
         "A variational weight posterior drives repeated forecasts. The methods differ in posterior "
         "sampling and gradient estimators.",
         ("FlipoutRegression", "LocalReparameterizationRegression", "RadialVariationalRegression")),
        ("latent_variables", "Latent variables",
         "An inferred distribution over latent window features drives empirical RUL draws.",
         ("RVE",)),
    ),
    "generative": (
        ("variational", "Variational",
         "Reconstruction or predictive likelihood is combined with a latent-distribution regularizer.",
         ("CVAE", "RVAE", "SAMSVAE")),
        ("energy_based", "Energy-based",
         "A restricted Boltzmann model fits positive and negative phase statistics.",
         ("RBM",)),
        ("adversarial", "Adversarial",
         "Discriminator training can be coupled to a conditional generator and censored examples.",
         ("SRGAN",)),
    ),
    "metric_learning": (
        ("contrastive_and_metric", "Contrastive and metric",
         "Paired examples structure the latent space using continuous target differences.",
         ("CBHRL", "Siamese")),
        ("temporal_and_structural", "Temporal and structural",
         "Temporal relationships supervise representation learning or refine anchor-trained features.",
         ("SSL", "USL")),
        ("latent_dynamics", "Latent dynamics",
         "Learned operators represent changes in degradation features over time. KoopmanVAE also uses "
         "variational latent inference.",
         ("KIDM", "KoopmanVAE")),
    ),
    "survival": (
        ("continuous_time", "Continuous time",
         "WeibullRUL specifies a parametric survival distribution. CoxPH uses a semi-parametric "
         "proportional hazards model with an estimated baseline.",
         ("CoxPH", "WeibullRUL")),
        ("discrete_time", "Discrete time",
         "DiscreteWeibullRUL uses a parametric time distribution. DeepHit estimates the interval "
         "probability masses directly.",
         ("DeepHit", "DiscreteWeibullRUL")),
    ),
}
