"""Scientific reuse scope independent of source layout and registry aliases."""


# Named protocols describe the capabilities required when transporting a component.
_SUBFAMILIES = {
    "vector or temporal features": (
        "DenseProjection Identity Linear SelfAttentionPooling SequenceProjection TemporalAverage "
        "ProjectorPipeline MultiHeadSelfAttention SameConv1d SameConv2d GatedTransformerEncoder "
        "StackedLSTM GRUEncoder CompactTemporalEncoder DeVolInceptionEncoder inception_time multiview_cnn "
        "recurrent_projection LSTM CNLSTM InceptionTime MVCNN GCUTransformer AttentionLSTM"
    ),
    "recurrent sequence and state": "LastState LastStep AttentionDecoder Seq2SeqDecoder GRUReadout RULRegressor",
    "point regression on window representations": "SigmoidColumnHead linear LeastSquaresReadout EncodedRegressor",
    "diagonal Gaussian latent parameters": (
        "MaskedVariationalLSTM DenseVariationalEncoder GaussianKL "
        "AffineMomentHead variational_mse sampled_kl standard_kl_scale"
    ),
    "latent location with declared scale or diffusion": "ProbabilisticLSTM GaussianProjection",
    "variational Bayesian weights and KL": (
        "FlipoutLSTMEncoder LinearFlipout VariationalAffine BayesianLSTMCell WeightPosterior BayesianHead "
        "bayesian_gaussian negative_weight_elbo"
    ),
    "conditional Gaussian prediction": "GaussianNet PositiveGaussianHead GaussianRUL",
    "independent Gaussian ensemble members": "DeepEnsemble",
    "Gaussian or empirical predictive distributions": (
        "CRPSLoss NLLLoss gaussian_moments prediction_interval empirical_crps gaussian_crps gaussian_nll"
    ),
    "pointwise prediction error": "MAELoss SmoothL1Loss SquaredErrorLoss",
    "classification logits and targets": "BCEWithLogitsLoss",
    "representation transfer with explicit module ownership": "Frozen Joint Progressive ParameterSelection",
    "standard optimizer and validation lifecycle": "Standard RollingValidationStop dropout_inference",
    "reconstruction through a configured bottleneck": "TemporalConvDecoder MLPDecoder AutoencoderPretraining CNN",
    "masked scalar health trajectory": "LSTMAutoencoder SMSAE SimilarityEncoder",
    "survival likelihood or residual-life distribution": (
        "SurvivalHead SurvivalDistribution WeibullPHHead CoxLikelihood DiscreteLikelihood WeibullLikelihood "
        "binary_survival_nll cox_cc_nll cox_ph_nll cox_time_nll discrete_nll piecewise_nll weibull_nll"
    ),
    "declared public component protocol": "BaseDecoder BaseEncoder BaseLoss BaseProjector BaseRULModel BaseRegressor",
    "contrastive or relational embeddings": "ProjectionHead",
    "Koopman observable dynamics": "LatentProjection KoopmanDecoder ConditionedOperator KoopmanOperator",
}
_GLOBAL = {
    "LSTMEncoder": ("DirectRegression", "WeibullRUL"),
    "TemporalConvEncoder": ("DirectRegression", "AE"),
    "PooledConv": ("DirectRegression", "WeibullRUL"),
    "MLPHead": ("DirectRegression", "AE"),
    "Flatten": ("DirectRegression", "WeibullRUL"),
}
_METHOD = {
    "graph construction and objective pairing": (
        "ASTGCNN DVGTformer FCSTGNN GRUCM HAGCN HierCorrPool LOGO RGCNU STAGNN STConv STFA STGNN "
        "graph_smoothness pooling_kl"
    ),
    "Similarity alignment and masked trajectory matching": (
        "SimilarityDecoder TrajectorySimilarity predict_health_indicator similarity_reconstruction"
    ),
    "censored adversarial training": (
        "ConditionalGenerator RULDiscriminator EvidentialHead Alternating gan_censored evidential_nll"
    ),
    "independent SAM recurrent streams and sequential latent ELBO": "SAMBiGRU sequential_elbo",
    "anchored EWC refinement": "ewc_penalty",
    "RBM positive and negative phases": "ConvolutionalRBM rbm_contrastive_divergence",
    "Koopman consistency constraint": "koopman_consistency",
    "supervised contrastive gap and staged readout": "supcr_loss ReadoutAfterContrastive ScheduledReadout",
    "paired RUL differences": "siamese_mae",
    "time-conditioned displacement diffusion": "GaussianRegressionHead TemporalDisplacementCRPSLoss",
    "teacher student distillation": "DistillationRegressor",
    "DeepHit ranking of comparable event-time pairs": "deephit_ranking",
    "packed variational recurrent state": "MaskedLSTMOutput",
}

# These operations consume reusable contracts. Their capabilities still
# constrain which stages can use them.
_GLOBAL_OPERATIONS = {
    "BCEWithLogitsLoss", "DenseProjection", "Frozen", "Identity", "Joint",
    "Linear", "MAELoss", "MultiHeadSelfAttention", "ParameterSelection",
    "Progressive", "ProjectorPipeline", "RollingValidationStop", "SameConv1d",
    "SameConv2d", "SmoothL1Loss", "SquaredErrorLoss", "Standard",
}

_GLOBAL_CAPABILITIES = {
    "LSTMEncoder": "ordered time-major sensor windows and a compatible readout",
    "TemporalConvEncoder": "configured temporal geometry with enough samples for pooling",
    "PooledConv": "ordered time-major windows long enough for the convolution",
    "MLPHead": "representation width matching the configured dense input",
    "Flatten": "tensor with a batch axis and an inferable flattened width",
}
_DECLARATIONS = {name: ("global", _GLOBAL_CAPABILITIES[name]) for name in _GLOBAL}
for scope, groups in (("subfamily", _SUBFAMILIES), ("method", _METHOD)):
    for capability, names in groups.items():
        for name in names.split():
            if name in _DECLARATIONS:
                raise RuntimeError("Duplicate reuse declaration for " + name)
            _DECLARATIONS[name] = ("global" if name in _GLOBAL_OPERATIONS else scope, capability)


def reuse_metadata(implementation):
    """Return canonical reuse metadata for a named component implementation."""
    name = implementation.rsplit(".", 1)[-1] if isinstance(implementation, str) else implementation.__name__
    scope, capability = _DECLARATIONS[name]
    return dict(
        reuse_scope=scope, required_capabilities=(capability,) if capability else (),
        compatible_consumers=_GLOBAL.get(name, ()),
        experimental=name == "CompactTemporalEncoder",
        optional_dependencies=("torchquantum",) if name == "CompactTemporalEncoder" else (),
    )
