"""Describe the input and output contracts of the architecture factories."""
from inspect import signature

from .registry import DECODERS, ENCODERS, REGRESSORS, _constructor


# B: batch, T: time, C: channels, D: configured representation width.
_ENCODER_OUTPUTS = {
    "vector": ("vector", "(B, output_size)", None),
    "transformer_vector": ("vector", "(B, head_output)", None),
    "logvar_vector": ("probabilistic vector", "Two (B, latent_dim) tensors", "Diagonal Gaussian mean and log variance"),
    "sampled_sequence": ("probabilistic sequence", "(B, T, hidden_dim) per weight draw",
                         "Flipout Gaussian weight posterior with KL available through kl_loss"),
    "normal": ("probabilistic vector", "Two (B, num_hidden2_lstm) tensors", "Diagonal Gaussian location and positive scale"),
    "diffusion": ("probabilistic vector", "Two (B, num_hidden2_lstm) tensors", "Location and positive diffusion coefficient"),
    "lstm_state": ("recurrent state", "(B, T, D), ((layers, B, D), (layers, B, D))", None),
    "ranking_sequence": ("sequence and vector", "(B, T, D) and (B, D)", None),
    "feature_map": ("feature map", "(B, filters, T')", "RBM phase sampling is separate from the feature map"),
    "feature_logvar_sequence": ("probabilistic sequence", "Two (B, T, latent_dim) tensors",
                                "Diagonal Gaussian mean and log variance. The GRU preset reads intermediate features."),
    "logvar_sequence": ("probabilistic sequence", "Two (B, T, latent_dim) tensors", "Diagonal Gaussian mean and log variance"),
    "bidirectional_sequence": ("sequence", "Two (B, T, hidden_dim) directional streams", None),
    "masked_sequence": ("sequence", "(B, T, hidden_dims[-1])", None),
}
_ENCODER_DETAILS = {
    "qdr_temporal": "Output width equals qubits. The quantum bottleneck requires TorchQuantum. Classical controls share the front end.",
    "bayesrul_linear": "Flattens the configured fixed input window.",
    "bayesrul_conv": "Unpadded kernels require enough time steps and sensor channels.",
    "bayesrul_conv2": "Configured fixed window with a special 10-by-18 architecture path.",
    "bayesrul_inception": "Fixed window with 18 sensors under the default benchmark guard.",
    "conv_projected_lstm": "Kernel and pooling geometry must leave a usable time axis.",
    "inception_time": "Fixed input geometry and stacked Inception blocks.",
    "residual_shrinkage_lstm": "Fixed input geometry for the convolutional and recurrent branches.",
    "multiview_cnn": "The fixed window length and view kernels determine the flattened width.",
    "multiscale_conv": "Temporal kernels must fit the progressively reduced time axis.",
    "catalog_lstm": "Uses the configured recurrent and dense widths or fallback width.",
    "xcm": "Fixed geometry for the spatial and temporal branches. The XCM preset exposes explanations.",
    "temporal_conv": "Valid kernels must fit the progressively reduced time axis.",
    "gated_transformer": "Fixed input length and channels. The preset fuses time and sensor branches.",
    "masked_variational_lstm": "Masks a time step when every channel equals -99.",
    "koopman_lstm": "Projects the last recurrent state to the configured observable width.",
    "pooled_conv": "Global average pooling collapses the convolution time axis.",
    "last_state_lstm": "Uses the final recurrent state of the unmasked input.",
    "bayesian_lstm": "Unrolls across the window. The enclosing predictor aggregates posterior draws.",
    "stacked_lstm": "Uses the final time step of the last LSTM on unmasked input.",
    "bidirectional_lstm": "The forward pass returns a vector. sequence() exposes the recurrent sequence.",
    "gaussian_lstm": "Optional prepared-input return is used by the reconstruction plan.",
    "diffusion_lstm": "Variance of displacement depends on the time gap, supplied by the temporal plan.",
    "seq2seq_lstm": "State and time sequence feed the attention decoder.",
    "ranking_lstm": "Ordinal training uses tuplets. The ranking composition can reuse extracted inputs.",
    "convolutional": "Alternating convolutions constrain usable window length.",
    "convolutional_rbm": "Convolutional hidden map. Contrastive divergence also uses phase statistics.",
    "cvae_features": "Per-time-step dense encoder used in independent labelled and unlabelled branches.",
    "corrected_cvae": "Per-time-step dense encoder used in independent labelled and unlabelled branches.",
    "sam_bigru": "Returns two aligned GRU sequences. The composition selects sensor or label input.",
    "similarity_attention": "Attention uses an optional validity mask for padded histories.",
}

_PREDICTIONS = {
    "point_column": ("point RUL", "(B, 1)", None, None),
    "point_vector": ("point RUL", "(B,)", None, None),
    "normal_column": ("probabilistic RUL", "Two (B, 1) tensors", "Gaussian mean and positive standard deviation", None),
    "normal": ("probabilistic RUL", "Two (B,) tensors", "Gaussian mean and positive standard deviation", None),
    "evidential": ("probabilistic RUL", "Four (B, 1) tensors", "Normal-inverse-gamma gamma, nu, alpha, beta",
                   "The adversarial predictor exposes the point location through its evaluation adapter"),
    "health_sequence": ("health indicator", "(B, T, 1)", None, "Similarity matching maps the trajectory to point RUL"),
    "rul_failure_columns": ("multitask", "(B, 2)", None, "Binary failure-window probabilities"),
}


def _describe(name, path):
    constructor = _constructor(path)
    acronyms = {"cnn", "gru", "lstm", "mlp", "cvae", "rvae", "rbm", "qdr", "xcm", "sam"}
    public_name = " ".join(word.upper() if word in acronyms else word.title() for word in name.split("_"))
    return dict(id=name, name=public_name,
                implementation=constructor.__module__ + "." + constructor.__name__,
                parameters=str(signature(constructor)))


def architecture_catalog():
    """Describe all registered encoders, decoders and regressors."""
    encoders, decoders, regressors = {}, {}, {}
    for name, (path, kind) in ENCODERS.items():
        family, shape, distribution = _ENCODER_OUTPUTS[kind]
        sensor_input = ("Prepared sensor windows (B, T, C) or label sequences (B, T, 1) in the SAM label branch"
                        if name == "sam_bigru" else "Sensor windows (B, T, C)")
        mask = {"masked_variational_lstm": "Implicit mask for all-channel -99 at a time step",
                "similarity_attention": "Optional Boolean validity mask (B, T)"}.get(name)
        encoders[name] = dict(_describe(name, path), sensor_input=sensor_input, input_rank=3,
                              mask=mask, representation=kind, representation_type=family,
                              output=shape, distribution=distribution,
                              limitations=_ENCODER_DETAILS.get(name, "See constructor geometry."))
    for name, entry in DECODERS.items():
        direct = [key for key, (_, kind) in ENCODERS.items() if kind == entry.input_kind]
        adapters = {
            "recurrent": "gaussian_lstm via an explicit sample in the joint reconstruction plan",
            "gaussian_mlp": "SAM latent prior/posterior via sampled vectors",
            "cvae_mlp": "cvae_features via Gaussian reparameterization",
            "corrected_cvae_mlp": "corrected_cvae via Gaussian reparameterization",
            "conditional_generator": "Receives two inputs, noise and conditioning RUL",
        }
        decoders[name] = dict(_describe(name, entry.implementation), input=entry.input_kind,
                              output=entry.output, auxiliary=entry.auxiliaries, stages=entry.stages,
                              compatible_encoders=direct, conditioning_adapter=adapters.get(name),
                              modular=entry.window_reconstruction)
    for name, (path, kind, output_kind) in REGRESSORS.items():
        semantics, shape, distribution, auxiliary = _PREDICTIONS[output_kind]
        inputs = {
            "vector": "(B, input width)", "sequence": "(B, T, input width)",
            "masked_sequence": "(B, T, input width) with validity handled by the caller",
            "diffusion": "Two (B, input width) tensors with location and scale",
        }
        if name == "bayesian_mlp":
            auxiliary = "Flipout weight KL and per-draw prediction. The enclosing predictor aggregates draws."
        if name == "gru":
            auxiliary = "with_representation returns the last GRU representation alongside RUL"
        if name == "affine":
            auxiliary = "distribution_parameters also propagates diagonal Gaussian latent moments"
        if name == "gaussian_mlp":
            shape = "Two (B, output_dim) tensors with output_dim=1 for scalar RUL"
        regressors[name] = dict(_describe(name, path), input=kind, required_dimensions=inputs[kind],
                                prediction_type=semantics, prediction_kind=output_kind,
                                output=shape, distribution=distribution, auxiliary=auxiliary)
    return dict(encoders=encoders, decoders=decoders, regressors=regressors)
