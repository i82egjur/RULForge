"""Describe the input and output contracts of the architecture factories."""
from inspect import signature

from rulforge.components.generic.projectors.pipeline import _NAMED_PROJECTORS

from rulforge.components._registry import (
    DECODERS,
    ENCODERS,
    REGRESSORS,
    _constructor,
    _signature,
    encoder_input_layout,
)


# Architecture and output representation are independent of trainable weight semantics.
_ENCODER_ARCHITECTURES = {
    "convolutional": ("devol_inception", "devol_inception_18", "inception_time",
                      "multiview_cnn", "pooled_conv", "convolutional"),
    "recurrent": ("recurrent_projection", "masked_variational_lstm", "lstm", "projected_state_lstm",
                  "bayesian_lstm", "stacked_lstm", "bidirectional_lstm", "probabilistic_lstm",
                  "diffusion_lstm", "lstm_state", "gru", "sam_bigru"),
    "attention_transformer": ("gated_transformer", "similarity_attention"),
    "energy_based": ("convolutional_rbm",),
    "hybrid": ("qdr_temporal",),
    "dense": ("variational_dense", "feature_sequence_mlp"),
}
_ENCODER_ARCHITECTURE = {name: kind for kind, names in _ENCODER_ARCHITECTURES.items() for name in names}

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
    "feature_map": ("feature map", "(B, filters, T')", "RBM phase sampling is separate from the feature map"),
    "feature_logvar_sequence": ("probabilistic sequence", "Two (B, T, latent_dim) tensors",
                                "Diagonal Gaussian mean and log variance. The GRU preset reads intermediate features."),
    "logvar_sequence": ("probabilistic sequence", "Two (B, T, latent_dim) tensors", "Diagonal Gaussian mean and log variance"),
    "gru_state": ("sequence and hidden state", "(B, T, D) and (layers × directions, B, H)", None),
    "bidirectional_sequence": ("sequence", "Two (B, T, hidden_dim) directional streams", None),
    "masked_sequence": ("sequence", "(B, T, hidden_dims[-1])", None),
}
_ENCODER_DETAILS = {
    "qdr_temporal": "Output width equals qubits. The quantum bottleneck requires TorchQuantum. Classical controls share the front end.",
    "devol_inception": "Fixed temporal window with a configurable sensor count.",
    "devol_inception_18": "Historical selection with the 18-sensor guard enabled.",
    "recurrent_projection": "Uses Keras-compatible recurrent dropout and projection. "
                            "Kernel and pooling geometry must leave a usable time axis.",
    "inception_time": "Fixed input geometry and stacked Inception blocks.",
    "multiview_cnn": "The fixed window length and view kernels determine the flattened width.",
    "gated_transformer": "Fixed input length and channels. The preset fuses time and sensor branches.",
    "masked_variational_lstm": "Masks a time step when every channel equals the configured sentinel.",
    "lstm": "Uses the final output or concatenated directional states, with optional projection.",
    "projected_state_lstm": "Projects the last recurrent state to the configured observable width.",
    "pooled_conv": "Global average pooling collapses the convolution time axis.",
    "bayesian_lstm": "Unrolls across the window. The enclosing predictor aggregates posterior draws.",
    "stacked_lstm": "Uses the final time step of the last LSTM on unmasked input.",
    "bidirectional_lstm": "The forward pass returns a vector. sequence() exposes the recurrent sequence.",
    "probabilistic_lstm": "Optional prepared-input return is used by the reconstruction plan.",
    "diffusion_lstm": "Variance of displacement depends on the time gap, supplied by the temporal plan.",
    "lstm_state": "State and time sequence feed the attention decoder.",
    "convolutional": "Alternating convolutions constrain usable window length.",
    "convolutional_rbm": "Convolutional hidden map. Contrastive divergence also uses phase statistics.",
    "variational_dense": "Per-time-step dense encoder used in independent labelled and unlabelled branches.",
    "sam_bigru": "Returns two aligned GRU sequences. The composition selects sensor or label input.",
    "similarity_attention": "Attention uses an optional validity mask for padded histories.",
}

_PREDICTIONS = {
    "survival_parameters": ("survival RUL", "(B, formulation width)",
                            "Raw Weibull parameters, discrete logits or Cox scores", None),
    "point_column": ("point RUL", "(B, 1)", None, None),
    "point_vector": ("point RUL", "(B,)", None, None),
    "normal_column": ("probabilistic RUL", "Two (B, 1) tensors", "Gaussian mean and positive standard deviation", None),
    "normal": ("probabilistic RUL", "Two (B,) tensors", "Gaussian mean and positive standard deviation", None),
    "evidential": ("probabilistic RUL", "Four (B, 1) tensors", "Normal-inverse-gamma gamma, nu, alpha, beta",
                   "The adversarial predictor exposes the point location through its evaluation adapter"),
    "health_sequence": ("health indicator", "(B, T, 1)", None, "Similarity matching maps the trajectory to point RUL"),
}


class ArchitectureCatalog:
    @staticmethod
    def _describe(name, path):
        constructor = path if callable(path) else _constructor(path)
        acronyms = {"cnn", "gru", "lstm", "mlp", "cvae", "rvae", "rbm", "qdr", "sam"}
        public_name = " ".join(word.upper() if word in acronyms else word.title() for word in name.split("_"))
        description = dict(id=name, name=public_name,
                           implementation=constructor.__module__ + "." + constructor.__name__,
                           parameters=str(signature(path) if callable(path) else _signature(path)), implementation_parameters=str(signature(constructor)))
        return description

    @staticmethod
    def _identify_variants(entries, registry):
        families, selections = {}, {}
        for name, entry in entries.items():
            entry["canonical_id"] = families.setdefault(entry["implementation"], name)
            selection = selections.setdefault(id(registry[name]), name)
            entry["alias_of"] = selection if selection != name else None
        return entries

    @staticmethod
    def architecture_catalog():
        """Describe registered feature, readout and prediction components."""
        encoders, decoders, regressors = {}, {}, {}
        encoder_ids = {id(entry): name for name, entry in reversed(tuple(ENCODERS.items()))}
        for name, (path, kind) in ENCODERS.items():
            family, shape, distribution = _ENCODER_OUTPUTS[kind]
            layout = encoder_input_layout(name)
            if name == "sam_bigru":
                sensor_input = "Prepared sensor windows (B, T, C) or label sequences (B, T, 1) in the SAM label branch"
            else:
                sensor_input = "Sensor windows (B, C, T)" if layout == "channel_first" else "Sensor windows (B, T, C)"
            mask = {"masked_variational_lstm": "All-channel sentinel equality (default -99.0)",
                    "similarity_attention": "Optional Boolean validity mask (B, T)"}.get(name)
            description = ArchitectureCatalog._describe(name, path)
            category = description["implementation"].split(".")[3]
            encoders[name] = dict(description, category=category, sensor_input=sensor_input, input_rank=3,
                                  architecture=_ENCODER_ARCHITECTURE.get(name),
                                  weights="bayesian" if kind == "sampled_sequence" else "deterministic",
                                  mask=mask, input_layout=layout, representation=kind, representation_type=family,
                                  output=shape, distribution=distribution,
                                  limitations=_ENCODER_DETAILS.get(encoder_ids[id(ENCODERS[name])],
                                                                   "See constructor geometry."))
        for name, (path, required, output, auxiliary, stages, *reconstruction) in DECODERS.items():
            direct = [key for key, (_, kind) in ENCODERS.items() if kind == required]
            adapters = {
                "recurrent": "probabilistic_lstm via an explicit sample in the joint reconstruction plan",
                "gaussian_mlp": "SAM latent prior/posterior via sampled vectors",
                "variational_mlp": "cvae_features via Gaussian reparameterization",
                "one_hidden_sequence_mlp": "corrected_cvae via Gaussian reparameterization",
                "variational_mlp": "feature_sequence_mlp via Gaussian reparameterization",
                "one_hidden_sequence_mlp": "latent_sequence_mlp via Gaussian reparameterization",
                "conditional_generator": "Receives two inputs, noise and conditioning RUL",
            }
            decoders[name] = dict(ArchitectureCatalog._describe(name, path), input=required,
                                  output=output, auxiliary=auxiliary, stages=stages,
                                  compatible_encoders=direct, conditioning_adapter=adapters.get(name),
                                  modular=bool(reconstruction))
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
            regressors[name] = dict(ArchitectureCatalog._describe(name, path), input=kind, required_dimensions=inputs[kind],
                                    prediction_type=semantics, prediction_kind=output_kind,
                                    output=shape, distribution=distribution, auxiliary=auxiliary)
        return dict(encoders=ArchitectureCatalog._identify_variants(encoders, ENCODERS),
                    decoders=ArchitectureCatalog._identify_variants(decoders, DECODERS),
                    regressors=ArchitectureCatalog._identify_variants(regressors, REGRESSORS),
                    projectors=ArchitectureCatalog._identify_variants(
                        {name: ArchitectureCatalog._describe(name, entry[0]) for name, entry in _NAMED_PROJECTORS.items()}, _NAMED_PROJECTORS))


architecture_catalog = ArchitectureCatalog.architecture_catalog
