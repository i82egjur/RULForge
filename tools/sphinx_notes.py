"""Explanatory notes and small example inputs for the generated Sphinx pages.

Discovery, signatures, stage contracts and preset options come from RULForge.
The notes only add descriptions, citations and example geometry.
"""

# Each group describes its computational mechanism. The short reference keys
# link to the bibliography and denote antecedents where the recipe is local.
ENCODERS = {
    "Dense": {
        "bayesrul_linear": ("Flattens a fixed window and applies a dense projection.", "bayesrul", {"input_shape": (11, 18)}),
    },
    "Recurrent": {
        "catalog_lstm": ("Configurable LSTM and dense stacks with a fallback recurrent width.", "ceruleo", {}),
        "last_state_lstm": ("Returns the final state of a stacked LSTM.", "lstm", {}),
        "stacked_lstm": ("Uses separate LSTM layers with configurable widths, normalization and dropout.", "lstm", {}),
        "bidirectional_lstm": ("Concatenates the terminal hidden states from the forward and backward LSTMs.", "lstm", {}),
        "seq2seq_lstm": ("Preserves the full LSTM sequence and the hidden and cell states for decoder initialization.", "lstm", {"input_size": 4, "num_layers": 2, "num_hiddem": 4}),
        "sam_bigru": ("Computes separate forward and backward GRU sequences in the sensor or label branch.", "gru", {}),
        "bayesian_lstm": ("Unrolls an LSTM with Flipout affine gates and exposes weight KL.", "flipout", {}),
    },
    "Convolutional and convolutional–recurrent": {
        "bayesrul_conv": ("Applies unpadded two-dimensional convolutions over time and sensor axes before projection.", "bayesrul", {"input_shape": (11, 18)}),
        "bayesrul_conv2": ("Uses the alternate fixed-window convolutional geometry from the uncertainty benchmark.", "bayesrul", {"input_shape": (11, 18)}),
        "bayesrul_inception": ("Combines parallel convolution and pooling paths in an Inception-style backbone.", "bayesrul", {"input_shape": (11, 18)}),
        "conv_projected_lstm": ("Convolves and pools the time axis before recurrent and dense projection.", "ceruleo", {}),
        "inception_time": ("Stacks multiscale temporal inception modules with optional bottlenecks and residual connections.", "inception-time", {}),
        "residual_shrinkage_lstm": ("Fuses residual shrinkage convolutional features with a recurrent branch.", "ceruleo", {}),
        "multiview_cnn": ("Flattens features from convolutional views with different temporal kernels.", "ceruleo", {}),
        "multiscale_conv": ("Combines configurable parallel temporal scales before further convolutions and dense projection.", "ceruleo", {}),
        "xcm": ("Fuses a sensor-wise spatial branch and a temporal convolutional branch.", "ceruleo", {}),
        "temporal_conv": ("Reduces the time axis through valid convolutions and projects the final features.", "ceruleo", {}),
        "pooled_conv": ("Projects with a temporal convolution and averages the feature map over time.", None, {}),
        "convolutional": ("Stacks temporal convolutions with alternating padding, then flattens and projects the maps.", None, {"in_channels": 4, "base_filters": 4, "kernel_size": 3, "num_layers": 2, "latent_dim": 4, "seq_len": 8, "dropout": 0.1, "norm_outputs": True}),
    },
    "Attention and Transformer": {
        "gated_transformer": ("Embeds patches and uses gated Transformer blocks for a fixed-geometry vector. The preset combines two branches.", "transformer", {"seq_size": 8, "in_chans": 4, "embed_dim": 8, "head_output": 4, "depth": 1, "num_heads": 2}),
        "ranking_lstm": ("Applies time and feature attention around recurrent layers and returns the sequence and a summary.", "lstm", {"input_dim": 4, "seq_len": 8, "embbedded_dim": 4, "hidden_size2": 4}),
        "similarity_attention": ("Uses stacked attention blocks on padded sensor histories with an optional validity mask.", "transformer", {"input_dim": 4, "hidden_dims": [6, 4], "num_heads": 2}),
    },
    "Variational and stochastic": {
        "masked_variational_lstm": ("Uses a masked bidirectional LSTM and projects its output to Gaussian mean and log variance.", "variational", {"input_dim": 4, "hidden_dim": 6, "latent_dim": 4}),
        "gaussian_lstm": ("Uses recurrent features with optional attention to parameterize a diagonal Gaussian latent.", "variational", {"input_dim": 4, "seq_len": 8, "num_hidden2_lstm": 4, "attention": True}),
        "cvae_features": ("Applies a dense network at each time step and produces Gaussian parameters. Its intermediate features feed the frozen GRU preset.", "variational", {}),
        "corrected_cvae": ("Uses a revised time-distributed dense network whose latent means feed the downstream LSTM.", "variational", {}),
    },
    "Dynamical representations": {
        "koopman_lstm": ("Projects the final LSTM state into observables advanced by a separate dynamics operator.", "koopman", {}),
        "diffusion_lstm": ("Produces latent locations and positive diffusion coefficients for time-gap-scaled displacement.", None, {"input_dim": 4, "seq_len": 8}),
    },
    "Energy-based and bottleneck encoders": {
        "convolutional_rbm": ("Computes a convolutional hidden map and exposes visible and hidden phases for contrastive divergence.", "rbm", {"channels": 4, "filters": 5}),
        "qdr_temporal": ("Pools temporal convolutions into a quantum or classical bottleneck of width equal to the qubit count.", None, {"input_shape": (8, 4), "bottleneck": "mlp"}),
    },
}

REGRESSORS = {
    "Linear and pointwise": {
        "linear": ("Affine projection with an optional activation.", None, {}),
        "health_indicator": ("Shared scalar map applied at each valid time step. The surrounding predictor handles masking and RUL matching.", None, {}),
        "sigmoid_linear": ("Affine scalar readout with a sigmoid output.", None, {}),
    },
    "MLP": {
        "mlp": ("Configurable dense stack. Both selectors use the same class. The vector selector squeezes its final singleton dimension.", None, {"hidden_dims": [6]}),
        "dense_column": ("Configurable dense projection to a point column.", None, {}),
        "recurrent_mlp": ("Two-hidden-layer vector head commonly used after a recurrent encoder.", None, {}),
        "contrastive_mlp": ("Dense regression head fit after paired-view pretraining.", "supcr", {"hidden_dim": 6, "dropout": 0.1}),
        "affine": ("Affine composition on the prediction path with a separate diagonal-Gaussian moment propagation method.", None, {}),
        "koopman_mlp": ("Dense observable-to-RUL readout used in the variational dynamics composition.", "koopman", {}),
        "convolutional_mlp": ("Dense head on a fixed-width convolutional embedding.", None, {}),
        "siamese_mlp": ("Shared dense readout applied to each endpoint by the paired predictor.", None, {}),
    },
    "Recurrent": {
        "gru": ("Reduces a sequence to a GRU hidden state and maps it to point RUL.", "gru", {}),
        "corrected_cvae_lstm": ("Runs a downstream LSTM on latent mean sequences before dense regression.", "lstm", {}),
    },
    "Probabilistic": {
        "positive_gaussian": ("Predicts conditional mean and positive standard deviation.", "bayesrul", {}),
        "gaussian_mlp": ("Predicts Gaussian location and positive scale with dense layers.", "scoring", {"output_dim": 1}),
        "bayesian_mlp": ("Predicts conditional Gaussian moments for a single Flipout draw.", "flipout", {}),
        "gaussian_linear": ("Maps a diffusion encoder's location and scale to Gaussian RUL parameters.", None, {}),
    },
    "Evidential and multitask": {
        "evidential": ("Predicts normal-inverse-gamma parameters. Gamma is the location, nu scales evidence, and alpha and beta parameterize the inverse-gamma variance.", "evidential", {}),
        "rul_failure": ("Predicts RUL and a separate near-term failure probability for the configured horizon.", "ceruleo", {"rul_activation": "elu", "failure_activation": "sigmoid", "glorot_init": True}),
    },
}

DECODERS = {
    "Window and history reconstruction": {
        "recurrent": ("Recurrent attention decoder expanding a latent vector to an entire sensor window.", "lstm", {"latent_dim": 4, "seq_len": 8, "output_dim": 4}),
        "koopman_lstm": ("LSTM window reconstruction from an observable, including rolled-out observables during dynamics validation.", "koopman", {"latent_dim": 4, "seq_len": 8, "output_dim": 4}),
        "convolutional": ("Convolutional reconstruction starting from a dense expansion of the latent vector.", None, {"in_channels": 4, "base_filters": 4, "kernel_size": 3, "num_layers": 2, "latent_dim": 4, "seq_len": 8, "dropout": 0.1}),
        "similarity_attention": ("Attention blocks reconstruct valid steps of a padded history.", "transformer", {"latent_dim": 4, "output_dim": 4, "hidden_dims": [4, 6], "num_heads": 2}),
    },
    "Variational decoding": {
        "gaussian_mlp": ("Dense Gaussian observation model. The SAM reconstruction and RUL branches configure separate output widths.", "variational", {"input_dim": 4, "output_dim": 4}),
        "cvae_mlp": ("Time-distributed dense decoder acting on samples from the original CVAE branches.", "variational", {"latent_dim": 4, "output_dim": 4}),
        "corrected_cvae_mlp": ("Time-distributed dense decoder sized for the revised CVAE branches.", "variational", {"latent_dim": 4, "output_dim": 4}),
    },
    "Conditioned generation and sequence readout": {
        "conditional_generator": ("Decodes noise and conditioned RUL into a synthetic window for adversarial training.", None, {"n_features": 4, "seq_len": 8, "noise_dim": 4}),
        "seq2seq_lstm": ("Attends to the encoder sequence using the decoder state, then returns a point forecast and attention weights.", "attention", {"input_size": 4, "num_layers": 2, "num_hidden": 4, "seq_len": 8, "attention_size": 4}),
    },
}

# These presets supply required factory arguments for catalog encoders. The
# generator resolves them with the public configuration API.
ENCODER_EXAMPLES = {
    "conv_projected_lstm": "CNLSTM", "inception_time": "InceptionTime",
    "residual_shrinkage_lstm": "MSWRLRCN", "multiview_cnn": "MVCNN",
    "multiscale_conv": "MultiScaleConvolutional", "catalog_lstm": "MultiTaskRUL",
    "xcm": "XCM", "temporal_conv": "XiangQiangJianQiao",
}

# Preset adapters which convert the raw encoder output before handing it off.
ADAPTERS = {
    "transformer_vector": "The dual-stream Transformer concatenates branch vectors before its linear head.",
    "logvar_vector": "The masked variational readout samples a vector before its dense head.",
    "sampled_sequence": "The Bayesian recurrent predictor selects the final step per weight draw for its Gaussian head.",
    "normal": "The variational compositions sample vectors for recurrent reconstruction and RUL readouts.",
    "lstm_state": "The sequence and recurrent state feed the seq2seq decoder along with decoder input.",
    "ranking_sequence": "The ordinal composition pools or selects a summary before its point heads.",
    "feature_map": "Contrastive divergence transfers trained filters and hidden biases to a CNN. Its predictor has a separate vector encoder.",
    "feature_logvar_sequence": "The reconstruction path samples Gaussian parameters. Downstream regression calls the encoder's intermediate feature path and supplies a sequence to the GRU.",
    "logvar_sequence": "The reconstruction path samples Gaussian parameters. The downstream LSTM receives the latent mean sequence.",
    "bidirectional_sequence": "SAM combines directional states through prior and posterior networks before Gaussian decoding or RUL regression.",
}

AUXILIARIES = {
    "gaussian_latent_mlp": "Parameterizes SAM's latent prior or posterior with a Gaussian MLP.",
    "koopman_projection": "Maps latent coordinates to observables before dynamics fitting.",
    "koopman_operator": "Advances the observable vector through learned latent dynamics.",
    "conditioned_koopman": "Builds an operator conditioned on the encoded state.",
    "contrastive_projection": "Projects recurrent embeddings for contrastive comparisons.",
    "pair_encoder": "Applies a shared encoder to paired windows and measures latent distance.",
    "discriminator": "Scores observed, censored or generated windows in the adversarial procedure.",
}

HYPERPARAMETER_FORMAT = "Geometry in this example is illustrative. Constructor defaults are shown above."

# Loss calls share the small tensors shown on the objectives page. The source
# docstrings supply formulas and operand dimensions in the API directives.
LOSSES = {
    "mse": ("Reconstruction and point errors", "p, y", {}, None),
    "mae": ("Reconstruction and point errors", "p, y", {}, None),
    "rmse": ("Reconstruction and point errors", "p, y", {}, None),
    "norm_rmse": ("Reconstruction and point errors", "p, y", {}, None),
    "smooth_l1": ("Reconstruction and point errors", "p, y", {}, None),
    "bce_logits": ("Classification and multitask", "p, torch.ones_like(y)", {}, None),
    "rul_failure": ("Classification and multitask", "torch.stack((p, p.sigmoid()), 1), torch.stack((y, (y > 1).float()), 1)", {}, "ceruleo"),
    "gaussian_nll": ("Probabilistic scoring and evidence", "p, s, y", {}, "scoring"),
    "gaussian_crps": ("Probabilistic scoring and evidence", "p, s, y", {}, "scoring"),
    "empirical_crps": ("Probabilistic scoring and evidence", "draws, y", {}, "scoring"),
    "sampled_rmse": ("Probabilistic scoring and evidence", "draws, y", {}, None),
    "rgcnu_mean_std": ("Probabilistic scoring and evidence", "p, y, s.log()", {"mix": 0.5}, None),
    "evidential_nll": ("Probabilistic scoring and evidence", "(p, s, 2 * s, s), y", {}, "evidential"),
    "bayesian_gaussian": ("Variational and Bayesian objectives", "p, s, y, p.sum()", {}, "bayesrul"),
    "negative_weight_elbo": ("Variational and Bayesian objectives", "p.mean(), s.sum()", {"dataset_size": 8}, "lrt"),
    "variational_mse": ("Variational and Bayesian objectives", "p, y, z, torch.zeros_like(z)", {}, "variational"),
    "standard_kl_scale": ("Variational and Bayesian objectives", "z, torch.ones_like(z)", {}, "variational"),
    "sampled_kl": ("Variational and Bayesian objectives", "torch.stack((z, z + 0.5))", {}, "variational"),
    "sequential_elbo": ("Variational and Bayesian objectives",
                        'dict(mu=z[None], std=torch.ones_like(z[None]), mu_q=z[None], '
                        'std_q=torch.ones_like(z[None]), mu_p=z[None], std_p=torch.ones_like(z[None])), z[None]',
                        {}, "variational"),
    "pair_gap": ("Pairing, contrast and time", "p, y", {}, None),
    "siamese_mae": ("Pairing, contrast and time", "p, p + 1, -s, y, y + 1", {}, None),
    "supcr": ("Pairing, contrast and time", "z, z + 0.1, y", {}, "supcr"),
    "temporal_pairwise_crps": ("Pairing, contrast and time",
                              "z[None], (z + 0.5)[None], y", {}, "scoring"),
    "temporal_displacement_crps": ("Pairing, contrast and time",
                                  "z, torch.ones_like(z), torch.tensor([0]), torch.tensor([1]), y[:1]",
                                  {"latent_dim": 2}, "scoring"),
    "sinkhorn": ("Pairing, contrast and time", "z, z + 0.1", {}, "sinkhorn"),
    "proposal_ranking": ("Pairing, contrast and time", "p, y, [[0, 1]]", {}, "sinkhorn"),
    "similarity_reconstruction": ("Structured objectives and penalties",
                                  "z[None], z[None], p.view(1, 2, 1), y[None], None", {}, None),
    "koopman_consistency": ("Structured objectives and penalties", "z, z + 0.1", {}, "koopman"),
    "rbm_contrastive_divergence": ("Structured objectives and penalties", "p.sum(), y.sum()", {}, "rbm"),
    "graph_smoothness": ("Structured objectives and penalties", "z[None], torch.ones(1, 2, 2)", {"gamma": 0.1}, None),
    "kl_div": ("Structured objectives and penalties", "q.log(), q", {}, "variational"),
    "ewc": ("Structured objectives and penalties",
            '[("w", w)], {"w": s}, {"w": y}, 0.5', {}, "ewc"),
    "gan_censored": ("Structured objectives and penalties",
                     "p, y, torch.tensor(3.0), 4.0, z, z + 0.1, z + 0.2", {}, None),
}

LOSS_INPUTS = """import torch
from rulforge.losses import build_loss

p = torch.tensor([0.5, 1.5])
y = torch.tensor([1.0, 2.0])
s = torch.ones_like(p)
z = torch.stack((p, y), dim=1)
draws = torch.stack((p, p + 0.5))
q = z.softmax(dim=-1)
w = torch.nn.Parameter(p.clone())"""

LOSS_MATH = {
    "bce_logits": r"L_i = -[t_i\log \sigma(x_i) + (1-t_i)\log(1-\sigma(x_i))]",
    "rul_failure": r"L=\operatorname{MSE}(\hat y,y)-E[w_e(e\log(p_\epsilon+\epsilon)+(1-e)\log(1-p_\epsilon+\epsilon))]",
    "negative_weight_elbo": r"L=\frac{\overline{\mathrm{NLL}}+\mathrm{KL}(q\|p)/N_{\mathrm{train}}}{n_{\mathrm{input}}}",
    "sampled_rmse": r"L=\frac1S\sum_{s=1}^S\sqrt{\frac1B\sum_{i=1}^B(\hat y_{si}-y_i)^2+\epsilon}",
}

LOSS_NOTES = {
    "bce_logits": "Use same-shaped logits and binary domain labels. Reduction is over all elements. The paired reconstruction protocol can use this term for domain discrimination.",
    "rul_failure": "Each operand is (B, 2). The columns contain RUL and the failure probability or event indicator. The probability is clipped to the epsilon bounds and the binary term is averaged over windows, including both classes.",
    "sampled_rmse": "The implementation computes one RMSE per draw and averages those RMSEs. Use draws shaped (S, B) and observed RUL shaped (B,).",
    "gan_censored": "The censor-aware term takes elapsed times, one scalar censoring endpoint and aligned feature means. The adversarial protocol separately fits observed RUL. This objective is a censoring penalty.",
    "rgcnu_mean_std": "Requires an explicit mix and a log-variance tensor. The active RGCNU preset fits point MSE and exposes a point forecast.",
    "ewc": "The Fisher diagonal and reference have one tensor of the matching shape for each named parameter being penalized. The weight is a runtime operand.",
    "negative_weight_elbo": "Pass scalar mean conditional NLL and scalar weight KL. Supply the positive training-set size and optional input-element count when building the loss.",
    "sinkhorn": "The transport cost uses squared Euclidean distance divided by two and entropy parameter blur squared. The ordinal protocol can use the divergence inside its transport term.",
    "pair_gap": "The anchor refinement and ordinal procedures use time-gap constraints. Pair-distance pretraining can instead fit an ordinary point loss to its relative-time target.",
    "norm_rmse": "The L2 residual norm is divided by the square root of the number of elements.",
}

# Additional stage placements where a criterion is called inside a larger
# plan rather than recorded as a standalone preset slot.
LOSS_PROTOCOLS = {
    "bce_logits": ("paired_window_reconstruction",),
    "pair_gap": ("anchor_pair_refinement", "ordinal_pretraining"),
    "proposal_ranking": ("ordinal_pretraining",),
    "sinkhorn": ("ordinal_pretraining",),
    "temporal_pairwise_crps": ("paired_temporal_pretraining",),
    "temporal_displacement_crps": ("diffusion_pretraining",),
    "gaussian_crps": ("conditional_gaussian_regression", "diffusion_pretraining"),
    "rgcnu_mean_std": (),
    "sampled_rmse": (),
}

# The registered functions return these module classes.
FACTORY_CLASSES = {
    "encoder": {
        "LSTMEncoder": ("last_state_lstm", "bidirectional_lstm", "seq2seq_lstm", "koopman_lstm"),
        "ProbabilisticLSTM": ("gaussian_lstm", "diffusion_lstm"),
        "DenseVariationalEncoder": ("cvae_features", "corrected_cvae"),
        "torch.nn.Sequential": ("catalog_lstm", "conv_projected_lstm", "inception_time", "multiview_cnn", "multiscale_conv", "temporal_conv"),
    },
    "regressor": {
        "torch.nn.Linear": ("linear", "health_indicator"),
        "torch.nn.Sequential": ("dense_column", "recurrent_mlp", "contrastive_mlp", "koopman_mlp", "convolutional_mlp", "siamese_mlp"),
    },
    "decoder": {"torch.nn.Sequential": ("cvae_mlp", "corrected_cvae_mlp")},
}
