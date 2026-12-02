"""Replacement examples exercised by the fit-and-predict composition harness."""

# Case C checks all replacements together. It does not establish that each
# module can replace its counterpart in the default architecture independently.
REPLACEMENT_EXAMPLES = {
    ("AE", "cnn_autoencoder"): ("B", {"Decoder": "TemporalConvDecoder"}),
    ("CBHRL", "default"): ("B", {"Projector": "dense"}),
    ("CVAE", "default"): ("B", {"Regressor": "GRUReadout"}),
    ("KIDM", "default"): ("B", {"Decoder": "AttentionDecoder"}),
    ("KoopmanVAE", "default"): ("B", {"Observable Projector": "dense"}),
    ("RBM", "default"): ("B", {"Regressor": "MLPHead"}),
    ("RVAE", "default"): ("B", {"Regressor": "torch.nn.Linear"}),
    ("RVE", "default"): ("B", {"Regressor": "torch.nn.Linear"}),
    ("SAMSVAE", "default"): ("B", {"Regressor": "GaussianNet"}),
    ("SRGAN", "default"): ("B", {"Decoder": "ConditionalGenerator with use_generator=True"}),
    ("SSL", "default"): ("B", {"Regressor": "MLPHead"}),
    ("Siamese", "default"): ("B", {"Regressor": "MLPHead"}),
    ("Similarity", "default"): ("B", {"Projector": "dense"}),
    ("StatisticalPseudoLabels", "default"): ("B", {"Regressor": "torch.nn.Linear"}),
    ("USL", "default"): ("B", {"Regressor": "MLPHead"}),
}

# These authored examples fit and forecast using an alternate encoder.
for method in (
    "DeepEnsembleRegression", "HeteroscedasticRegression", "LocalReparameterizationRegression",
    "MCDropoutRegression", "RadialVariationalRegression",
):
    REPLACEMENT_EXAMPLES[method, "default"] = ("Custom composition", {"Encoder": "devol_inception"})
REPLACEMENT_EXAMPLES["FlipoutRegression", "convolutional"] = ("Custom composition", {"Encoder": "devol_inception"})

for method in ("CoxPH", "DeepHit", "DiscreteWeibullRUL", "WeibullRUL"):
    REPLACEMENT_EXAMPLES[method, "default"] = ("Custom composition", {"Encoder": "pooled_conv"})
