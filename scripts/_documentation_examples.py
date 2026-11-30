"""Small, directly executable examples used by the Sphinx catalogue."""

import re


def model_sample(name, variant):
    if variant["methodology"] == "survival":
        options = {"DeepHit": ", bins=4, likelihood_weight=0.5, sigma=0.1"}
        return f'''
import numpy as np
from rulforge.data import SurvivalTarget
from rulforge.models import {name}

rng = np.random.RandomState(4)
X_train = [rng.normal(size=(n, 3)).astype("float32") for n in (8, 6, 9)]
y_train = [
    SurvivalTarget.from_endpoint(asset, np.arange(1, n + 1), endpoint=n, event=event)
    for asset, n, event in (("A", 8, 1), ("B", 6, 0), ("C", 9, 1))
]
model = {name}(epochs=1, batch_size=2, lr=0.003, window_size=3, device="cpu"{options.get(name, "")})
model.fit(X_train, y_train, landmark=3)
X_test = rng.normal(size=(3, 3)).astype("float32")
forecast = model.predict([X_test])
curve = forecast["distribution"].survival([0, 2, 4])
'''
    options = ["batch_size=4", 'device="cpu"']
    options.append("teacher_epochs=1" if name == "StatisticalPseudoLabels" else "epochs=1")
    if name in {"SSL", "CNNAutoencoder", "CVAE", "CBHRL", "USL", "RBM"}:
        options.append("pretrain_epochs=1")
    options += {
        "RVE": ["hidden_dim=8", "readout_hidden_dim=8", "draws=3"],
        "RVAE": ["num_hidden_1_lstm=8", "num_hidden2_lstm=8", "training_draws=3", "draws=3"],
        "KoopmanVAE": ["num_hidden_1_lstm=8", "num_hidden2_lstm=8", "koopman_dim=8", "training_draws=3", "draws=3"],
        "BayesianLSTM": ["hidden_dim=8", "draws=3", "validation_draws=2"],
        "BayesRUL": ["draws=3"],
        "KIDM": ["control_dim=8", "hidden_dim=8", "obsdim=4"],
        "SAMSVAE": ["hidden_dim=8", "latent_dim=3"],
        "SRGAN": ["use_generator=False", "k_neighbors=2"],
        "STFA": ["sensor_adjacency=np.ones((14, 14), dtype='float32').tolist()"],
    }.get(name, [])
    imports = ""
    if name == "Similarity":
        imports = "from rulforge.models.reconstruction import LSTMAutoencoder\n"
        options.append("autoencoder=LSTMAutoencoder(input_dim=C)")
    graph = variant["protocol"] == "graph_regression"
    steps, channels = (50, 14) if graph else (30, 18)
    n = (4, 6) if graph else (8, 10)
    extra = ""
    fit_args = ""
    if variant["accepts_unlabelled"]:
        extra = 'X_unlabelled = [rng.normal(size=(10, T, C)).astype("float32")]\n'
        fit_args = ", unlabelled=X_unlabelled"
    output = ('forecast["distribution"]["samples"].mean(axis=0)' if name in {"RVAE", "RVE", "KoopmanVAE"} else
              'forecast["distribution"]["loc"].mean(axis=0)' if name == "BayesianLSTM" else
              'forecast["distribution"]["mean"]' if name == "SAMSVAE" else 'forecast["y_pred"]')
    return f'''
import numpy as np
from rulforge.models import {name}
{imports}
rng = np.random.RandomState(4)
T, C = {steps}, {channels}
lengths = {n}
X_train = [rng.normal(size=(n, T, C)).astype("float32") for n in lengths]
y_train = [np.arange(n - 1, -1, -1, dtype="float32") for n in lengths]
{extra}X_test = rng.normal(size=(5, T, C)).astype("float32")

model = {name}({", ".join(options)})
model.fit(X_train, y_train{fit_args})
forecast = model.predict(X_test)
rul = {output}
'''


ARCHITECTURE_CALLS = {
    ("projectors", "last_step"): ("", "torch.randn(2, 6, 4)"),
    ("projectors", "last_state"): ("", "(torch.randn(2, 6, 4), (torch.randn(1, 2, 4), torch.randn(1, 2, 4)))"),
    ("projectors", "temporal_average"): ("time_dim=1", "torch.randn(2, 6, 4)"),
    ("projectors", "attention_pooling"): ("4, 3, return_weights=False", "torch.randn(2, 6, 4)"),
    ("projectors", "dense_projection"): ("4, 3, hidden_dims=(6,)", "torch.randn(2, 6, 4)"),
    ("projectors", "gaussian_projection"): ("4, 3", "torch.randn(2, 4)"),
    ("projectors", "sequence_projection"): ("4, (6, 3)", "torch.randn(2, 4)"),
    ("projectors", "contrastive_projection"): ("4, proj_dim=3", "torch.randn(2, 4)"),
    ("projectors", "koopman_projection"): ("4, 3", "torch.randn(2, 4)"),
    ("projectors", "linear"): ("4, 3", "torch.randn(2, 4)"),
    ("projectors", "flatten"): ("", "torch.randn(2, 6, 4)"),
    ("projectors", "identity"): ("", "torch.randn(2, 6, 4)"),
    ("projectors", "pipeline"): ('["attention", "dense"], input_kind="sequence", input_size=4', "torch.randn(2, 6, 4)"),
    ("decoders", "similarity_attention"): ("1, 4, [4], 2", "torch.randn(2, 6, 1)"),
    ("decoders", "gaussian_mlp"): ("3, 4, 8", "torch.randn(2, 3)"),
    ("decoders", "koopman_lstm"): ("3, 6, 4, hidden_dim=8", "torch.randn(2, 3)"),
    ("decoders", "recurrent"): ("3, 6, 4, num_layers_lstm=1, num_hidden_lstm=8", "torch.randn(2, 3)"),
    ("decoders", "seq2seq_lstm"): ("4, 1, 8, 6, 3", "torch.randn(2, 1, 4), torch.randn(2, 6, 8), (torch.zeros(1, 2, 8), torch.zeros(1, 2, 8))"),
    ("decoders", "convolutional"): ("4, 4, 3, 2, 3, 12, 0.0", "torch.randn(2, 3)"),
    ("decoders", "variational_mlp"): ("3, 4", "torch.randn(2, 6, 3)"),
    ("decoders", "conditional_generator"): ("4, 6, noise_dim=3", "torch.randn(2, 3), torch.ones(2, 1)"),
    ("regressors", "survival_head"): ("4, 2", "torch.randn(2, 4)"),
    ("regressors", "gaussian_mlp"): ("4, 1", "torch.randn(2, 4)"),
    ("regressors", "gru"): ("4, hidden_dim=8", "torch.randn(2, 6, 4)"),
    ("regressors", "gaussian_linear"): ("4", "torch.zeros(2, 4), torch.ones(2, 4)"),
    ("regressors", "lstm_readout"): ("latent_dim=4", "torch.randn(2, 6, 4)"),
}


def architecture_sample(kind, key, path):
    module, name = path.rsplit(".", 1)
    default = ("4", "torch.randn(2, 4)")
    constructor, operand = ARCHITECTURE_CALLS.get((kind, key), default)
    return f'''
import torch
from {module} import {name}

component = {name}({constructor}).eval()
with torch.no_grad():
    result = component({operand})
'''


LOSS_CALLS = {
    "bce_logits": "BCEWithLogitsLoss()(p, y)",
    "bayesian_gaussian": "bayesian_gaussian(p, std, y, p.new_tensor(0.1))",
    "binary_survival_nll": "binary_survival_nll(p[:, None], bins, bins + 1, event)",
    "cox_cc_nll": "cox_cc_nll(p, times, observed, np.random.RandomState(0), 1)",
    "cox_ph_nll": "cox_ph_nll(p, times, observed)",
    "cox_time_nll": "cox_time_nll(torch.stack((p, p), 1), times, observed, 2.)",
    "crps": 'CRPSLoss.gaussian_crps(p, std, y)\nensemble_score = CRPSLoss.empirical_crps(torch.stack((p, p + std)), y)',
    "deephit_ranking": "deephit_ranking(log_mass, bins, bins + 1, times, observed, 0.1)",
    "discrete_nll": "discrete_nll(log_mass, bins, bins + 1, event)",
    "evidential_nll": "evidential_nll((p, std, std + 1., std), y)",
    "ewc": 'ewc_penalty([("w", p)], {"w": std}, {"w": y}, 0.1)',
    "gan_censored": "gan_censored(p, y, y.max(), 1., p[:, None], y[:, None], std[:, None])",
    "graph_smoothness": "graph_smoothness(p.reshape(1, 2, 1), torch.ones(1, 2, 2), 1.)",
    "kl_div": "pooling_kl(p.log_softmax(0)[None], y.softmax(0)[None])",
    "koopman_consistency": "koopman_consistency(y[:, None], p[:, None])",
    "mae": "MAELoss()(p, y)",
    "negative_weight_elbo": "negative_weight_elbo((p - y).pow(2).mean(), p.new_tensor(0.1), 2)",
    "nll": "NLLLoss.gaussian_nll(p, std, y)",
    "piecewise_nll": "piecewise_nll(p[:, None], p.new_tensor([0., 3.]), p.new_tensor(times), event)",
    "rbm_contrastive_divergence": "rbm_contrastive_divergence(p.sum(), p.square().sum())",
    "sampled_kl": "sampled_kl(torch.stack((p[:, None], y[:, None])))",
    "sequential_elbo": 'sequential_elbo(dict(mu=h, std=h.abs()+1, mu_q=h, std_q=h.abs()+1, mu_p=h*0, std_p=h*0+1), h.detach())',
    "siamese_mae": "siamese_mae(p, y, p - y, y, p.detach())",
    "similarity_reconstruction": "similarity_reconstruction(h, h.detach(), h, h.detach().squeeze(-1), None)",
    "smooth_l1": "SmoothL1Loss()(p, y)",
    "squared_error": "SquaredErrorLoss(root=True)(p, y)",
    "standard_kl_scale": "standard_kl_scale(p[:, None], std[:, None])",
    "supcr": "supcr_loss(p[:, None], (p + 0.2)[:, None], y)",
    "temporal_displacement_crps": "TemporalDisplacementCRPSLoss(1)(p[:, None], std[:, None], torch.LongTensor([0]), torch.LongTensor([1]), y[1:])",
    "variational_mse": "variational_mse(p, y, p[:, None], std[:, None].log())",
    "weibull_nll": "weibull_nll(std + p.exp(), std, p.new_tensor(times), event)",
}


def loss_sample(key, path):
    module, name = path.rsplit(".", 1)
    call = LOSS_CALLS[key].replace("p.square()", "p.pow(2)")
    optional = {
        "std": "std = torch.ones_like(p)",
        "bins": "bins = np.array([0, 0])",
        "times": "times = np.array([1., 2.])",
        "observed": "observed = np.array([1, 0])",
        "event": "event = torch.tensor([1, 0])",
        "log_mass": "log_mass = torch.stack((p, p * 0), 1).log_softmax(1)",
        "h": "h = p.reshape(2, 1, 1)",
    }
    if key in {"binary_survival_nll", "discrete_nll"}:
        optional["bins"] = "bins = torch.zeros(2, dtype=torch.long)"
    needs_numpy = any(re.search(r"\b" + token + r"\b", call)
                      for token in ("times", "observed"))
    setup = "\n".join(value for key, value in optional.items() if re.search(r"\b" + key + r"\b", call))
    return f'''{("import numpy as np" + chr(10)) if needs_numpy else ""}import torch
from {module} import {name}

p = torch.tensor([0.4, 1.5], requires_grad=True)
y = torch.tensor([0.5, 1.0])
{setup}
score = {call}
score.mean().backward()
'''


def representation_examples(name):
    """Return architecture-only examples for representation learning estimators."""
    replacements = {
        "CVAE": ("from rulforge.architectures.regressors.deterministic.gru import GRUReadout",
                 "regressor=GRUReadout(7, hidden_dim=24)"),
        "RVAE": ("from torch import nn", "regressor=nn.Linear(32, 1)"),
        "RVE": ("from torch import nn", "regressor=nn.Linear(2, 1)"),
        "SAMSVAE": ("from rulforge.architectures.components.distributions import GaussianNet",
                    "regressor=GaussianNet(272, 1, hidden_dim=48)"),
        "CBHRL": ("", 'projector="dense"'),
        "USL": ("from rulforge.architectures.regressors.deterministic.mlp.mlp import MLPHead",
                "regressor=MLPHead(64, (24,), squeeze=True)"),
        "SSL": ("from rulforge.architectures.regressors.deterministic.mlp.mlp import MLPHead",
                "regressor=MLPHead(64, (12,), squeeze=True)"),
        "Siamese": ("from rulforge.architectures.regressors.deterministic.mlp.mlp import MLPHead",
                    "regressor=MLPHead(128, (24,), squeeze=True)"),
        "CNNAutoencoder": ("from rulforge.architectures.decoders.convolutional.cnn import Decoder",
                           "decoder=Decoder(3, 32, 3, 4, 32, 12, dropout=0.1)"),
        "KIDM": ("from rulforge.architectures.decoders.recurrent.attention import AttentionDecoder",
                 "decoder=AttentionDecoder(50, 12, 3, num_layers_lstm=1)"),
        "KoopmanVAE": ("", 'observable_projector="dense"'),
        "SRGAN": ("from rulforge.architectures.decoders.convolutional.conditional import ConditionalGenerator",
                  "decoder=ConditionalGenerator(3, 12, noise_dim=16)"),
        "RBM": ("from rulforge.architectures.regressors.deterministic.mlp.mlp import MLPHead",
                "regressor=MLPHead(64, (12,), squeeze=True)"),
        "Similarity": ("", 'projector="dense"'),
        "StatisticalPseudoLabels": ("from torch import nn", "regressor=nn.Linear(32, 1)"),
    }
    constructor = "from rulforge.models import " + name
    imports, arguments = replacements[name]
    original = f"{constructor}\n\nmodel = {name}()"
    replacement = "\n".join(filter(None, (constructor, imports))) + f"\n\nmodel = {name}({arguments})"
    customized = {
        "RVAE": '''
from torch import nn
from rulforge.architectures.decoders.recurrent.attention import AttentionDecoder
from rulforge.architectures.encoders.recurrent import LSTMEncoder
from rulforge.architectures.projector import GaussianProjection
from rulforge.models import RVAE

# Effective sensor windows have 12 steps and 3 channels.
model = RVAE(
    encoder=LSTMEncoder(3, hidden_dim=8, num_layers=1),
    projector=["last_state", GaussianProjection(8, 4, parameter="scale")],
    regressor=nn.Linear(4, 1),
    decoder=AttentionDecoder(4, 12, 3, num_layers_lstm=1, num_hidden_lstm=8),
)
''',
        "SSL": '''
from rulforge.architectures.encoders.recurrent import LSTMEncoder
from rulforge.architectures.regressors.deterministic.mlp.mlp import MLPHead
from rulforge.models import SSL

model = SSL(
    encoder=LSTMEncoder(3, hidden_dim=8, num_layers=1),
    projector=["attention", "dense"],
    regressor=MLPHead(8, (4,), squeeze=True),
)
''',
        "CVAE": '''
from torch import nn
from rulforge.architectures.decoders.dense.sequence_mlp import MLPDecoder
from rulforge.architectures.projector import GaussianProjection
from rulforge.architectures.regressors.deterministic.gru import GRUReadout
from rulforge.models import CVAE


class SensorEncoder(nn.Linear):
    input_size = 3
    output_size = 8
    output_kind = "sequence"


model = CVAE(
    encoder=SensorEncoder(3, 8),
    projector=GaussianProjection(8, 4, input_kind="sequence"),
    regressor=GRUReadout(8, hidden_dim=5),
    decoder=MLPDecoder(4, 3, hidden_dims=(8,)),
)
''',
    }.get(name)
    examples = [("Example A. Original architecture", original),
                ("Example B. Replace one component", replacement)]
    if customized:
        examples.append(("Example C. Customize the architecture", customized))
    return examples
