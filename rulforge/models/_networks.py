"""Resolve specialized model compositions and graph contracts."""
from types import MappingProxyType

from rulforge.architectures.graph_input import FeatureGraph
from rulforge.architectures.registry import AUXILIARIES, _build, _entry


# Models with a specialized multi-branch, paired, or staged forward contract.
MODELS = {
    "gaussian_rul": ("rulforge.models.bayesrul.GaussianRUL",),
    "CNLSTM": ("rulforge.models.ceruleo.CNLSTM",),
    "InceptionTime": ("rulforge.models.ceruleo.InceptionTime",),
    "MSWRLRCN": ("rulforge.models.ceruleo.MSWRLRCN",),
    "MVCNN": ("rulforge.models.ceruleo.MVCNN",),
    "MultiScaleConvolutional": ("rulforge.models.ceruleo.MultiScaleConvolutional",),
    "MultiTaskRUL": ("rulforge.models.ceruleo.MultiTaskRUL",),
    "XCM": ("rulforge.models.ceruleo.XCM",),
    "XiangQiangJianQiao": ("rulforge.models.ceruleo.XiangQiangJianQiao",),
    "seq2seq": ("rulforge.models.attention.EncoderDecoder",),
    "similarity_autoencoder": ("rulforge.models.similarity.SMSAE",),
    "recurrent_rul": ("rulforge.models.lstm.RecurrentRUL",),
    "gated_transformer": ("rulforge.models.transformer.GCU_Transformer",),
    "bayesian_rul": ("rulforge.architectures.encoders.bayesian_lstm.BayesianRUL",),
    "teacher": ("rulforge.models.pseudo_labels.TeacherModel",),
    "student": ("rulforge.models.pseudo_labels.StudentModel",),
    "ranking_rul": ("rulforge.models.proposal.RankingRUL",),
    "temporal_pooling_rul": ("rulforge.models.temporal.TemporalPoolingRUL",),
    "siamese": ("rulforge.models.siamese.SiameseNetwork",),
    "gan": ("rulforge.models.gan.SRGANRUL",),
    "sequential_vae": ("rulforge.models.sam_svae.SAMSVAE",),
    "nahuel_rvae": ("rulforge.models.rvae_nahuel.NahuelRVAE",),
    "corrected_cvae": ("rulforge.models.cvae_corrected.CorrectedCVAERUL",),
    "cvae_rul": ("rulforge.models.cvae.CVAERUL",),
    "koopman": ("rulforge.models.koopman.KIDM",),
    "cnn_baseline": ("rulforge.models.cnn.CNNRUL",),
    "cnn_autoencoder": ("rulforge.models.cnn_autoencoder.AutoencoderPretraining",),
}

GRAPH_MODELS = MappingProxyType({
    "ASTGCNN": ("rulforge.architectures.graph.astgcnn.ASTGCNN",),
    "DVGTformer": ("rulforge.architectures.graph.dvgtformer.DVGTformer",),
    "FC_STGNN": ("rulforge.architectures.graph.fc_stgnn.FCSTGNN",),
    "GRU_CM": ("rulforge.architectures.graph.gru_cm.GRUCM",),
    "HAGCN": ("rulforge.architectures.graph.hagcn.HAGCN",),
    "HierCorrPool": ("rulforge.architectures.graph.hiercorrpool.HierCorrPool",),
    "LOGO": ("rulforge.architectures.graph.logo.LOGO",),
    "RGCNU": ("rulforge.architectures.graph.rgcnu.RGCNU",),
    "STAGNN": ("rulforge.architectures.graph.stagnn.STAGNN",),
    "STFA": ("rulforge.architectures.graph.stfa.STFA",),
    "STGNN": ("rulforge.architectures.graph.stgnn.STGNN",),
    "ST_Conv": ("rulforge.architectures.graph.st_conv.STConv",),
})
MODELS = MappingProxyType(MODELS)


def build_architecture(name, *, contract, defaults=None, **hyperparameters):
    """Build a specialized composition or an auxiliary neural network."""
    selected, entry = _entry(MODELS if contract in MODELS else AUXILIARIES, name)
    if selected != contract:
        raise ValueError("This methodology requires architecture {!r}, received {!r}".format(contract, selected))
    return _build(entry, selected, name, defaults, hyperparameters)


def build_graph(name, *, contract, config, device, feature_extractor=None, regressor=None,
                scale_regressor=None):
    selected, entry = _entry(GRAPH_MODELS, name)
    if selected != contract:
        raise ValueError("The {} algorithm requires the {} graph contract".format(contract, contract))
    geometry = {"regressor": regressor}
    if selected in ("HierCorrPool", "LOGO", "DVGTformer"):
        geometry["feature_extractor"] = feature_extractor
    if selected == "STFA":
        geometry["device"] = device
    if selected == "RGCNU":
        geometry["scale_regressor"] = scale_regressor
    fixed = ("num_node", "num_nodes", "patch_size", "num_patch", "time_length",
             "encoder_time_out", "num_windows", "adjacency")
    geometry.update({key: value for key, value in config.items() if key in fixed})
    model = _build(entry, selected, name, (selected, config), geometry)
    if feature_extractor is not None and "feature_extractor" not in geometry:
        model = FeatureGraph(model, feature_extractor)
    return model

