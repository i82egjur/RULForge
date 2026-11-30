import torch
import torch.nn as nn
from ...encoder_readout import _select_projector, _with_encoder_readout
from rulforge.architectures.registry import build_encoder, build_regressor, require_output


class CNNRUL(nn.Module):
    """Predict point RUL with a convolutional sensor encoder and dense readout.

    Parameters
    ----------
    in_channels : int
        Number of input channels.
    seq_len : int
        Number of time steps expected per sequence.
    num_layers : int
        Number of stacked layers or blocks.
    kernel_size : int
        Width of the temporal kernel in samples at the layer input.
    base_filters : int
        Width of the convolutional channel dimension.
    latent_dim : int
        Number of latent coordinates.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.0``.
    optim_type : str
        Name of the optimizer used by the direct CNN configuration. Default is
        ``'adam'``.
    lr : float
        Positive learning rate used by configure_optimizers. Default is
        ``0.001``.
    encoder : str
        Legacy string option for the direct CNN encoder. Default is ``'cnn'``.
    feature_extractor : torch.nn.Module or None
        Optional transform from raw floating windows (batch, time, channels) to
        feature windows (batch, patches, feature_channels). Default is
        ``None``.
    selections : mapping or None
        Architecture specifications keyed by component role. Default is
        ``None``.
    normalize_embeddings : bool
        Mean-center and standardize the convolutional embedding through layer
        normalization. Default is ``False``.
    """
    def __init__(
        self,
        in_channels,
        seq_len,
        num_layers,
        kernel_size,
        base_filters,
        latent_dim,
        dropout=0.0,
        optim_type="adam",
        lr=0.001,
        encoder="cnn",
        feature_extractor=None,
        selections=None,
        normalize_embeddings=False,
        *, projector="original",
    ):
        """See the class documentation for initialization parameters."""
        super().__init__()

        self.feature_extractor = feature_extractor
        if feature_extractor is not None:
            in_channels = feature_extractor.output_channels(in_channels)
        self.fd = feature_extractor is not None
        self.norm = nn.LayerNorm(in_channels)
        self.in_channels = in_channels
        if self.fd:
            seq_len = feature_extractor.output_length(seq_len)
        self.seq_len = seq_len
        self.num_layers = num_layers
        self.kernel_size = kernel_size
        self.base_filters = base_filters
        self.latent_dim = latent_dim
        self.dropout = dropout
        self.optim_type = optim_type
        self.lr = lr
        self.encoder_type = encoder

        selections = selections or {}
        if "cnn" not in self.encoder_type:
            raise ValueError("Unknown encoder type: " + self.encoder_type)
        encoder_selection = selections.get("encoder", "convolutional")
        self.encoder = build_encoder(
            encoder_selection, in_channels=in_channels, seq_len=seq_len,
            defaults=("convolutional", dict(num_layers=num_layers, kernel_size=kernel_size,
                                           base_filters=base_filters, latent_dim=latent_dim,
                                           dropout=dropout, norm_outputs=normalize_embeddings)))
        self.encoder = _with_encoder_readout(self.encoder, _select_projector(selections, projector))
        require_output(self.encoder, "vector")
        self.regressor = build_regressor(
            selections.get("regressor", "convolutional_mlp"), input_kind="vector",
            prediction_kind="point_vector", input_dim=self.encoder.output_size,
            defaults=("convolutional_mlp", dict(hidden_dims=(self.encoder.output_size // 2,), dropout=dropout)))

    def configure_optimizers(self):
        # The historical optimizer updates only the encoder and regressor.
        """Configure optimizers.

        Returns
        -------
        torch.optim.Optimizer
            Optimizer for the encoder and regressor.
        """
        from rulforge.training.strategies.optimization.standard import cnn_optimizer

        return cnn_optimizer(self)

    def forward(self, inputs):
        """Predict point RUL from a convolutional window embedding.

        Parameters
        ----------
        inputs : torch.Tensor
            Floating sensor windows of shape (batch, time, channels). An attached
            extractor transforms raw time and sensor axes before encoding.

        Returns
        -------
        torch.Tensor
            Normalized point RUL of shape (batch,).
        """
        return self.predict_with_representation(inputs)[0]

    def predict_with_representation(self, inputs):
        """Return the forecast and the representation used for prediction.

        Parameters
        ----------
        inputs : torch.Tensor
            Time-major floating windows (batch, time, channels). Without feature
            extraction, channel-first input (batch, channels, time) is also
            accepted.

        Returns
        -------
        tuple of torch.Tensor
            Point RUL (batch,) and CNN state (batch, latent_dim).
        """
        channel_first = getattr(self.encoder, "input_layout", "time_major") == "channel_first"
        if self.fd:
            inputs = self.norm(self.feature_extractor(inputs))
            if channel_first:
                inputs = inputs.transpose(1, 2)
        elif channel_first and inputs.shape[1] != self.in_channels:
            inputs = inputs.transpose(1, 2)

        latent_code = self.encoder(inputs)
        prediction = self.regressor(latent_code)
        return prediction, latent_code

    @staticmethod
    def align_targets(predictions, labels):
        """Align a singleton output dimension without broadcasting.

        Parameters
        ----------
        predictions : torch.Tensor
            Predicted values aligned with the targets.
        labels : array-like
            One temporal coordinate per observation, in a consistent time or RUL
            unit.

        Returns
        -------
        torch.Tensor
            Target reshaped to match the prediction and cast to its device and
            dtype.
        """
        labels = labels.to(device=predictions.device, dtype=predictions.dtype)
        if predictions.dim() == 2 and predictions.size(1) == 1 and labels.dim() == 1:
            labels = labels.unsqueeze(-1)
        elif predictions.dim() == 1 and labels.dim() == 2 and labels.size(1) == 1:
            labels = labels.squeeze(-1)
        if predictions.size() != labels.size():
            raise ValueError(
                "Incompatible RUL prediction and target shapes: {} and {}".format(
                    tuple(predictions.size()), tuple(labels.size())
                )
            )
        return labels


def _initialize_paired_cnn(config, data, device, feature_extractor):
    from rulforge.models.contrastive.ssl.pair_encoder import PairEncoder
    from rulforge.models.reconstruction.cnn_autoencoder.cnn_autoencoder_network import AutoencoderPretraining

    if config["encoder"] != "cnn":
        raise ValueError("Paired CNN pretraining requires the configured CNN encoder")
    _, supervised = data.train
    sample = next(iter(supervised))[0]
    length, channels = sample.shape[1:]
    selections = config["architectures"]
    architecture = dict(in_channels=channels, seq_len=length, feature_extractor=feature_extractor,
                        **{key: config[key] for key in ("num_layers", "kernel_size", "base_filters",
                                                        "latent_dim", "dropout")})
    procedure = config["training"]["builder"]
    model = CNNRUL(selections=selections,
        normalize_embeddings=procedure != "rbm",
        **architecture).to(device)
    options = {}
    if procedure == "rbm":
        representation = build_encoder(
            selections["pretrainer"], channels=model.in_channels, feature_extractor=feature_extractor,
            defaults=("convolutional_rbm", dict(filters=config["base_filters"]))).to(device)
        require_output(representation, "feature_map")
        from rulforge.learning.plans.energy_pretraining import rbm_transfer_parameters
        rbm_transfer_parameters(model, representation)
    elif procedure == "pair_encoder":
        representation = PairEncoder(encoder=model.encoder,
            feature_extractor=feature_extractor,
            channels=model.in_channels)
    else:
        shared = isinstance(selections["encoder"], nn.Module)
        representation = AutoencoderPretraining(selections=selections,
            domain_tradeoff=config["domain_tradeoff"],
            reconstruction_encoder=model.encoder if shared else None,
            **architecture)
        if isinstance(selections.get("decoder"), nn.Module):
            from rulforge.training.strategies.fine_tuning.parameter_selection import ParameterSelection

            options["fine_tuning_strategy"] = ParameterSelection(tuple(model.children()))
            model.reconstruction_decoder = representation.decoder
        if config["domain_tradeoff"] > 0 and representation.domain_disc is None:
            raise ValueError("Positive domain tradeoff requires a domain discriminator")
    return model, dict(options, pretraining_components=representation)
