"""Supervised CNN regression baseline.

Notes
-----
**cnn_autoencoder**

The cnn_autoencoder preset uses the reconstruction training plan.
Reconstruction pretraining with optional domain loss, encoder transfer and
supervised CNN fitting. Start with ordered floating sensor windows (windows,
time, channels), grouped by trajectory. Train sensor reconstruction with
optional domain classification. Transfer the encoder and fit downstream point
MSE on labelled data.

The default components are model=cnn_baseline, encoder=convolutional,
regressor=convolutional_mlp, pretrainer=cnn_autoencoder, decoder=convolutional.
The configured loss slots are supervised=mse, validation=rmse, pretraining=mse,
domain=bce_logits. Prediction returns a deterministic point vector
(observations,) in dataset RUL units. The named preset and dataset determine
architecture geometry, training options and which component substitutions are
accepted. Inspect the resolved settings with :func:`rulforge.load_config`.

**rbm**

The rbm preset uses the generative training plan. Uses convolutional CD-1 and
transfers filters to a supervised CNN. Application and settings are repository-
specific. Start with ordered floating sensor windows (windows, time, channels),
grouped by trajectory. Pretrain filters by one-step contrastive divergence,
copy them into the CNN, and fit the point predictor by MSE.

The default components are model=cnn_baseline, encoder=convolutional,
regressor=convolutional_mlp, pretrainer=convolutional_rbm. The configured loss
slots are supervised=mse, validation=rmse,
pretraining=rbm_contrastive_divergence. Prediction returns a deterministic
point vector (observations,) in dataset RUL units. The named preset and dataset
determine architecture geometry, training options and which component
substitutions are accepted. Inspect the resolved settings with
:func:`rulforge.load_config`.

**ssl**

The ssl preset uses the relational training plan. The CNN learns pairwise
temporal distances before supervised fitting, with a shared encoder. Start with
ordered floating sensor windows (windows, time, channels), grouped by
trajectory. Pretrain a shared CNN on same-trajectory time differences using
MSE, then fit the RUL head on labelled windows.

The default components are model=cnn_baseline, encoder=convolutional,
regressor=convolutional_mlp, pretrainer=pair_encoder. The configured loss slots
are supervised=mse, validation=rmse, pretraining=mse. Prediction returns a
deterministic point vector (observations,) in dataset RUL units. The named
preset and dataset determine architecture geometry, training options and which
component substitutions are accepted. Inspect the resolved settings with
:func:`rulforge.load_config`.

**vae**

The vae preset uses the supervised training plan. The historical preset name
persists. The active model is direct point regression without a variational
loss. Start with ordered floating sensor windows (windows, time, channels),
grouped by trajectory. Fit the convolutional encoder and point head jointly by
norm-based RMSE.

The default components are model=cnn_baseline, encoder=convolutional,
regressor=convolutional_mlp. The configured loss slots are
supervised=norm_rmse, validation=rmse. Prediction returns a deterministic point
vector (observations,) in dataset RUL units. The named preset and dataset
determine architecture geometry, training options and which component
substitutions are accepted. Inspect the resolved settings with
:func:`rulforge.load_config`.
"""
import torch
import torch.nn as nn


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
        self.encoder = build_encoder(
            selections.get("encoder", "convolutional"), in_channels=in_channels, seq_len=seq_len,
            defaults=("convolutional", dict(num_layers=num_layers, kernel_size=kernel_size,
                                           base_filters=base_filters, latent_dim=latent_dim,
                                           dropout=dropout, norm_outputs=False)))
        if normalize_embeddings:
            self.encoder.norm_outputs = True
        require_output(self.encoder, "vector")
        self.regressor = build_regressor(
            selections.get("regressor", "convolutional_mlp"), input_kind="vector",
            prediction_kind="point_vector", input_dim=self.encoder.output_size,
            defaults=("convolutional_mlp", dict(dropout=dropout)))

    def configure_optimizers(self):
        # The historical optimizer updates only the encoder and regressor.
        """Configure optimizers.

        Returns
        -------
        torch.optim.Optimizer
            Optimizer for the encoder and regressor.
        """
        param_groups = [
            {"params": self.encoder.parameters()},
            {"params": self.regressor.parameters()},
        ]
        if self.optim_type == "adam":
            return torch.optim.Adam(param_groups, lr=self.lr)
        return torch.optim.SGD(
            param_groups, lr=self.lr, momentum=0.9, weight_decay=0.01
        )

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
        if self.fd:
            inputs = self.norm(self.feature_extractor(inputs)).transpose(1, 2)
        elif inputs.dim() == 3 and inputs.shape[1] != self.in_channels:
            inputs = inputs.permute(0, 2, 1)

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
