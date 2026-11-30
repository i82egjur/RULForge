"""Conditional variational representation transfer for RUL.

The unlabelled branch trains on reconstruction and Gaussian KL before its
encoder weights transfer to the labelled branch. The frozen labelled encoder
feeds a GRU with intermediate features by default. The latent-mean option
uses an LSTM readout.
"""

from ..._fitting import _FittableModel
from .conditional_network import CVAERUL


class CVAE(_FittableModel):
    """Conditional variational representation transfer with a recurrent point readout."""

    _preset = "cvae"

    def __init__(self, *, evaluation_batch_size=None, weight_decay=None, early_stopping=None, hidden_dim=None,
                 pretrain_epochs=None, pretrain_patience=None, beta=None, latent_dim=None,
                 encoder_hidden_dim=None, feature_dim=None, decoder_dims=None, dropout=None,
                 prediction_input=None, decoder_hidden_dim=None, rul_hidden_dim=None, rul_dense_dim=None,
                 epochs=None, batch_size=None, lr=None, seed=0, device=None, window_size=None,
                 feature_extractor=None, encoder="original", projector="original", regressor="original", decoder="original"):
        if decoder is None:
            raise ValueError("CVAE requires a sensor decoder for variational pretraining")
        super().__init__(
            epochs=epochs, batch_size=batch_size, lr=lr,
            seed=seed, device=device, window_size=window_size,
            feature_extractor=feature_extractor, encoder=encoder, projector=projector,
            regressor=regressor, decoder=decoder,
            overrides=dict(
                evaluation_batch_size=evaluation_batch_size,
                weight_decay=weight_decay,
                early_stopping=early_stopping,
                hidden_dim=hidden_dim,
                pretrain_epochs=pretrain_epochs,
                pretrain_patience=pretrain_patience,
                beta=beta,
                architecture=dict(
                    latent_dim=latent_dim,
                    encoder_hidden_dim=encoder_hidden_dim,
                    feature_dim=feature_dim,
                    decoder_dims=decoder_dims,
                    dropout=dropout,
                    prediction_input=prediction_input,
                    decoder_hidden_dim=decoder_hidden_dim,
                    rul_hidden_dim=rul_hidden_dim,
                    rul_dense_dim=rul_dense_dim,
                ),
            ),
        )

    _network = CVAERUL

    @staticmethod
    def _initialize_network(config, data, device, feature_extractor):
        from rulforge.training.strategies.fine_tuning import FINE_TUNING

        sample = next(iter(data.train[0]))[0]
        selections = config["architectures"]
        arch = dict(config["architecture"])
        if "hidden_dim" in config:
            arch["hidden_dim"] = config["hidden_dim"]
        model = CVAERUL(feature_extractor=feature_extractor,
            selections=selections,
            input_size=sample.shape[-1],
            **arch)
        trainable = (model.prediction_head,)
        frozen = (model.decoder,)
        if model.encoder_u is not model.encoder_l:
            frozen += (model.encoder_u,)
        if config["training"]["freeze_labelled_encoder"]:
            frozen += (model.encoder_l,)
        else:
            trainable = (model.encoder_l,) + trainable
        selection = FINE_TUNING["selected"](trainable, frozen)
        return model, dict(fine_tuning_strategy=selection)

