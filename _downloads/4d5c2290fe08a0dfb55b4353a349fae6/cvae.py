"""Conditional variational representation transfer for RUL.

The unlabelled branch trains on reconstruction and Gaussian KL before its
encoder weights transfer to the labelled branch. The frozen labelled encoder
feeds a GRU with intermediate features by default. The latent-mean option
uses an LSTM readout.
"""

from rulforge.methods._fitting import _FittableModel
from rulforge.components.representation_learning.fine_tuning import Frozen, ParameterSelection
from rulforge.components.representation_learning.generative.conditional_network import CVAERUL
from .._conditional_plan import conditional_plan


class CVAE(_FittableModel):
    """Conditional variational representation transfer with a recurrent point readout."""

    _stages = staticmethod(conditional_plan)

    _preset = "cvae"

    def __init__(self, *, evaluation_batch_size=None, weight_decay=None, early_stopping=None, hidden_dim=None,
                 pretrain_epochs=None, pretrain_patience=None, beta=None, latent_dim=None,
                 encoder_hidden_dim=None, feature_dim=None, decoder_dims=None, dropout=None,
                 prediction_input=None, decoder_hidden_dim=None, rul_hidden_dim=None, rul_dense_dim=None,
                 epochs=None, batch_size=None, learning_rate=None, lr=None, seed=0, device=None, window_size=None,
                 feature_extractor=None, encoder="original", projector="original", regressor="original",
                 decoder="original", fine_tuning=None):
        if fine_tuning is not None and fine_tuning not in ("joint", "frozen") and not callable(fine_tuning):
            raise ValueError("CVAE fine_tuning must be 'joint', 'frozen' or callable")
        self._fine_tuning = fine_tuning
        if decoder is None:
            raise ValueError("CVAE requires a sensor decoder for variational pretraining")
        super().__init__(
            epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, lr=lr,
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

    def _initialize_network(self, config, data, device, feature_extractor):
        sample = next(iter(data.train[0]))[0]
        selections = config["architectures"]
        arch = dict(config["architecture"])
        if "hidden_dim" in config:
            arch["hidden_dim"] = config["hidden_dim"]
        model = CVAERUL(feature_extractor=feature_extractor,
            selections=selections,
            input_size=sample.shape[-1],
            **arch)
        freeze = self._fine_tuning == "frozen" or isinstance(self._fine_tuning, Frozen)
        if self._fine_tuning is None:
            freeze = config["training"]["freeze_labelled_encoder"]
        config["training"] = dict(config["training"], freeze_labelled_encoder=freeze)

        tuning = self._fine_tuning
        if tuning == "frozen" or (isinstance(tuning, Frozen) and tuning.encoder is None):
            tuning = Frozen(model.encoder_l, model.prediction_head)
        if tuning is None or tuning == "joint":
            trainable = (model.prediction_head,) if freeze else (model.encoder_l, model.prediction_head)
            tuning = ParameterSelection(trainable, (model.encoder_l,) if freeze else ())
        return model, dict(fine_tuning_strategy=tuning)
