"""Fit a labelled LSTM anchor and refine it with temporal pairs and EWC."""
from rulforge.methods._fitting import _FittableModel


from rulforge.components.direct_regression.architectures.recurrent.lstm import LSTM
from ._relational_plan import enhanced_plan


class USL(_FittableModel):
    """Fit a labelled LSTM anchor and refine it with temporal pairs and EWC."""

    _validation_loader_index = 0
    _stages = staticmethod(enhanced_plan)

    _preset = "contrastive-enhanced"

    def __init__(self, *, evaluation_batch_size=None, h1=None, h2=None, d1=None, d2=None, dropout=None,
                 pretrain_epochs=None, alpha_A=None, target_ratio=None, beta_huber=None,
                 pretrain_patience=None, early_stopping=None, regression_lr=None, alpha_E=None,
                 max_grad_norm=None, ewc_clip=None, epochs=None, batch_size=None, learning_rate=None, lr=None, seed=0,
                 device=None, window_size=None, feature_extractor=None, encoder="original",
                 projector="original", regressor="original"):
        super().__init__(
            epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, lr=lr,
            seed=seed, device=device, window_size=window_size,
            feature_extractor=feature_extractor, encoder=encoder, projector=projector,
            regressor=regressor,
            overrides=dict(
                evaluation_batch_size=evaluation_batch_size,
                h1=h1,
                h2=h2,
                d1=d1,
                d2=d2,
                dropout=dropout,
                pretrain_epochs=pretrain_epochs,
                alpha_A=alpha_A,
                target_ratio=target_ratio,
                beta_huber=beta_huber,
                pretrain_patience=pretrain_patience,
                early_stopping=early_stopping,
                regression_lr=regression_lr,
                alpha_E=alpha_E,
                max_grad_norm=max_grad_norm,
                ewc_clip=ewc_clip,
            ),
        )

    _network = LSTM

    @staticmethod
    def _initialize_network(config, data, device, feature_extractor):
        channels = next(iter(data.train[0]))[0].shape[-1]
        dimensions = dict(hidden_size1=config["h1"], hidden_size2=config["h2"], dense_size1=config["d1"],
                          dense_size2=config["d2"], dropout=config["dropout"])
        model = LSTM(input_size=channels,
            feature_extractor=feature_extractor,
            selections=config["architectures"],
            **dimensions)
        return model, {}
