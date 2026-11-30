"""Direct recurrent point regression.

Stacked LSTM layers extract window features for a dense point head. The
encoder and head fit observed RUL jointly with MSE and validation uses RMSE.
The estimator restores predictions to the original target units.
"""

from ..._fitting import _FittableModel


from rulforge.models.direct_regression.lstm.recurrent_network import RecurrentRUL


class LSTM(_FittableModel):
    """Stacked LSTM with a point MLP trained directly on observed RUL."""

    _preset = "lstm"

    def __init__(self, *, hidden_dim=None, num_layers=None, evaluation_batch_size=None, weight_decay=None,
                 early_stopping=None, max_grad_norm=None, dense_size1=None, dense_size2=None,
                 dropout=None, exponential_smoothing=None, smoothing_span=None, scheduler_factor=None,
                 scheduler_patience=None, scheduler_min_lr=None, epochs=None, batch_size=None, lr=None,
                 seed=0, device=None, window_size=None, feature_extractor=None, encoder=None,
                 projector="original", regressor=None):
        """Set a uniform width or a sequence of recurrent layer widths."""
        super().__init__(
            epochs=epochs, batch_size=batch_size, lr=lr,
            seed=seed, device=device, window_size=window_size,
            feature_extractor=feature_extractor, encoder=encoder, projector=projector,
            regressor=regressor,
            overrides=dict(
                evaluation_batch_size=evaluation_batch_size,
                weight_decay=weight_decay,
                early_stopping=early_stopping,
                max_grad_norm=max_grad_norm,
                architecture=dict(
                    dense_size1=dense_size1,
                    dense_size2=dense_size2,
                    dropout=dropout,
                ),
                preprocessing=dict(
                    exponential_smoothing=exponential_smoothing,
                    smoothing_span=smoothing_span,
                ),
                scheduler=dict(
                    factor=scheduler_factor,
                    patience=scheduler_patience,
                    min_lr=scheduler_min_lr,
                ),
            ),
        )

        if hidden_dim is None and num_layers is None:
            return
        if encoder is not None:
            raise ValueError("Set recurrent geometry on the supplied encoder")
        architecture = self._config["architecture"]
        widths = (architecture["hidden_size1"], architecture["hidden_size2"])
        if isinstance(hidden_dim, (tuple, list)):
            if num_layers is not None:
                raise ValueError("Layer widths already specify the number of recurrent layers")
            widths = tuple(hidden_dim)
        else:
            count = len(widths) if num_layers is None else num_layers
            if type(count) is not int or count < 1:
                raise ValueError("num_layers must be a positive integer")
            widths = (hidden_dim,) * count if hidden_dim is not None else (widths + (widths[-1],) * count)[:count]
        if not widths or any(type(width) is not int or width < 1 for width in widths):
            raise ValueError("Recurrent widths must be positive integers")
        self._config["architectures"]["encoder"] = {
            "name": "stacked_lstm", "hyperparameters": {"hidden_sizes": widths}}

    _network = RecurrentRUL

    def _initialize_network(self, config, loaders, device, extractor):
        sample, _ = next(iter(loaders.train))
        channels = sample.shape[-1]
        return type(self)._network(input_size=channels,
                                   selections=config["architectures"], feature_extractor=extractor,
                                   **config["architecture"]), {}


