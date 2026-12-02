"""Shared CNN pretraining and regression setup for paired-window recipes."""

from rulforge.components.direct_regression.architectures.convolutional.cnn import CNN
from rulforge.methods._fitting import _FittableModel

from ._paired_cnn import _initialize_paired_cnn


class _PairedCNNMethod(_FittableModel):
    """Fit a method-specific preparation network and a supervised CNN readout."""

    _network = CNN

    def __init__(self, *, evaluation_batch_size=None, num_layers=None, base_filters=None, latent_dim=None,
                 dropout=None, kernel_size=None, weight_decay=None, early_stopping=None,
                 pretrain_epochs=None, pretrain_lr=None, pretrain_weight_decay=None, max_grad_norm=None,
                 scheduler_factor=None, scheduler_patience=None, scheduler_min_lr=None, epochs=None,
                 batch_size=None, learning_rate=None, lr=None, seed=0, device=None, window_size=None, feature_extractor=None,
                 encoder=None, projector="original", regressor=None, fine_tuning=None):
        if fine_tuning is not None and not callable(fine_tuning):
            raise TypeError("fine_tuning must select trainable parameters")
        self._fine_tuning = fine_tuning
        super().__init__(
            epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, lr=lr, seed=seed, device=device, window_size=window_size,
            feature_extractor=feature_extractor, encoder=encoder, projector=projector, regressor=regressor,
            overrides=dict(
                evaluation_batch_size=evaluation_batch_size, num_layers=num_layers, base_filters=base_filters,
                latent_dim=latent_dim, dropout=dropout, kernel_size=kernel_size, weight_decay=weight_decay,
                early_stopping=early_stopping, pretrain_epochs=pretrain_epochs, pretrain_lr=pretrain_lr,
                pretrain_weight_decay=pretrain_weight_decay, max_grad_norm=max_grad_norm,
                scheduler=dict(factor=scheduler_factor, patience=scheduler_patience, min_lr=scheduler_min_lr),
            ),
        )


    def _initialize_network(self, config, loaders, device, extractor):
        model, options = _initialize_paired_cnn(config, loaders, device, extractor)
        if self._fine_tuning is not None:
            options["fine_tuning_strategy"] = self._fine_tuning
        return model, options
