"""Convolutional autoencoder used for paired pretraining."""

from ..._fitting import _FittableModel


from rulforge.models.direct_regression.cnn.cnn_network import CNNRUL

from rulforge.models.direct_regression.cnn.cnn_network import _initialize_paired_cnn


class CNNAutoencoder(_FittableModel):
    """Learn CNN features by reconstructing windows, then regress on observed RUL."""

    _preset = "cnn_autoencoder"

    def __init__(self, *, evaluation_batch_size=None, num_layers=None, base_filters=None, latent_dim=None,
                 dropout=None, kernel_size=None, weight_decay=None, early_stopping=None,
                 pretrain_epochs=None, pretrain_lr=None, pretrain_weight_decay=None, max_grad_norm=None,
                 domain_tradeoff=None, scheduler_factor=None, scheduler_patience=None,
                 scheduler_min_lr=None, epochs=None, batch_size=None, lr=None, seed=0, device=None,
                 window_size=None, feature_extractor=None, encoder="original", projector="original",
                 regressor="original", decoder="original"):
        if decoder is None:
            raise ValueError("CNNAutoencoder requires a sensor decoder for reconstruction pretraining")
        super().__init__(
            epochs=epochs, batch_size=batch_size, lr=lr,
            seed=seed, device=device, window_size=window_size,
            feature_extractor=feature_extractor, encoder=encoder, projector=projector,
            regressor=regressor, decoder=decoder,
            overrides=dict(
                evaluation_batch_size=evaluation_batch_size,
                num_layers=num_layers,
                base_filters=base_filters,
                latent_dim=latent_dim,
                dropout=dropout,
                kernel_size=kernel_size,
                weight_decay=weight_decay,
                early_stopping=early_stopping,
                pretrain_epochs=pretrain_epochs,
                pretrain_lr=pretrain_lr,
                pretrain_weight_decay=pretrain_weight_decay,
                max_grad_norm=max_grad_norm,
                domain_tradeoff=domain_tradeoff,
                scheduler=dict(
                    factor=scheduler_factor,
                    patience=scheduler_patience,
                    min_lr=scheduler_min_lr,
                ),
            ),
        )

    _network = CNNRUL
    _initialize_network = staticmethod(_initialize_paired_cnn)

from .cnn_autoencoder_network import AutoencoderPretraining
