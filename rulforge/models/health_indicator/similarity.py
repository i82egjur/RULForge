"""RUL estimation by matching trajectories of learned health indicators.

Joint fitting minimizes masked reconstruction and health-indicator errors.
Prediction compares the observed health trajectory against fitted reference
histories and combines their candidate RUL estimates.

References
----------
A new supervised multi-head self-attention autoencoder for health indicator
construction and similarity-based machinery RUL prediction (2023).
https://doi.org/10.1016/j.aei.2023.101973
"""

from torch import nn

from .._fitting import _FittableModel
from ..reconstruction.attention_autoencoder import SMSAE, make_hidden_dims, pick_num_heads


class Similarity(_FittableModel):
    """Predict RUL by matching learned health trajectories.

    An optional autoencoder can be a PyTorch module or a factory accepting
    ``input_dim`` and ``feature_extractor`` keyword arguments. Its forward method
    takes ``x``, ``mask=None`` and ``return_context=False``. It returns
    reconstruction and a scalar HI at each time step. In context mode it
    also returns the effective signal and the aligned validity mask. Pass a
    factory when the autoencoder should be initialized at each fit or use
    the estimator's feature extractor.
    """

    _preset = "similarity"

    def __init__(self, *, evaluation_batch_size=None, omega_1=None, omega_2=None, min_dim=None,
                 reduction_factor=None, max_heads=None, dropout=None, alpha=None, delta_T=None, lam=None,
                 gamma=None, top_k=None, epochs=None, batch_size=None, lr=None, seed=0, device=None,
                 window_size=None, feature_extractor=None, autoencoder=None,
                 encoder="original", projector="original", regressor="original", decoder="original"):
        if decoder is None:
            raise ValueError("Similarity requires a sensor decoder for joint health-indicator training")
        if autoencoder is not None and not callable(autoencoder):
            raise TypeError("autoencoder must be a torch module or a factory")
        if isinstance(autoencoder, nn.Module) and feature_extractor is not None:
            raise ValueError("Pass a factory to configure the estimator's feature extractor")
        self.autoencoder = autoencoder
        super().__init__(
            epochs=epochs, batch_size=batch_size, lr=lr,
            seed=seed, device=device, window_size=window_size,
            feature_extractor=feature_extractor, encoder=encoder, projector=projector,
            regressor=regressor, decoder=decoder,
            overrides=dict(
                evaluation_batch_size=evaluation_batch_size,
                omega_1=omega_1,
                omega_2=omega_2,
                architecture=dict(
                    min_dim=min_dim,
                    reduction_factor=reduction_factor,
                    max_heads=max_heads,
                    dropout=dropout,
                ),
                preprocessing=dict(alpha=alpha),
                inference=dict(
                    delta_T=delta_T,
                    lam=lam,
                    gamma=gamma,
                    top_k=top_k,
                ),
            ),
        )
        if autoencoder is not None and self._components:
            raise ValueError("Similarity accepts either a complete autoencoder or individual components")

    _network = SMSAE

    def _initialize_network(self, config, data, device, feature_extractor):
        input_dim = next(iter(data.train))[0].size(2)
        if self.autoencoder is not None:
            model = self.autoencoder
            if not isinstance(model, nn.Module):
                model = model(input_dim=input_dim, feature_extractor=feature_extractor)
            if not isinstance(model, nn.Module):
                raise TypeError("autoencoder factory must return a torch module")
            config["architectures"] = {
                "model": type(model).__module__ + "." + type(model).__qualname__,
            }
            return model, {}

        channels = feature_extractor.output_channels(input_dim) if feature_extractor is not None else input_dim
        arch, selections = config["architecture"], config["architectures"]
        dims = make_hidden_dims(channels, arch["min_dim"], arch["reduction_factor"])
        heads = pick_num_heads(channels, arch["max_heads"])
        model = SMSAE(input_dim=input_dim, feature_extractor=feature_extractor,
                      selections=selections, hidden_dims=dims or [channels],
                      num_heads=heads, dropout=arch["dropout"])
        return model, {}
