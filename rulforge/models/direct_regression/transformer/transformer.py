"""Gated temporal transformer and its RUL readout.

Notes
-----
**transformer**

The transformer preset uses the supervised training plan. A gated
temporal/channel transformer provides the vector for a point readout. Exact
paper configuration is unresolved. Start with ordered floating sensor windows
(windows, time, channels), grouped by trajectory. Fit the gated encoder and
point prediction head jointly by MSE.

The default components are model=gated_transformer, regressor=linear,
encoder=gated_transformer. The configured loss slots are supervised=mse,
validation=rmse. Prediction returns a deterministic point vector
(observations,) in dataset RUL units. The named preset and dataset determine
architecture geometry, training options and which component substitutions are
accepted. Inspect the resolved settings with :func:`rulforge.model_catalog`.
"""

from ..._fitting import _FittableModel


from rulforge.models.direct_regression.transformer.transformer_network import GCU_Transformer


class GCUTransformer(_FittableModel):
    """Transformer with gated sensor and time streams."""

    _preset = "transformer"

    def __init__(self, *, evaluation_batch_size=None, early_stopping=None, weight_decay=None, patch_size=None,
                 embed_dim=None, depth=None, num_heads=None, head_hidden=None, head_output=None,
                 dropout=None, max_positions=None, gating_kernel=None, exponential_smoothing=None,
                 smoothing_span=None, scheduler_step_size=None, scheduler_gamma=None, epochs=None,
                 batch_size=None, lr=None, seed=0, device=None, window_size=None, feature_extractor=None,
                 encoder=None, projector="original", regressor=None):
        super().__init__(
            epochs=epochs, batch_size=batch_size, lr=lr,
            seed=seed, device=device, window_size=window_size,
            feature_extractor=feature_extractor, encoder=encoder, projector=projector,
            regressor=regressor,
            overrides=dict(
                evaluation_batch_size=evaluation_batch_size,
                early_stopping=early_stopping,
                weight_decay=weight_decay,
                architecture=dict(
                    embed_dim=embed_dim,
                    depth=depth,
                    num_heads=num_heads,
                    head_hidden=head_hidden,
                    head_output=head_output,
                    dropout=dropout,
                    max_positions=max_positions,
                    gating_kernel=gating_kernel,
                ),
                preprocessing=dict(
                    exponential_smoothing=exponential_smoothing,
                    smoothing_span=smoothing_span,
                ),
                scheduler=dict(
                    step_size=scheduler_step_size,
                    gamma=scheduler_gamma,
                ),
            ),
        )

    _network = GCU_Transformer

    def _initialize_network(self, config, loaders, device, extractor):
        sample, _ = next(iter(loaders.train))
        length, channels = sample.shape[1:]
        return type(self)._network(seq_size=length, in_chans=channels,
                                   selections=config["architectures"], feature_extractor=extractor,
                                   **config["architecture"]), {}

