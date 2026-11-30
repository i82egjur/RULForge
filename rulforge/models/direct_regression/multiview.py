"""Compose multiview convolution with a dense RUL readout.

Source revision 1ad630c0cfcbe23f7dd184e5abbefe8e0a0cb1fc.
See reports/ceruleo_integration.md and third_party/licenses/CeRULEo-MIT.txt.
"""
from rulforge.models._fitting import _FittableModel

from collections.abc import Mapping

from rulforge.architectures.encoders.convolutional.multiview import multiview_width
from rulforge.architectures.registry import build_encoder, build_regressor, require_output, selection_name
from rulforge.configs.model_configuration import load_config
from rulforge.models.encoder_readout import _with_encoder_readout

from ._composition import _compose, _selection


from rulforge.models.direct_regression._composition import _initialize_catalog_regressor


class MVCNN(_FittableModel):
    """Fuse convolutional views before fitting a dense RUL readout."""

    _preset = "MVCNN"

    def __init__(self, *, evaluation_batch_size=None, early_stopping=None, dropout=None, normalize_rul=None,
                 step=None, epochs=None, batch_size=None, lr=None, seed=0, device=None, window_size=None,
                 feature_extractor=None, encoder=None, projector="original", regressor=None):
        super().__init__(
            epochs=epochs, batch_size=batch_size, lr=lr,
            seed=seed, device=device, window_size=window_size,
            feature_extractor=feature_extractor, encoder=encoder, projector=projector,
            regressor=regressor,
            overrides=dict(
                evaluation_batch_size=evaluation_batch_size,
                early_stopping=early_stopping,
                architecture=dict(dropout=dropout),
                preprocessing=dict(normalize_rul=normalize_rul, step=step),
            ),
        )


    def _initialize_network(self, config, loaders, device, extractor):
        return _initialize_catalog_regressor(config, loaders, device, extractor,
                                        network=type(self)._network, preset={})

    @staticmethod
    def multiview_conv_regressor(input_shape, *, feature_extractor=None, encoder=None, regressor=None,
                                 projector="original", **architecture):
        """Build CeRULEo's multiview CNN with an element-preserving input reshape.

        Parameters
        ----------
        input_shape : tuple of int
            Effective (time, channels) shape. The time dimension determines the
            number of filters in each view and the height of the final kernel.
        dropout : float, optional
            Drop probability after each 100-unit dense layer.
        **architecture : dict
            Keyword overrides for the encoder preset.
        encoder, regressor : str, mapping, torch.nn.Module or None, optional
            Registry selections or compatible modules. None loads the preset.
        feature_extractor : torch.nn.Module or None, optional
            Shared transform from raw windows to the configured input shape.

        Returns
        -------
        torch.nn.Module
            Network returning linear point RULs of shape (batch, 1).

        Notes
        -----
        The original reshape changes the number of elements for time lengths
        above one. This implementation preserves its transpose and uses a
        singleton input filter axis. The convolutional branch geometry is retained.

        References
        ----------
        Li, Ding and Sun (2018), as cited by CeRULEo.
        https://doi.org/10.1016/j.ress.2017.11.021
        """
        input_shape = tuple(input_shape)
        config = load_config("MVCNN")
        options = dict(config["architecture"], **architecture)
        dropout = options.pop("dropout")
        encoder, encoder_defaults = _selection(config, "encoder", encoder, **options)
        regressor, readout_defaults = _selection(config, "regressor", regressor, dropout=dropout)
        projection = ()
        if (projector == "original" and isinstance(encoder, (str, Mapping)) and selection_name(encoder) == encoder_defaults[0]
                and isinstance(regressor, (str, Mapping)) and selection_name(regressor) == readout_defaults[0]):
            # The published preset initializes the full dense stack before the views.
            # Split its last layer off to preserve the embedding and checkpoint layout.
            options = encoder.get("hyperparameters", {}) if isinstance(encoder, Mapping) else {}
            kernels = options.get("view_kernels", encoder_defaults[1]["view_kernels"])
            readout = build_regressor(regressor, defaults=readout_defaults,
                                      input_dim=multiview_width(input_shape, kernels),
                                      prediction_kind="point_column")
            *projection, regressor = list(readout.children())
        encoder = build_encoder(encoder, defaults=encoder_defaults, input_shape=input_shape,
                                **({"projection": projection} if projection else {}))
        encoder = _with_encoder_readout(encoder, projector)
        require_output(encoder, "vector")
        regressor = build_regressor(regressor, defaults=readout_defaults, input_dim=encoder.output_size,
                                    input_kind="vector", prediction_kind="point_column")
        return _compose(encoder, regressor, feature_extractor)


multiview_conv_regressor = MVCNN.multiview_conv_regressor

MVCNN._network = staticmethod(multiview_conv_regressor)
