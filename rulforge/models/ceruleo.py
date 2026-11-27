"""Published RUL methods adapted from the CeRULEo Keras catalog.

Source revision 1ad630c0cfcbe23f7dd184e5abbefe8e0a0cb1fc.
See reports/ceruleo_integration.md and third_party/licenses/CeRULEo-MIT.txt.
"""
from collections.abc import Mapping

import torch

from rulforge.architectures.compositions import EncodedRegressor
from rulforge.architectures.encoders.temporal_convolution import multiview_width
from rulforge.architectures.registry import build_encoder, build_regressor, require_output, selection_name
from rulforge.configs import load_config


def _selection(config, role, selection, **overrides):
    preset = config["architectures"][role]
    name = selection_name(preset)
    options = dict(preset.get("hyperparameters", {}), **overrides) if isinstance(preset, Mapping) else overrides
    return (name if selection is None else selection), (name, options)


def _components(method, input_shape, encoder, regressor, architecture, prediction_kind="point_column"):
    config = load_config(method)
    encoder, defaults = _selection(config, "encoder", encoder, **dict(config["architecture"], **architecture))
    encoder = build_encoder(encoder, defaults=defaults, input_shape=input_shape)
    require_output(encoder, "vector")
    regressor, defaults = _selection(config, "regressor", regressor)
    regressor = build_regressor(regressor, input_kind="vector", prediction_kind=prediction_kind,
                                defaults=defaults, input_dim=encoder.output_size)
    return encoder, regressor


def _compose(encoder, regressor, feature_extractor):
    return EncodedRegressor(encoder, regressor, feature_extractor,
                            encoder_name="encoder", regressor_name="regressor")


def CNLSTM(input_shape, *, feature_extractor=None, encoder=None, regressor=None, **architecture):
    """Construct CeRULEo's convolutional memory network.

    Parameters
    ----------
    input_shape : tuple of int
        Effective (time, channels) shape. Twofold VALID pooling requires at
        least 2 ** n_conv_layers time steps.
    n_conv_layers : int, optional
        Number of kernel-two convolution and pooling stages.
    initial_convolutional_size : int, optional
        First stage width. Each successive stage doubles the width.
    layers_recurrent : sequence of int, optional
        LSTM widths. The final LSTM returns its final state.
    hidden_size : tuple of int, optional
        Projected (time, features) shape supplied to the LSTM stack.
    dense_layer_size : int, optional
        Width of the final hidden layer.
    dropout : float, optional
        Elementwise dropout after projection, recurrence and final hidden layer.
    **architecture : dict
        Keyword overrides for the encoder preset.
    encoder, regressor : str, mapping, torch.nn.Module or None, optional
        Registry selections or compatible modules. None loads the preset.
    feature_extractor : torch.nn.Module or None, optional
        Shared transform from raw windows to the configured input shape.

    Returns
    -------
    torch.nn.Module
        Network returning nonnegative RUL columns of shape (batch, 1).

    References
    ----------
    Jayasinghe et al. (2019). https://doi.org/10.1109/ICIT.2019.8754956
    """
    components = _components("CNLSTM", input_shape, encoder, regressor, architecture)
    return _compose(*components, feature_extractor)


def InceptionTime(input_shape, *, feature_extractor=None, encoder=None, regressor=None, **architecture):
    """Build the CeRULEo InceptionTime regressor with one scalar ReLU head.

    Parameters
    ----------
    input_shape : tuple of int
        Effective (time, channels) shape.
    nb_filters : int, optional
        Width of each temporal and pooled branch.
    use_residual, use_bottleneck : bool, optional
        Enable projected shortcuts every three modules and pointwise reduction
        when more than one input channel is present.
    depth : int, optional
        Total number of inception modules.
    kernel_size, inception_number : int, optional
        Largest kernel and number of temporal branches. Each successive
        kernel is halved with integer division.
    bottleneck_size : int, optional
        Number of channels after pointwise reduction.
    **architecture : dict
        Keyword overrides for the encoder preset.
    encoder, regressor : str, mapping, torch.nn.Module or None, optional
        Registry selections or compatible modules. None loads the preset.
    feature_extractor : torch.nn.Module or None, optional
        Shared transform from raw windows to the configured input shape.

    Returns
    -------
    torch.nn.Module
        Network mapping (batch, time, channels) to (batch, 1).

    References
    ----------
    Ismail Fawaz et al. (2020). https://doi.org/10.1007/s10618-020-00710-y
    """
    components = _components("InceptionTime", input_shape, encoder, regressor, architecture)
    return _compose(*components, feature_extractor)


def MSWRLRCN(input_shape, *, feature_extractor=None, encoder=None, regressor=None, **architecture):
    """Construct CeRULEo's multiscale residual shrinkage recurrent model.

    Parameters
    ----------
    input_shape : tuple of int
        Effective (time, channels) shape, with at least four time steps.
    **architecture : dict
        Keyword overrides for the encoder preset.
    encoder, regressor : str, mapping, torch.nn.Module or None, optional
        Registry selections or compatible modules. None loads the preset.
    feature_extractor : torch.nn.Module or None, optional
        Shared transform from raw windows to the configured input shape.

    Returns
    -------
    torch.nn.Module
        Network returning one nonnegative RUL column per window. The fused
        recurrent sequence is (batch, channels + 40, 1).

    References
    ----------
    Chen, Zhang and Zhang (2021). https://doi.org/10.1016/j.conengprac.2021.104969
    """
    components = _components("MSWRLRCN", input_shape, encoder, regressor, architecture)
    return _compose(*components, feature_extractor)


def MVCNN(input_shape, *, feature_extractor=None, encoder=None, regressor=None, **architecture):
    """Build CeRULEo's multiview CNN with an element-preserving input reshape.

    Parameters
    ----------
    input_shape : tuple of int
        Effective (time, channels) shape. The time dimension determines the
        number of filters in each view and the height of the final kernel.
    window : int, optional
        CeRULEo compatibility argument. The source replaces it with the input
        time dimension before constructing its layers.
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
    options.pop("window", None)  # The source overwrites this historical option.
    dropout = options.pop("dropout")
    encoder, encoder_defaults = _selection(config, "encoder", encoder, **options)
    regressor, readout_defaults = _selection(config, "regressor", regressor, dropout=dropout)
    projection = ()
    if (isinstance(encoder, (str, Mapping)) and selection_name(encoder) == encoder_defaults[0]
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
    require_output(encoder, "vector")
    regressor = build_regressor(regressor, defaults=readout_defaults, input_dim=encoder.output_size,
                                input_kind="vector", prediction_kind="point_column")
    return _compose(encoder, regressor, feature_extractor)


def MultiScaleConvolutional(input_shape, *, feature_extractor=None, encoder=None, regressor=None, **architecture):
    """Construct CeRULEo's multiscale deep convolutional regressor.

    Parameters
    ----------
    input_shape : tuple of int
        Effective (time, channels) shape.
    n_msblocks : int, optional
        Number of blocks that sum the activated outputs of parallel kernels.
    scales : sequence of int, optional
        Temporal kernel lengths in each block.
    n_hidden : int, optional
        Number of filters in each scale.
    l2 : float, optional
        Kernel-only sum-of-squares coefficient for the 64-unit dense layer.
    dropout : float, optional
        Dropout probability after batch normalization and tanh.
    activation : str, optional
        Activation used in the temporal convolutions.
    **architecture : dict
        Keyword overrides for the encoder preset.
    encoder, regressor : str, mapping, torch.nn.Module or None, optional
        Registry selections or compatible modules. None loads the preset.
    feature_extractor : torch.nn.Module or None, optional
        Shared transform from raw windows to the configured input shape.

    Returns
    -------
    torch.nn.Module
        Network returning ReLU RUL columns of shape (batch, 1).
        The dense readout receives the flattened (time, channels, 1) map.

    References
    ----------
    Li, Zhao, Zhang and Zio (2020). https://doi.org/10.1016/j.asoc.2020.106113
    """
    components = _components("MultiScaleConvolutional", input_shape, encoder, regressor, architecture)
    return _compose(*components, feature_extractor)


def MultiTaskRUL(input_shape, *, feature_extractor=None, encoder=None, regressor=None, **architecture):
    """Construct the CeRULEo joint RUL and failure event predictor.

    Parameters
    ----------
    input_shape : tuple of int
        Effective (time, channels) shape.
    layers_lstm : sequence of int, optional
        For two or more entries, each width gives one sequence layer and
        the last width also sizes the final-state layer. For fewer entries
        the source uses just a final-state layer of width 15.
    layers_dense : sequence of int, optional
        Optional shared affine layers with ELU activations.
    recurrent_dropout : float, optional
        Hidden-state dropout probability in every LSTM. Masks are gate-wise
        and locked across time within one forward pass.
    **architecture : dict
        Keyword overrides for the encoder preset.
    encoder, regressor : str, mapping, torch.nn.Module or None, optional
        Registry selections or compatible modules. None loads the preset.
    feature_extractor : torch.nn.Module or None, optional
        Shared transform from raw windows to the configured input shape.

    Returns
    -------
    torch.nn.Module
        Network returning (batch, 2) with ELU RUL and sigmoid probability of
        a failure within the configured RUL threshold.

    References
    ----------
    Aggarwal et al. (2018). https://arxiv.org/abs/1812.07142
    """
    components = _components("MultiTaskRUL", input_shape, encoder, regressor, architecture,
                             prediction_kind="rul_failure_columns")
    return _compose(*components, feature_extractor)


class XCM(EncodedRegressor):
    """Compose CeRULEo's explainable two-branch RUL convolutional network.

    Parameters
    ----------
    input_shape : tuple of int
        Effective (time, channels) shape. The spatial branch uses temporal
        kernels spanning the effective time dimension.
    n_filters : int, optional
        Width of both branches, the fusion convolution and dense hidden layer.
    filter_window : int, optional
        Temporal kernel length in the joint and fusion convolutions.
    **architecture : dict
        Keyword overrides for the encoder preset.
    encoder, regressor : str, mapping, torch.nn.Module or None, optional
        Registry selections or compatible modules. None loads the preset.
    feature_extractor : torch.nn.Module or None, optional
        Shared transform from raw windows to the configured input shape.

    Notes
    -----
    The output has shape (batch, 1). Use ``explain(window)`` for the two
    gradient-based activation maps.

    References
    ----------
    Fauvel et al. (2021). https://doi.org/10.3390/math9233137
    """

    def __init__(self, input_shape, *, feature_extractor=None, encoder=None, regressor=None, **architecture):
        encoder, regressor = _components("XCM", input_shape, encoder, regressor, architecture)
        if not all(callable(getattr(encoder, name, None))
                   for name in ("branch_features", "combine_features")):
            raise TypeError("XCM requires an encoder exposing branch_features and combine_features")
        super().__init__(encoder, regressor, feature_extractor,
                         encoder_name="encoder", regressor_name="regressor")

    def explain(self, window):
        """Compute the original signed XCM activation maps for one window.

        Parameters
        ----------
        window : torch.Tensor
            One window shaped (time, sensors) on the model's device. If an
            extractor is present, the window uses its raw input geometry.

        Returns
        -------
        tuple of torch.Tensor
            Feature-wise map (effective time, effective sensors) and joint
            temporal map (effective time,), computed in inference mode.
        """
        if window.dim() != 2:
            raise ValueError("XCM explain expects one (time, sensors) window")
        modes = [(module, module.training) for module in self.modules()]
        try:
            self.eval()
            with torch.enable_grad():
                spatial, temporal = self.encoder.branch_features(
                    self.prepare_input(window.unsqueeze(0)))
                spatial = spatial.detach().requires_grad_()
                temporal = temporal.detach().requires_grad_()
                predicted = self.regressor(self.encoder.combine_features(spatial, temporal))
                spatial_grad, temporal_grad = torch.autograd.grad(predicted.sum(), (spatial, temporal))
                spatial_weights = spatial_grad[0].reshape(spatial.size(1), -1).mean(dim=1)
                temporal_weights = temporal_grad[0].mean(dim=1)
                return ((spatial[0] * spatial_weights[:, None, None]).sum(dim=0).detach(),
                        (temporal[0] * temporal_weights[:, None]).sum(dim=0).detach())
        finally:
            for module, training in modes:
                module.training = training


def XiangQiangJianQiao(input_shape, *, feature_extractor=None, encoder=None, regressor=None, **architecture):
    """Construct CeRULEo's temporal CNN after Li, Ding and Sun.

    Parameters
    ----------
    input_shape : tuple of int
        Effective (time, channels) shape.
    convolutional_layers : sequence of tuple of int, optional
        Pairs (filters, temporal kernel length) for SAME convolutions.
        A final SAME kernel of length three reduces the output to one map.
    dropout : float, optional
        Drop probability after flattening the final map.
    dense_dimension : int, optional
        Width of the final hidden layer.
    convolutional_activation : str, optional
        Activation for each convolution and the hidden dense layer.
    **architecture : dict
        Keyword overrides for the encoder preset.
    encoder, regressor : str, mapping, torch.nn.Module or None, optional
        Registry selections or compatible modules. None loads the preset.
    feature_extractor : torch.nn.Module or None, optional
        Shared transform from raw windows to the configured input shape.

    Returns
    -------
    torch.nn.Module
        Network mapping (batch, time, channels) to (batch, 1) RUL columns.

    References
    ----------
    Li, Ding and Sun (2018). https://doi.org/10.1016/j.ress.2017.11.021
    """
    components = _components("XiangQiangJianQiao", input_shape, encoder, regressor, architecture)
    return _compose(*components, feature_extractor)
