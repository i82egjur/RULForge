"""Fit a labelled LSTM anchor and refine it with temporal pairs and EWC."""
from rulforge.configs.model_configuration import resolve_option
from rulforge.methods._fitting import _FittableModel


from rulforge.components.direct_regression.architectures.recurrent.lstm import LSTM
from ._relational_plan import enhanced_plan


class USL(_FittableModel):
    """Fit a labelled LSTM anchor and refine it with temporal pairs and EWC.

    Parameters
    ----------
    evaluation_batch_size : int or None
        Batch size for scoring or prediction.
    first_lstm_hidden_dim : int or None
        Hidden width of the first recurrent encoder layer.
    h1 : int or None
        Compatibility alias for ``first_lstm_hidden_dim``.
    second_lstm_hidden_dim : int or None
        Hidden width of the second recurrent encoder layer.
    h2 : int or None
        Compatibility alias for ``second_lstm_hidden_dim``.
    first_dense_dim : int or None
        Width of the first dense encoder layer.
    d1 : int or None
        Compatibility alias for ``first_dense_dim``.
    second_dense_dim : int or None
        Width of the second dense encoder layer.
    d2 : int or None
        Compatibility alias for ``second_dense_dim``.
    dropout : float or None
        Dropout probability in the default network.
    pretrain_epochs : int or None
        Maximum number of epochs in the representation or initialization
        stage.
    anchor_weight : float or None
        Weight on the anchor term added to the USL pair objective.
    alpha_A : float or None
        Compatibility alias for ``anchor_weight``.
    target_ratio : float or None
        Desired ratio of EWC penalty to the pair and anchor objective when
        adapting the EWC coefficient.
    beta_huber : float or None
        Transition point between quadratic and linear regions of the smooth
        L1 loss.
    pretrain_patience : int or None
        Number of epochs without validation improvement before stopping
        pretraining.
    early_stopping : int or None
        Patience for validation-driven early stopping, measured in epochs.
    regression_lr : float or None
        Learning rate for the downstream supervised regression stage.
    alpha_E : float or None
        Historical configuration value retained for compatibility. The
        current USL training plan computes its EWC coefficient adaptively.
    max_grad_norm : float or None
        Maximum gradient norm used for gradient clipping.
    ewc_clip : sequence of float or None
        Lower and upper bounds on the adaptive elastic weight consolidation
        coefficient.
    epochs : int or None
        Maximum number of supervised training epochs.
    batch_size : int or None
        Maximum number of observations in a training mini-batch.
    learning_rate : float or None
        Learning rate for the primary training stage.
    lr : float or None, optional
        Historical spelling of learning_rate for existing callers.
    seed : int
        Random seed for initialization and fitting.
    device : str or torch.device or None
        PyTorch device used for training and prediction. None uses the
        library's device selection.
    window_size : int or None
        Number of time steps in each window created from raw trajectories.
    feature_extractor : FeatureExtractor or None
        Sensor feature transformation applied to each window before learned
        encoding.
    encoder : str or torch.nn.Module
        Built-in selection or initialized encoder with the output contract
        specified for this estimator.
    projector : str, torch.nn.Module, or sequence
        Built-in selection, initialized transformation or ordered stages
        that convert encoder output to the representation used by this
        method.
    regressor : str or torch.nn.Module
        Built-in selection or initialized prediction head that consumes the
        method's representation.
    """

    _validation_loader_index = 0
    _stages = staticmethod(enhanced_plan)

    _preset = "contrastive-enhanced"

    def __init__(self, *, evaluation_batch_size=None, h1=None, h2=None, d1=None, d2=None, dropout=None,
                 pretrain_epochs=None, alpha_A=None, target_ratio=None, beta_huber=None,
                 pretrain_patience=None, early_stopping=None, regression_lr=None, alpha_E=None,
                 max_grad_norm=None, ewc_clip=None, epochs=None, batch_size=None, learning_rate=None, lr=None, seed=0,
                 device=None, window_size=None, feature_extractor=None, encoder="original",
                 projector="original", regressor="original",
                 first_lstm_hidden_dim=None, second_lstm_hidden_dim=None,
                 first_dense_dim=None, second_dense_dim=None,
                 anchor_weight=None):
        first_lstm_hidden_dim = resolve_option(first_lstm_hidden_dim, h1, "first_lstm_hidden_dim", "h1")
        second_lstm_hidden_dim = resolve_option(second_lstm_hidden_dim, h2, "second_lstm_hidden_dim", "h2")
        first_dense_dim = resolve_option(first_dense_dim, d1, "first_dense_dim", "d1")
        second_dense_dim = resolve_option(second_dense_dim, d2, "second_dense_dim", "d2")
        anchor_weight = resolve_option(anchor_weight, alpha_A, "anchor_weight", "alpha_A")
        super().__init__(
            epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, lr=lr,
            seed=seed, device=device, window_size=window_size,
            feature_extractor=feature_extractor, encoder=encoder, projector=projector,
            regressor=regressor,
            overrides=dict(
                evaluation_batch_size=evaluation_batch_size,
                h1=first_lstm_hidden_dim,
                h2=second_lstm_hidden_dim,
                d1=first_dense_dim,
                d2=second_dense_dim,
                dropout=dropout,
                pretrain_epochs=pretrain_epochs,
                alpha_A=anchor_weight,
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
