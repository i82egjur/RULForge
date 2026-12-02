"""Fit a radial weight posterior and integrate sampled conditional forecasts."""

from rulforge.methods.direct_regression.probabilistic._gaussian import _GaussianRegression


class RadialVariationalRegression(_GaussianRegression):
    """Fit a radial weight posterior and integrate sampled conditional forecasts.

    Parameters
    ----------
    encoder : str or torch.nn.Module or None
        Built-in encoder selection or initialized network providing features
        to the prediction readout.
    backbone : str or torch.nn.Module or None
        Deprecated alias for encoder.
    projector : str, torch.nn.Module, or sequence or None
        Built-in selection, initialized transformation or ordered stages
        that convert encoder output to the representation used by this
        method.
    regressor : str or torch.nn.Module or None
        Built-in selection or initialized prediction head that consumes the
        method's representation.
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
    draws : int or None
        Number of stochastic forward draws used for each prediction.
    predictive_samples : int or None
        Number of Gaussian predictive mixture samples to return per
        observation. Zero omits the sample array.
    pretrain_epochs : int or None
        Maximum number of epochs in the representation or initialization
        stage.
    training_draws : int or None
        Number of stochastic draws used to estimate the training objective.
    configuration : mapping or str or None
        Configuration overrides or a supported saved configuration used to
        assemble the method.
    """

    _preset = "bayesrul_rad"
