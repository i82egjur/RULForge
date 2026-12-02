"""Pretrain a convolutional RBM and transfer its filters to a supervised CNN."""

from ..._paired_cnn_method import _PairedCNNMethod
from .._energy_plan import contrastive_divergence_plan


class RBM(_PairedCNNMethod):
    """Pretrain a convolutional RBM and transfer its filters to a supervised CNN.

    Parameters
    ----------
    evaluation_batch_size : int or None
        Batch size for scoring or prediction.
    num_layers : int or None
        Number of layers in the default feature network.
    base_filters : int or None
        Initial convolutional channel count.
    latent_dim : int or None
        Dimension of the learned latent representation.
    dropout : float or None
        Dropout probability in the default network.
    kernel_size : int or None
        Temporal convolution kernel width in samples.
    weight_decay : float or None
        Optimizer weight decay coefficient.
    early_stopping : int or None
        Patience for validation-driven early stopping, measured in epochs.
    pretrain_epochs : int or None
        Maximum number of epochs in the representation or initialization
        stage.
    pretrain_lr : float or None
        Learning rate for the representation learning stage.
    pretrain_weight_decay : float or None
        Optimizer weight decay used during pretraining.
    max_grad_norm : float or None
        Maximum gradient norm used for gradient clipping.
    scheduler_factor : float or None
        Multiplicative reduction applied to the learning rate on a
        validation plateau.
    scheduler_patience : int or None
        Number of epochs of stalled validation progress before reducing the
        learning rate.
    scheduler_min_lr : float or None
        Lower bound on the scheduled learning rate.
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
    encoder : str or torch.nn.Module or None
        Built-in selection or initialized encoder with the output contract
        specified for this estimator.
    projector : str, torch.nn.Module, or sequence
        Built-in selection, initialized transformation or ordered stages
        that convert encoder output to the representation used by this
        method.
    regressor : str or torch.nn.Module or None
        Built-in selection or initialized prediction head that consumes the
        method's representation.
    fine_tuning : callable or None
        Selects the neural parameters to optimize during supervised fine-
        tuning.
    """

    _preset = "rbm"
    _stages = staticmethod(contrastive_divergence_plan)
