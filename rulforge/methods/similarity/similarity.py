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

import numpy as np
from torch import nn

from rulforge.configs.model_configuration import resolve_option
from rulforge.components._reconstruction import select_reconstruction

from rulforge.methods._fitting import _FittableModel
from rulforge.components.similarity.autoencoders.attention import (
    SMSAE,
    make_hidden_dims,
    pick_num_heads,
)
from rulforge.components.similarity.matching.trajectory import (
    eval_method_similarity, extract_hi_training, windowed_similarity_predictions,
)
from rulforge.methods._prediction import label_scale
from rulforge.methods._options import deprecated_selector
from ._plan import similarity_plan


class Similarity(_FittableModel):
    """Predict RUL by matching learned health trajectories.

    An optional autoencoder can be a PyTorch module or a factory accepting
    ``input_dim`` and ``feature_extractor`` keyword arguments. Its forward method
    takes ``x``, ``mask=None`` and ``return_context=False``. It returns
    reconstruction and a scalar HI at each time step. In context mode it
    also returns the effective signal and the aligned validity mask. Pass a
    factory when the autoencoder should be initialized at each fit or use
    the estimator's feature extractor.

    Parameters
    ----------
    evaluation_batch_size : int or None
        Batch size for scoring or prediction.
    reconstruction_weight : float or None
        Weight on health-indicator signal reconstruction.
    supervision_weight : float or None
        Weight on supervised RUL prediction during health-indicator training.
    omega_1 : float or None
        Compatibility alias for ``reconstruction_weight``.
    omega_2 : float or None
        Compatibility alias for ``supervision_weight``.
    min_dim : int or None
        Lower bound on the health-indicator attention width.
    reduction_factor : int or None
        Reduction factor for selecting the default health-indicator
        attention width.
    max_heads : int or None
        Upper bound on the number of attention heads used by the health-
        indicator encoder.
    dropout : float or None
        Dropout probability in the default network.
    alpha : float or None
        Health-indicator smoothing coefficient.
    time_step : int or None
        Time interval per step in a health trajectory, in the reported RUL
        units.
    delta_T : int or None
        Compatibility alias for ``time_step``.
    variance_penalty : float or None
        Distance scale in the exponential similarity weight exp(-distance /
        lam).
    lam : float or None
        Compatibility alias for ``variance_penalty``.
    gamma : float or None
        Minimum similarity relative to the best reference match.
    top_k : int or None
        Maximum number of reference trajectory matches combined into a
        prediction.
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
    architecture : str, torch.nn.Module, callable or None
        Complete health-indicator architecture. Select ``smsae`` or
        ``lstm_autoencoder``, or supply a module or factory that implements
        the masked reconstruction and scalar health-indicator contract.
    autoencoder : str, torch.nn.Module, callable or None
        Deprecated alias for architecture, including its module and factory forms.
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
    decoder : str or torch.nn.Module
        Built-in selection or initialized decoder satisfying the method's
        reconstruction or generation contract.
    """

    _stages = staticmethod(similarity_plan)
    _terminal_window_only = False

    def _prediction_data(self, trainer, runs, targets):
        context = trainer._stage_state.get("prediction", {})
        references = context.get("references", trainer.data.train[0])
        return references, runs, [target[-1:] for target in targets]

    def _forecast_split(self, trainer, loader, validation):
        model = trainer.model
        if isinstance(loader, tuple) and len(loader) == 3:
            return windowed_similarity_predictions(model, loader, trainer.device)
        references = extract_hi_training(model, trainer.loaders.train)
        predictions = eval_method_similarity(loader, references, model=model)
        targets = [run[mask][-1].item() for _, labels, masks in loader
                   for run, mask in zip(labels, masks)]
        return dict(y_true=np.asarray(targets) * label_scale(trainer.loaders.scale), y_pred=predictions)

    _preset = "similarity"

    def __init__(self, *, evaluation_batch_size=None, omega_1=None, omega_2=None, min_dim=None,
                 reduction_factor=None, max_heads=None, dropout=None, alpha=None, delta_T=None, lam=None,
                 gamma=None, top_k=None, epochs=None, batch_size=None, learning_rate=None, lr=None, seed=0, device=None,
                 window_size=None, feature_extractor=None, autoencoder=None,
                 encoder="original", projector="original", regressor="original", decoder="original",
                 time_step=None, variance_penalty=None, reconstruction_weight=None, supervision_weight=None,
                 architecture=None):
        reconstruction_weight = resolve_option(reconstruction_weight, omega_1, "reconstruction_weight", "omega_1")
        supervision_weight = resolve_option(supervision_weight, omega_2, "supervision_weight", "omega_2")
        time_step = resolve_option(time_step, delta_T, "time_step", "delta_T")
        variance_penalty = resolve_option(variance_penalty, lam, "variance_penalty", "lam")
        if decoder is None:
            raise ValueError("Similarity requires a sensor decoder for joint health-indicator training")
        architecture = deprecated_selector(architecture, autoencoder, "architecture", "autoencoder")
        if isinstance(architecture, str):
            selection = "lstm_autoencoder" if architecture == "lstm" else architecture
            architecture = select_reconstruction(selection, "Similarity", "a masked scalar health-indicator sequence")
        if architecture is not None and not callable(architecture):
            raise TypeError("architecture must be a registered name, torch module or factory")
        if isinstance(architecture, nn.Module) and feature_extractor is not None:
            raise ValueError("Pass a factory to configure the estimator's feature extractor")
        self.autoencoder = architecture
        super().__init__(
            epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, lr=lr,
            seed=seed, device=device, window_size=window_size,
            feature_extractor=feature_extractor, encoder=encoder, projector=projector,
            regressor=regressor, decoder=decoder,
            overrides=dict(
                evaluation_batch_size=evaluation_batch_size,
                omega_1=reconstruction_weight,
                omega_2=supervision_weight,
                architecture=dict(
                    min_dim=min_dim,
                    reduction_factor=reduction_factor,
                    max_heads=max_heads,
                    dropout=dropout,
                ),
                preprocessing=dict(alpha=alpha),
                inference=dict(
                    delta_T=time_step,
                    lam=variance_penalty,
                    gamma=gamma,
                    top_k=top_k,
                ),
            ),
        )
        if architecture is not None and self._components:
            raise ValueError("Similarity accepts either a complete architecture or individual components")

    _network = SMSAE

    def _initialize_network(self, config, data, device, feature_extractor):
        input_dim = next(iter(data.train))[0].size(2)
        if self.autoencoder is not None and self.autoencoder is not SMSAE:
            model = self.autoencoder
            if not isinstance(model, nn.Module):
                model = model(input_dim=input_dim, feature_extractor=feature_extractor)
            if not isinstance(model, nn.Module):
                raise TypeError("architecture factory must return a torch module")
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
