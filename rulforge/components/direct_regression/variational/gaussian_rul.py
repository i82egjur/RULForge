"""Conditional Gaussian regression for RUL."""
import torch
from torch import nn

from rulforge.components.generic.encoded_regressor import EncodedRegressor
from rulforge.components.generic.encoder_readout import _with_encoder_readout
from rulforge.components.generic.encoders.convolutional.components.window_encoder import _WindowEncoder
from rulforge.components._registry import (
    ENCODERS,
    _constructor,
    _entry,
    build_encoder,
    build_regressor,
    require_output,
    selection_name,
)
from rulforge.core.inference.modes import evaluation_mode
from rulforge.components.generic.inference.mc_dropout import DROPOUT_LAYERS, dropout_inference


class GaussianRUL(EncodedRegressor):
    """Compose a BayesRUL vector encoder and conditional Gaussian regressor.

    Parameters
    ----------
    input_shape : tuple of int
        Effective window shape after optional feature extraction.
    encoder, regressor : str, dict or torch.nn.Module
        Registry selections or compatible custom modules.
    activation : str, optional
        Nonlinearity used by the four BayesRUL encoders.
    dropout : float, optional
        Architecture dropout probability.
    bias : bool, optional
        Bias flag for the layers that expose it in the benchmark.
    method : str, optional
        HNN, MCD or a variational method, in lower case.
    posterior : dict or None, optional
        For a variational method, settings for the prior and posterior.
    feature_extractor : torch.nn.Module or None, optional
        Shared transform applied before the encoder.
    projector : str, mapping, torch.nn.Module, sequence or None
        Transform encoder features into the vector required by the conditional Gaussian head.
    """
    def __init__(self, input_shape, encoder="devol_inception_18", regressor="positive_gaussian",
                 activation="relu", dropout=0., bias=True, method="hnn", posterior=None,
                 feature_extractor=None, *, projector="original"):
        if method not in ("hnn", "mcd", "lrt", "fo", "rad"):
            raise ValueError("Unknown BayesRUL strategy " + method)
        if method in ("lrt", "fo", "rad") and dropout:
            raise ValueError("BayesRUL variational methods use dropout=0")
        custom_encoder, custom_regressor = isinstance(encoder, nn.Module), isinstance(regressor, nn.Module)
        defaults = None
        if not custom_encoder:
            name, entry = _entry(ENCODERS, encoder)
            constructor = _constructor(entry[0])
            if isinstance(constructor, type) and issubclass(constructor, _WindowEncoder):
                defaults = (name, dict(activation=activation, dropout=dropout, bias=bias))
        backbone = build_encoder(encoder, defaults=defaults, window_shape=input_shape)
        encoder = _with_encoder_readout(backbone, projector)
        require_output(encoder, "vector")
        options = {"output_dim": 1} if (not isinstance(regressor, nn.Module)
                                       and selection_name(regressor) == "gaussian_mlp") else {}
        regressor = build_regressor(regressor, input_kind="vector", prediction_kind="normal_column",
                                    input_dim=encoder.output_size, **options)
        super().__init__(encoder, regressor, feature_extractor, encoder_name="encoder",
                         regressor_name="regressor")
        self.method = method
        self.input_shape = tuple(input_shape)
        if not custom_encoder:
            backbone.apply(GaussianRUL._initialize_affine)
        if not custom_regressor:
            self.regressor.apply(GaussianRUL._initialize_affine)
        self._variational = ()
        if method in ("lrt", "fo", "rad"):
            self._configure_posterior(posterior)

    def _configure_posterior(self, settings):
        from rulforge.components.direct_regression.variational.variational import (
            VariationalAffine,
            bayesianize,
        )

        if settings is None:
            raise ValueError("BayesRUL variational methods require posterior settings")
        backbone = getattr(self.encoder, "backbone", self.encoder)
        if any(isinstance(m, DROPOUT_LAYERS) and m.p
               for m in (*backbone.modules(), *self.regressor.modules())):
            raise ValueError("BayesRUL variational backbones require dropout=0")
        options = dict(method=self.method, initial_scale=settings["initial_scale"],
                       prior_loc=settings["prior_loc"], prior_scale=settings["prior_scale"],
                       from_weights=settings["initialize_from_weights"])
        encoded, regressor = bayesianize(nn.ModuleList((backbone, self.regressor)), **options)
        if backbone is self.encoder:
            self.encoder = encoded
        else:
            self.encoder.backbone = encoded
        self.regressor = regressor
        self._variational = tuple(m for m in self.modules() if isinstance(m, VariationalAffine))
        if not self._variational:
            raise ValueError("Variational backbones require at least one supported trainable affine layer")

    def forward(self, x, *, sampling=None, extracted=False):
        """Return two (batch, 1) tensors with Gaussian location and scale.

        Parameters
        ----------
        x : torch.Tensor
            Input windows with the batch axis first.
        sampling : {None, 'mean', 'weights'}, optional
            None uses the training estimator during training and posterior
            means in evaluation mode. Explicit choices override that behavior.
        extracted : bool, optional
            Inputs already contain effective features.

        Returns
        -------
        tuple of torch.Tensor
            Location and scale columns of shape (batch, 1).
        """
        if sampling not in (None, "mean", "weights"):
            raise ValueError("sampling must be None, 'mean' or 'weights'")
        original = [layer.sampling for layer in self._variational]
        try:
            for layer in self._variational:
                layer.sampling = sampling
            output = super().forward(x, extracted=extracted)
            if (not isinstance(output, (tuple, list)) or len(output) != 2 or
                    any(not torch.is_tensor(part) or tuple(part.shape) != (len(x), 1) for part in output)):
                raise ValueError("BayesRUL requires Gaussian location and scale columns of shape (batch, 1)")
            return output
        finally:
            for layer, previous in zip(self._variational, original):
                layer.sampling = previous

    def initialize_posterior(self, source):
        """Copy fitted deterministic affine weights into posterior locations.

        Parameters
        ----------
        source : GaussianRUL or dict
            Compatible deterministic model or its state dictionary. Posterior
            scales keep their configured initialization.

        Raises
        ------
        ValueError
            A deterministic tensor is absent or has different geometry.

        Returns
        -------
        None
            Posterior locations are copied in place.
        """
        if not self._variational:
            raise ValueError("Posterior initialization requires a variational model")
        state = source.state_dict() if isinstance(source, nn.Module) else source
        replacements = []
        for name, layer in self.named_modules():
            if layer not in self._variational:
                continue
            for parameter, posterior in (("weight", layer.weight), ("bias", layer.bias)):
                if posterior is None:
                    continue
                key = name + "." + parameter
                if key not in state or state[key].shape != posterior.location.shape:
                    raise ValueError("Incompatible deterministic tensor: " + key)
                replacements.append((posterior.location, state[key]))
        with torch.no_grad():
            for location, value in replacements:
                location.copy_(value)

    def kl_loss(self, radial_estimator="analytic"):
        """Return global KL divergence summed across Bayesian weight and bias tensors.

        Parameters
        ----------
        radial_estimator : str
            Use ``analytic`` or ``monte_carlo`` for the KL of a radial posterior.

        Returns
        -------
        torch.Tensor or int
            Scalar KL over the stochastic parameters, or zero with no posterior tensors.
        """
        return sum(layer.kl(radial_estimator) for layer in self._variational)

    def predict_conditionals(self, x, draws=1, stochastic=True):
        """Return location and scale arrays of shape (draws, batch, 1).

        Parameters
        ----------
        x : torch.Tensor
            Raw windows with the batch axis first.
        draws : int, optional
            Number of independent dropout masks or posterior weight draws.
            HNN and deterministic inference return a single component.
        stochastic : bool, optional
            Enable dropout or posterior draws as specified by the strategy.

        Returns
        -------
        tuple of torch.Tensor
            Location and scale of shape (components, batch, 1).
        """
        if type(draws) is not int or draws < 1:
            raise ValueError("draws must be a positive integer")
        count = draws if stochastic and self.method != "hnn" else 1
        sampling = "weights" if stochastic and self._variational else "mean"
        mode = dropout_inference if stochastic and self.method == "mcd" else evaluation_mode
        with mode(self), torch.no_grad():
            windows = self.prepare_input(x)
            outputs = [self(windows, sampling=sampling, extracted=True) for _ in range(count)]
        return tuple(torch.stack(parts) for parts in zip(*outputs))

    @staticmethod
    def _initialize_affine(module):
        if type(module) in (nn.Conv1d, nn.Conv2d):
            nn.init.xavier_normal_(module.weight)
        elif type(module) is nn.Linear:
            nn.init.kaiming_normal_(module.weight)
