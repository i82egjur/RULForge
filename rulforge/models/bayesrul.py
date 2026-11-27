"""Gaussian BayesRUL model compositions."""
from copy import deepcopy
from pathlib import Path

import torch
from torch import nn

from rulforge.architectures.compositions import EncodedRegressor
from rulforge.architectures.registry import build_encoder, build_regressor, require_output, selection_name
from rulforge.trainers._state import DROPOUT_LAYERS, inference_mode


def _initialize_affine(module):
    if type(module) in (nn.Conv1d, nn.Conv2d):
        nn.init.xavier_normal_(module.weight)
    elif type(module) is nn.Linear:
        nn.init.kaiming_normal_(module.weight)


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
    """
    def __init__(self, input_shape, encoder="bayesrul_inception", regressor="positive_gaussian",
                 activation="relu", dropout=0., bias=True, method="hnn", posterior=None,
                 feature_extractor=None):
        if method not in ("hnn", "mcd", "lrt", "fo", "rad"):
            raise ValueError("Unknown BayesRUL strategy " + method)
        if method in ("lrt", "fo", "rad") and dropout:
            raise ValueError("BayesRUL variational methods use dropout=0")
        custom_encoder, custom_regressor = isinstance(encoder, nn.Module), isinstance(regressor, nn.Module)
        name = selection_name(encoder) if not custom_encoder else ""
        geometry = dict(input_shape=input_shape)
        defaults = None
        if name.startswith("bayesrul_"):
            defaults = (name, dict(activation=activation, dropout=dropout, bias=bias))
        encoder = build_encoder(encoder, defaults=defaults, **geometry)
        require_output(encoder, "vector")
        options = {"output_dim": 1} if (not isinstance(regressor, nn.Module)
                                       and selection_name(regressor) == "gaussian_mlp") else {}
        regressor = build_regressor(regressor, input_kind="vector", prediction_kind="normal_column",
                                    input_dim=encoder.output_size, **options)
        if method in ("lrt", "fo", "rad"):
            encoder = deepcopy(encoder) if custom_encoder else encoder
            regressor = deepcopy(regressor) if custom_regressor else regressor
        super().__init__(encoder, regressor, feature_extractor, encoder_name="encoder",
                         regressor_name="regressor")
        self.method = method
        self.input_shape = tuple(input_shape)
        if not custom_encoder:
            self.encoder.apply(_initialize_affine)
        if not custom_regressor:
            self.regressor.apply(_initialize_affine)
        self._variational = ()
        if method in ("lrt", "fo", "rad"):
            self._configure_posterior(posterior)

    def _configure_posterior(self, settings):
        from rulforge.architectures.components.variational import VariationalAffine, bayesianize

        if settings is None:
            raise ValueError("BayesRUL variational methods require posterior settings")
        if any(isinstance(m, DROPOUT_LAYERS) and m.p
               for m in (*self.encoder.modules(), *self.regressor.modules())):
            raise ValueError("BayesRUL variational backbones require dropout=0")
        options = dict(method=self.method, initial_scale=settings["initial_scale"],
                       prior_loc=settings["prior_loc"], prior_scale=settings["prior_scale"],
                       from_weights=settings["initialize_from_weights"])
        self.encoder = bayesianize(self.encoder, **options)
        self.regressor = bayesianize(self.regressor, **options)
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
        """Return global KL divergence summed across Bayesian weight and bias tensors."""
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
        """
        if type(draws) is not int or draws < 1:
            raise ValueError("draws must be a positive integer")
        count = draws if stochastic and self.method != "hnn" else 1
        sampling = "weights" if stochastic and self._variational else "mean"
        with inference_mode(self, dropout=stochastic and self.method == "mcd"), torch.no_grad():
            windows = self.prepare_input(x)
            outputs = [self(windows, sampling=sampling, extracted=True) for _ in range(count)]
        return tuple(torch.stack(parts) for parts in zip(*outputs))


class DeepEnsemble(nn.Module):
    """Predict with independent Gaussian regressors stored on the CPU.

    Parameters
    ----------
    members : collection of torch.nn.Module
        Independently initialized conditional Gaussian models. Inference moves
        one member to the input device at a time.
    seeds : sequence of int
        Independent per-member initialization and training seeds.
    """
    def __init__(self, members, seeds):
        super().__init__()
        self.members = nn.ModuleList(members)
        self.seeds = tuple(seeds)
        if not len(self.members) or len(self.members) != len(self.seeds) or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("DeepEnsemble requires one unique seed per member")
        parameters = [parameter for model in self.members for parameter in model.parameters()]
        if len({parameter.data_ptr() for parameter in parameters}) != len(parameters):
            raise ValueError("DeepEnsemble members must have independent parameter storage")

    def forward(self, x):
        """Return the individual conditional Gaussian forecasts for the batch."""
        return self.predict_conditionals(x)

    def predict_conditionals(self, x, draws=None, stochastic=True):
        """Return (members, batch, 1) tensors for location and scale."""
        outputs = []
        for member in self.members:
            device = next(member.parameters()).device
            try:
                member.to(x.device)
                outputs.append(member.predict_conditionals(x, stochastic=False))
            finally:
                member.to(device)
        return tuple(torch.cat(parts, dim=0) for parts in zip(*outputs))

    def save_members(self, directory):
        """Save independently addressable torch state dictionaries for each member."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        files = [directory / ("member_{:03d}.pt".format(i)) for i in range(len(self.members))]
        for path, member in zip(files, self.members):
            torch.save(member.state_dict(), str(path))
        return files

    def load_members(self, paths):
        """Load HNN member weights from standard trainer or member checkpoints."""
        paths = list(paths)
        if len(paths) != len(self.members) or len(set(map(str, paths))) != len(paths):
            raise ValueError("Provide one distinct checkpoint per ensemble member")
        states = []
        for path, member in zip(paths, self.members):
            state = torch.load(str(path), map_location="cpu")
            state = state["modules"]["model"] if "modules" in state else state
            deepcopy(member).load_state_dict(state)
            states.append(state)
        for state, member in zip(states, self.members):
            member.load_state_dict(state)
