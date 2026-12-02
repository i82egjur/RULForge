"""Compose representation transformations using declared component geometry."""
from collections.abc import Mapping

import torch
from torch import nn

from rulforge.components.generic.projectors.attention import SelfAttentionPooling
from rulforge.components.generic.projectors.dense_layer import DenseProjection
from rulforge.components.generic.projectors.flatten import Flatten
from rulforge.components.generic.projectors.gaussian import GaussianProjection
from rulforge.components.generic.projectors.identity import Identity
from rulforge.components.generic.projectors.last_state import LastState
from rulforge.components.generic.projectors.last_step import LastStep
from rulforge.components.generic.projectors.latent_projection import LatentProjection
from rulforge.components.generic.projectors.projection_head import ProjectionHead
from rulforge.components.generic.projectors.sequence import SequenceProjection
from rulforge.components.generic.projectors.temporal_average import TemporalAverage
from rulforge.components.generic.projectors.masked_lstm_output import MaskedLSTMOutput
from rulforge.components.generic.projectors.base import BaseProjector


# The second entry is the constructor parameter for the preceding stage's width.
_NAMED_PROJECTORS = {
    "last_step": (LastStep, None),
    "last_state": (LastState, None),
    "temporal_average": (TemporalAverage, None),
    "mean_pooling": (TemporalAverage, None),
    "attention_pooling": (SelfAttentionPooling, "input_size"),
    "attention": (SelfAttentionPooling, "input_size"),
    "dense_projection": (DenseProjection, "input_dim"),
    "dense": (DenseProjection, "input_dim"),
    "gaussian_projection": (GaussianProjection, "input_dim"),
    "sequence_projection": (SequenceProjection, "input_size"),
    "contrastive_projection": (ProjectionHead, "input_dim"),
    "koopman_projection": (LatentProjection, "latent_dim"),
    "linear": (nn.Linear, "in_features"),
    "flatten": (Flatten, None),
    "identity": (Identity, None),
}


def projector_stages(selection):
    """Return the ordered stages of a projector selection."""
    if selection is None:
        return ()
    return tuple(selection) if isinstance(selection, (tuple, list)) else (selection,)


_TENSOR_RANKS = {
    "vector": (2,), "transformer_vector": (2,), "sequence": (3,),
    "sampled_sequence": (3,), "masked_sequence": (3,), "channel_first_sequence": (3,),
    "graph_nodes": (3,), "feature_map": (3, 4),
}
_STRUCTURED_KINDS = {
    "lstm_state", "gru_state", "masked_lstm_state", "bidirectional_sequence",
    "normal", "diffusion", "logvar_vector", "logvar_sequence", "feature_logvar_sequence",
    "attention_context",
}


class ProjectorPipeline(BaseProjector):
    """Apply ordered modules to one representation at a time.

    A recurrent result or other structured value travels as a single argument
    to each stage. Optional input_kind, input_size, output_kind and output_size
    attributes describe the contracts without a construction-time forward pass.

    Parameters
    ----------
    projector : str, mapping, torch.nn.Module, sequence or None
        One stage or ordered stages. Registered names or mappings specify
        native stages. Module instances retain their parameters. None
        gives an identity pipeline.
    input_kind : str or None, optional
        Representation type from the upstream producer.
    input_size : int or None, optional
        Feature width before the first stage. Some named stages require it
        for construction.
    source : str, optional
        Producer name used in compatibility errors.
    bidirectional : bool or None, optional
        Direction hint when constructing a recurrent state readout.
    """

    def __init__(self, projector, *, input_kind=None, input_size=None,
                 source="encoder", bidirectional=None):
        super().__init__()
        stages = []
        self._contracts = []
        tensor_only = input_kind in _TENSOR_RANKS
        self.required_output_kind = None
        self.input_kind, self.input_size = input_kind, input_size
        kind, width = input_kind, input_size
        producer = source
        for index, selection in enumerate(projector_stages(projector), 1):
            if isinstance(selection, nn.Module):
                receiver = type(selection).__name__
                context = self._stage_context(index, producer, kind, width, receiver)
            else:
                receiver = selection.get("name") if isinstance(selection, Mapping) else selection
                context = self._stage_context(index, producer, kind, width, receiver)
                try:
                    selection = self._named_stage(receiver, selection, kind, width, bidirectional)
                except (TypeError, ValueError) as error:
                    raise ValueError(f"{context}. {error}") from error
            accepted, expected, result, size = ProjectorPipeline._contract(selection, kind, width)
            if ((accepted is not None and kind is not None and kind not in accepted)
                    or (expected is not None and width is not None and width != expected)):
                raise ValueError(f"{context} expects representation {accepted}, input width {expected}")
            if (isinstance(selection, LastState) and bidirectional is not None
                    and selection.bidirectional != bidirectional):
                raise ValueError(f"{context} expects matching bidirectionality ({bidirectional})")
            if size is not None and (type(size) is not int or size < 1):
                raise ValueError(f"{context} declares an invalid output_size {size!r}")
            stages.append(selection)
            tensor_only = tensor_only and result in _TENSOR_RANKS
            self._contracts.append((producer, kind, width, receiver, accepted, expected))
            kind, width = result, size
            producer = receiver
            if not ProjectorPipeline._is_identity(selection):
                bidirectional = None
        self.stages = nn.Sequential(*stages) if tensor_only else nn.ModuleList(stages)
        self.output_kind, self.output_size = kind, width
        self.output_source = producer

    @staticmethod
    def _named_stage(name, selection, kind, width, bidirectional):
        if not isinstance(name, str) or name not in _NAMED_PROJECTORS:
            raise ValueError(f"Unknown projector {name!r}. Choose from {', '.join(sorted(_NAMED_PROJECTORS))}")
        if isinstance(selection, Mapping):
            params = selection.get("hyperparameters", {})
            if set(selection) - {"name", "hyperparameters"} or not isinstance(params, Mapping):
                raise TypeError("Use a projector name and an optional hyperparameter mapping")
            params = dict(params)
        else:
            params = {}
        constructor, input_width = _NAMED_PROJECTORS[name]
        if input_width is not None and width is not None:
            if params.get(input_width, width) != width:
                raise ValueError(f"{name} sets {input_width} from the preceding component")
            params[input_width] = width
        if constructor is DenseProjection and width is not None:
            params.setdefault("output_dim", width)
        elif constructor is TemporalAverage and kind is not None:
            params.setdefault("time_dim", -1 if kind == "channel_first_sequence" else 1)
        elif constructor is LastState and bidirectional is not None:
            params.setdefault("bidirectional", bidirectional)
        elif constructor is SelfAttentionPooling:
            params.setdefault("attention_size", 4)
            params["return_weights"] = False
        return constructor(**params)

    @staticmethod
    def _stage_context(index, producer, kind, width, receiver):
        return (f"Projector stage {index}: {producer} produces representation {kind!r} "
                f"with feature width {width}. {receiver}")

    def forward(self, encoded):
        """Transform the encoded representation.

        Parameters
        ----------
        encoded : object
            Tensor or state accepted by the first stage.

        Returns
        -------
        object
            Final representation validated against the declared output kind.
        """
        for index, (stage, contract) in enumerate(zip(self.stages, self._contracts), 1):
            producer, kind, width, receiver, accepted, expected = contract
            actual_kind = kind or ProjectorPipeline._tensor_kind(encoded)
            ranks = _TENSOR_RANKS.get(kind)
            invalid_value = ranks is not None and (not torch.is_tensor(encoded) or encoded.dim() not in ranks)
            actual_width = width
            if torch.is_tensor(encoded) and encoded.dim() >= 2 and kind != "feature_map":
                actual_width = encoded.size(1 if kind == "channel_first_sequence" else -1)
            mismatch = ((accepted is not None and actual_kind is not None and actual_kind not in accepted)
                        or (expected is not None and actual_width is not None and expected != actual_width))
            if mismatch or invalid_value or not ProjectorPipeline._accepts_value(encoded, accepted):
                raise ValueError(self._runtime_context(index, encoded, contract, actual_kind, actual_width))
            try:
                encoded = stage(encoded)
            except (TypeError, ValueError, RuntimeError, AttributeError, LookupError) as error:
                context = self._runtime_context(index, encoded, contract, actual_kind, actual_width)
                raise ValueError(f"{context}. {error}") from error
        required = self.required_output_kind
        if required is not None and (not torch.is_tensor(encoded)
                                     or encoded.dim() != (2 if required == "vector" else 3)):
            raise ValueError(f"Projector output from {self.output_source} has shape {ProjectorPipeline._shape(encoded)}. "
                             f"The downstream component requires {required!r}.")
        return encoded

    def _runtime_context(self, index, value, contract, kind, width):
        producer, _, _, receiver, accepted, expected = contract
        return (f"{self._stage_context(index, producer, kind, width, receiver)} expects "
                f"representation {accepted}, input width {expected}. Actual value {ProjectorPipeline._shape(value)}")

    @staticmethod
    def _accepts_value(value, accepted):
        if not accepted:
            return True
        if torch.is_tensor(value):
            return any(kind not in _STRUCTURED_KINDS and
                       (kind not in _TENSOR_RANKS or value.dim() in _TENSOR_RANKS[kind])
                       for kind in accepted)
        return any(kind not in _TENSOR_RANKS for kind in accepted)

    @staticmethod
    def _is_identity(module):
        return getattr(module, "_is_identity", False) or isinstance(module, getattr(nn, "Identity", ()))

    @staticmethod
    def _contract(module, kind, width):
        linear = isinstance(module, nn.Linear)
        identity = ProjectorPipeline._is_identity(module)
        accepted = getattr(module, "input_kind", ("vector", "sequence", "transformer_vector", "masked_sequence")
                           if linear else None)
        if isinstance(accepted, str):
            accepted = (accepted,)
        expected = getattr(module, "input_size", module.in_features if linear else None)
        result = getattr(module, "output_kind", "same" if linear or identity else None)
        size = getattr(module, "output_size", module.out_features if linear else None)
        if identity or getattr(module, "_preserves_width", False):
            size = width
        return accepted, expected, kind if result == "same" else result, size

    @staticmethod
    def _shape(value):
        if torch.is_tensor(value):
            return tuple(value.shape)
        if isinstance(value, (tuple, list)):
            return type(value).__name__, tuple(ProjectorPipeline._shape(item) for item in value)
        if isinstance(value, dict):
            return {key: ProjectorPipeline._shape(item) for key, item in value.items()}
        return type(value).__name__

    @staticmethod
    def _tensor_kind(value):
        if isinstance(value, MaskedLSTMOutput):
            return "masked_lstm_state"
        if torch.is_tensor(value) and value.dim() == 2:
            return "vector"
        # A rank-three tensor alone cannot distinguish sequence, graph and layout.
        return None
