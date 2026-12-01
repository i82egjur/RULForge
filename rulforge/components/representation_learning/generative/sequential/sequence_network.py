from torch import nn
from rulforge.components._registry import build_encoder, require_output
from rulforge.components.generic.encoder_readout import _window_input, _with_encoder_readout
from rulforge.components.representation_learning.generative.sequential.sequence_branch import SequentialVAEBranch


class _SAMSVAE(nn.Module):
    """Infer sequential Gaussian observations with supervised and auxiliary
    latent branches.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    hidden_dim : int
        Width of the hidden representation. Default is ``128``.
    latent_dim : int
        Number of latent coordinates. Default is ``16``.
    feature_extractor : torch.nn.Module or None
        Optional transform from raw floating windows (batch, time, channels) to
        feature windows (batch, patches, feature_channels). Default is
        ``None``.
    selections : mapping or None
        Architecture specifications keyed by component role. Default is
        ``None``.
    """
    def __init__(self, input_dim, hidden_dim=128, latent_dim=16, feature_extractor=None, selections=None):
        """See the class documentation for initialization parameters."""
        super().__init__()
        self.feature_extractor = feature_extractor
        if feature_extractor is not None:
            input_dim = feature_extractor.output_channels(input_dim)

        selections = selections or {}
        self.encoder = build_encoder(selections.get("encoder", "sam_bigru"), input_dim=input_dim,
                                     defaults=("sam_bigru", dict(hidden_dim=hidden_dim)))
        self.encoder = _with_encoder_readout(self.encoder, selections.get("projector", "original"))
        require_output(self.encoder, "bidirectional_sequence")
        hidden_dim = self.encoder.output_size

        self.supervised = SequentialVAEBranch(
            input_dim, latent_dim, hidden_dim,
            supervised=True, selections=selections
        )

        self.unsupervised = None if selections.get("decoder", "gaussian_mlp") is None else SequentialVAEBranch(
            input_dim, latent_dim, hidden_dim,
            supervised=False, selections=selections
        )

    def _prepare_input(self, x, y=None):
        # x: (B, N, L, F) o (B, L, F)
        original_shape = None

        if x.dim() == 4:
            B, N, L, F = x.size()
            original_shape = (B, N)

            x = x.contiguous().view(B * N, L, F)

            if y is not None:
                # y esperado: (B, N, L)
                if y.dim() != 3 or tuple(y.size()) != (B, N, L):
                    raise ValueError(
                        "Y debe tener dimensiones (B, N, L)"
                    )
                y = y.contiguous().view(B * N, L)

        elif x.dim() != 3:
            raise ValueError(
                "X debe tener 3 o 4 dimensiones"
            )

        if self.feature_extractor is not None:
            if y is not None:
                y = self.feature_extractor.patch_end_values(y)
            x = self.feature_extractor(x)
        return x, y, original_shape

    def _restore_output(self, output, original_shape):
        if original_shape is None:
            return output

        B, N = original_shape

        return {
            key: value.contiguous().view(
                B, N, *value.size()[1:]
            )
            for key, value in output.items()
        }

    def forward(self, x, y=None, return_target=False, supervised=True):
        """Run the selected sequential Gaussian branch.

        Parameters
        ----------
        x : torch.Tensor
            Floating signals (batch, time, channels) or windowed histories (batch,
            sequence, window, channels).
        y : torch.Tensor or None
            Optional normalized RUL aligned with the input's time or sequence axis.
            Default is ``None``.
        return_target : bool
            Include the effective reconstruction target or aligned signal. Default
            is ``False``.
        supervised : bool
            Select the labelled prediction branch in place of the reconstruction
            branch. Default is ``True``.

        Returns
        -------
        dict
            Gaussian observation mu and std of shape (batch, time, output_features)
            for a 3D input, with posterior and prior moments (batch, time, latent).
            With a 4D input, observation tensors restore the outer sequence and
            inner window axes. Includes the effective target when requested.
        """
        x, y, original_shape = self._prepare_input(x, y)
        contexts = self.encoder(_window_input(self.encoder, x))
        expected = (*x.shape[:2], self.encoder.output_size)
        if (not isinstance(contexts, (tuple, list)) or len(contexts) != 2
                or any(getattr(context, "shape", None) != expected for context in contexts)):
            raise ValueError("SAMSVAE sensor encoder must produce forward and backward sequences of shape "
                             "{} aligned with the input and labels".format(expected))
        hf, hb = contexts
        if supervised:
            output = self.supervised(x, hf, hb, y)
            target = y
        else:
            if self.unsupervised is None:
                raise ValueError("SAMSVAE sensor reconstruction requires a decoder")
            output = self.unsupervised(x, hf, hb)
            target = x
        if return_target:
            output["target"] = target
        return self._restore_output(output, original_shape)

    def forward_unsupervised(self, x, return_target=False):
        """Reconstruct the sequence with the unsupervised latent branch.

        Parameters
        ----------
        x : torch.Tensor
            Floating signals (batch, time, channels) or windowed histories (batch,
            sequence, window, channels).
        return_target : bool
            Include the effective reconstruction target or aligned signal. Default
            is ``False``.

        Returns
        -------
        dict
            Reconstructed Gaussian observation and latent moments described by
            forward.
        """
        return self(x, return_target=return_target, supervised=False)
