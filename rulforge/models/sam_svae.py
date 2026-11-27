"""Sequential Gaussian latent states for semi-supervised RUL prediction.

Notes
-----
**sam_svae**

The sam_svae preset uses the reconstruction training plan. Separate supervised
and unsupervised paths with sequential Gaussian latent state and predictive
Gaussian output. Exact protocol attribution is unresolved. Start with ordered
floating sensor windows (windows, time, channels), grouped by trajectory. The
loader supplies ordered sequences and the scored output corresponds to the last
step. Use a negative ELBO with Gaussian observation likelihood and sequential
posterior-to-prior KL for the supervised and optional unlabelled branches.

The default components are model=sequential_vae, encoder=sam_bigru,
regressor=gaussian_mlp, decoder=gaussian_mlp, label_encoder=sam_bigru,
prior=gaussian_latent_mlp, posterior=gaussian_latent_mlp. The configured loss
slots are supervised=sequential_elbo, auxiliary=sequential_elbo,
validation=rmse. Prediction returns Gaussian mean and positive standard
deviation vectors (observations,) in dataset RUL units. The named preset and
dataset determine architecture geometry, training options and which component
substitutions are accepted. Inspect the resolved settings with
:func:`rulforge.load_config`.

Base preset options

* ``lambda_u`` (float, default 1.0)
  Weight of the optional unlabelled sequential objective.
* ``preprocessing.label_prop`` (float, default 1.0)
  Fraction of eligible trajectories allocated to the labelled path.
"""
import torch
from torch import nn

from rulforge.architectures.registry import build_auxiliary, build_decoder, build_encoder, build_regressor, require_output


class SequentialVAEBranch(nn.Module):
    """A recurrent latent prior, posterior, and observation model.

    Parameters
    ----------
    feature_dim : int
        Width of the signal or observation vector.
    latent_dim : int
        Number of latent coordinates. Default is ``16``.
    hidden_dim : int
        Width of the hidden representation. Default is ``128``.
    supervised : bool
        Select the labelled prediction branch in place of the reconstruction
        branch. Default is ``True``.
    selections : mapping or None
        Architecture specifications keyed by component role. Default is
        ``None``.
    """
    def __init__(self, feature_dim, latent_dim=16,
                 hidden_dim=128, supervised=True, selections=None):
        """See the class documentation for initialization parameters."""
        super().__init__()

        selections = selections or {}
        self.supervised = supervised
        self.hidden_dim = hidden_dim

        context_width = hidden_dim
        output_dim = feature_dim
        if supervised:
            self.label_encoder = build_encoder(
                selections.get("label_encoder", "sam_bigru"), input_dim=1,
                defaults=("sam_bigru", dict(hidden_dim=hidden_dim)))
            require_output(self.label_encoder, "bidirectional_sequence")
            context_width += self.label_encoder.output_size
            output_dim = 1

        self.state_cell = nn.GRUCell(latent_dim, hidden_dim)
        defaults = ("gaussian_latent_mlp", dict(hidden_dim=hidden_dim))
        self.posterior = build_auxiliary(
            selections.get("posterior", "gaussian_latent_mlp"), contract="gaussian_latent_mlp",
            input_dim=context_width, output_dim=latent_dim, defaults=defaults)
        self.prior = build_auxiliary(
            selections.get("prior", "gaussian_latent_mlp"), contract="gaussian_latent_mlp",
            input_dim=context_width + hidden_dim, output_dim=latent_dim, defaults=defaults)

        context_size = context_width + latent_dim
        if supervised:
            self.decoder = build_regressor(
                selections.get("regressor", "gaussian_mlp"), input_dim=context_size,
                input_kind="vector", prediction_kind="normal_column", output_dim=output_dim,
                defaults=("gaussian_mlp", dict(hidden_dim=hidden_dim)))
        else:
            self.decoder = build_decoder(
                selections.get("decoder", "gaussian_mlp"), input_kind="vector",
                input_dim=context_size, output_dim=output_dim,
                defaults=("gaussian_mlp", dict(hidden_dim=hidden_dim)))

        self.latent_dim = latent_dim

    def forward(self, x, hf, hb, y=None):
        """Infer prior, posterior and observation moments at each time step.

        Parameters
        ----------
        x : torch.Tensor
            Floating observation sequence of shape (batch, time, features).
        hf : torch.Tensor
            Forward or backward context vectors of shape (batch, time, hidden).
        hb : torch.Tensor
            Forward or backward context vectors of shape (batch, time, hidden).
        y : torch.Tensor or None
            Optional labelled sequence of shape (batch, time, 1). Default is
            ``None``.

        Returns
        -------
        dict
            Observation location and standard deviation (batch, time,
            output_features), and prior and posterior moments (batch, time,
            latent).
        """
        batch_size, length, _ = x.size()
        label_forward = label_backward = None
        if self.supervised and y is not None:
            label_forward, label_backward = self.label_encoder(y.unsqueeze(-1) if y.dim() == 2 else y)
        if self.supervised and self.training and label_backward is None:
            raise ValueError("The supervised branch requires labels during training")

        state = x.new_zeros(batch_size, self.hidden_dim)
        steps = []
        for t in range(length):
            sensor_context = hb[:, t, :]
            context = sensor_context
            if self.supervised:
                # The prior and decoder only receive labels strictly before this step.
                past = (label_forward[:, t - 1, :] if label_forward is not None and t > 0
                        else x.new_zeros(batch_size, self.label_encoder.output_size))
                context = torch.cat([sensor_context, past], dim=-1)
            mu_p, std_p = self.prior(torch.cat([context, state], dim=-1))

            if self.training:
                posterior_context = (torch.cat([sensor_context, label_backward[:, t, :]], dim=-1)
                                     if self.supervised else sensor_context)
                mu_q, std_q = self.posterior(posterior_context)
                latent = mu_q + std_q * torch.randn_like(std_q)
            else:
                mu_q, std_q = mu_p, std_p
                latent = mu_p

            mu, std = self.decoder(torch.cat([context, latent], dim=-1))
            state = self.state_cell(latent, state)
            steps.append((mu, std, mu_q, std_q, mu_p, std_p))

        mu, std, mu_q, std_q, mu_p, std_p = zip(*steps)
        return {name: torch.stack(values, dim=1) for name, values in
                (("mu", mu), ("std", std), ("mu_q", mu_q), ("std_q", std_q), ("mu_p", mu_p), ("std_p", std_p))}


class SAMSVAE(nn.Module):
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

        self.encoder = build_encoder((selections or {}).get("encoder", "sam_bigru"), input_dim=input_dim,
                                     defaults=("sam_bigru", dict(hidden_dim=hidden_dim)))
        require_output(self.encoder, "bidirectional_sequence")
        hidden_dim = self.encoder.output_size

        self.supervised = SequentialVAEBranch(
            input_dim, latent_dim, hidden_dim,
            supervised=True, selections=selections
        )

        self.unsupervised = SequentialVAEBranch(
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
        hf, hb = self.encoder(x)
        if supervised:
            output = self.supervised(x, hf, hb, y)
            target = y
        else:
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
