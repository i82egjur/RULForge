import torch
from torch import nn
from rulforge.architectures.registry import (
    build_auxiliary,
    build_decoder,
    build_encoder,
    build_regressor,
    require_output,
)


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
                input_dim=context_size, output_dim=output_dim, output_kind="gaussian_parameters",
                defaults=("gaussian_mlp", dict(hidden_dim=hidden_dim)))

        self.latent_dim = latent_dim
        self.output_dim = output_dim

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
            if getattr(mu, "shape", None) != (batch_size, self.output_dim) or getattr(std, "shape", None) != mu.shape:
                raise ValueError("SAMSVAE observation component {} must return mean and scale with shape {}".format(
                    type(self.decoder).__name__, (batch_size, self.output_dim)))
            state = self.state_cell(latent, state)
            steps.append((mu, std, mu_q, std_q, mu_p, std_p))

        mu, std, mu_q, std_q, mu_p, std_p = zip(*steps)
        return {name: torch.stack(values, dim=1) for name, values in
                (("mu", mu), ("std", std), ("mu_q", mu_q), ("std_q", std_q), ("mu_p", mu_p), ("std_p", std_p))}
