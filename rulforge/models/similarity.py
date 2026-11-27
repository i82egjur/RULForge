"""Supervised attention autoencoder for trajectory matching.

Notes
-----
**similarity**

The similarity preset uses the reconstruction training plan. An attention
autoencoder learns a supervised health indicator. The pipeline matches
trajectories, using official FEMTO prefixes and repository feature settings.
Start with ordered floating sensor windows (windows, time, channels), grouped
by trajectory. Matching uses the full observed prefix and a library of complete
training histories. Fit sensor reconstruction and health-indicator supervision
jointly by masked MSE. At inference use trajectory-prefix similarity to convert
indicators to point RULs.

The default components are model=similarity_autoencoder,
encoder=similarity_attention, regressor=health_indicator,
decoder=similarity_attention. The configured loss slots are
supervised=similarity_reconstruction, validation=similarity_reconstruction.
Prediction returns a deterministic point vector (observations,) in dataset RUL
units. The named preset and dataset determine architecture geometry, training
options and which component substitutions are accepted. Inspect the resolved
settings with :func:`rulforge.load_config`. The point forecast is produced by
matching health-indicator trajectories.

Base preset options

* ``inference.delta_T`` (int, default 1)
  Time represented by one residual acquisition step.
* ``inference.lam`` (float, default 0.003)
  Positive scale controlling exponential similarity decay.
* ``inference.gamma`` (float, default 0.9)
  Fraction of the maximum similarity used to retain a candidate.
* ``inference.top_k`` (int, default 5)
  Maximum number of reference trajectories to combine.

References
----------
A new supervised multi-head self-attention autoencoder for health indicator
construction and similarity-based machinery RUL prediction (2023).
https://doi.org/10.1016/j.aei.2023.101973

Examples
--------
With FD001 available through the reader, fit and predict using the preset.

.. code-block:: python

    from rulforge import experiment

    run = experiment("similarity", "FD001", device="cpu")
    run.fit()
    forecasts = run.predict()
"""
from torch import nn


from rulforge.architectures.registry import build_decoder, build_encoder, build_regressor, require_output


class SMSAE(nn.Module):
    """Learn a supervised health indicator with a self-attention autoencoder.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    hidden_dims : sequence of int or None
        Widths of successive hidden layers.
    num_heads : int
        Positive number of attention heads. Equal-width head splits require
        divisible embedding widths.
    dropout : float
        Drop probability in [0, 1] for the corresponding layer during training.
        Default is ``0.2``.
    feature_extractor : torch.nn.Module or None
        Optional transform from raw floating windows (batch, time, channels) to
        feature windows (batch, patches, feature_channels). Default is
        ``None``.
    selections : mapping or None
        Architecture specifications keyed by component role. Default is
        ``None``.
    """
    def __init__(self, input_dim, hidden_dims, num_heads, dropout=0.2, feature_extractor=None,
                 selections=None):
        """See the class documentation for initialization parameters."""
        super().__init__()
        self.feature_extractor = feature_extractor
        if feature_extractor is not None:
            input_dim = feature_extractor.output_channels(input_dim)
        self.input_dim = input_dim
        selections = selections or {}
        options = dict(hidden_dims=hidden_dims, num_heads=num_heads, dropout=dropout)
        self.encoder_layers = build_encoder(
            selections.get("encoder", "similarity_attention"), input_dim=input_dim,
            defaults=("similarity_attention", options))
        require_output(self.encoder_layers, "masked_sequence")
        self.latent_proj = build_regressor(
            selections.get("regressor", "health_indicator"), input_dim=self.encoder_layers.output_size,
            input_kind="masked_sequence", prediction_kind="health_sequence")
        self.output_size = 1
        self.decoder_layers = build_decoder(
            selections.get("decoder", "similarity_attention"), input_kind="masked_sequence",
            latent_dim=self.output_size, output_dim=input_dim, defaults=("similarity_attention", options))

    def forward(self, x, mask=None, return_context=False):
        """Reconstruct the sequence and estimate its supervised health indicator.

        Parameters
        ----------
        x : torch.Tensor
            Floating sensor windows of shape (batch, time, channels). An attached
            extractor transforms raw time and sensor axes before encoding.
        mask : torch.Tensor or None
            Boolean or byte mask of shape (batch, time), with true for retained
            observations. Default is ``None``.
        return_context : bool
            Include the intermediate tensors required by the training objective.
            Default is ``False``.

        Returns
        -------
        tuple of torch.Tensor
            Reconstruction (batch, time, features) and indicator (batch, time, 1).
            Context mode also includes the effective signal and optional
            kept-position mask.
        """
        if self.feature_extractor is not None:
            x = self.feature_extractor(x)
            if mask is not None:
                mask = self.feature_extractor.patch_end_values(mask)
        indicator = self.latent_proj(self.encoder_layers(x, mask))
        reconstruction = self.decoder_layers(indicator, mask)
        return (reconstruction, indicator, x, mask) if return_context else (reconstruction, indicator)


def make_hidden_dims(input_dim: int,
                     min_dim: int = 2,
                     reduction_factor: float = 2.0):
    """Generate progressively smaller hidden widths for the similarity
    autoencoder.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    min_dim : int
        Minimum desired width of the hidden layout. Default is ``2``.
    reduction_factor : float
        Factor greater than one dividing the width at each step. Default is
        ``2.0``.
    """
    dims = []
    curr = input_dim
    while True:
        nxt = max(min_dim, int(curr / reduction_factor))
        if nxt >= curr or curr <= min_dim:
            break
        dims.append(nxt)
        curr = nxt
    return dims

def pick_num_heads(embed_dim: int,
                   max_heads: int = 4) -> int:
    """Select the largest head count that divides the embedding width.

    Parameters
    ----------
    embed_dim : int
        Width of the embedding.
    max_heads : int
        Maximum number of heads to consider. Default is ``4``.
    """
    for h in range(max_heads, 0, -1):
        if embed_dim % h == 0:
            return h
    return 1
