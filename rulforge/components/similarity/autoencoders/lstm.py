"""Recurrent autoencoder with a scalar health indicator at each time step."""
from torch import nn


class LSTMAutoencoder(nn.Module):
    """Encode sensor sequences into scalar HI sequences and reconstruct them.

    Pass this class, or a partial with a chosen hidden size, as
    ``Similarity(autoencoder=...)`` to train it with joint reconstruction and
    health-indicator supervision.

    Parameters
    ----------
    input_dim : int
        Number of raw sensor channels.
    hidden_dim : int
        Width of both recurrent networks.
    feature_extractor : FeatureExtractor or None
        Optional transformation applied before encoding and reconstruction.
    """

    def __init__(self, input_dim, hidden_dim=32, feature_extractor=None):
        super().__init__()
        self.feature_extractor = feature_extractor
        if feature_extractor is not None:
            input_dim = feature_extractor.output_channels(input_dim)
        self.encoder = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.indicator = nn.Linear(hidden_dim, 1)
        self.decoder = nn.LSTM(1, hidden_dim, batch_first=True)
        self.reconstruction = nn.Linear(hidden_dim, input_dim)

    def forward(self, x, mask=None, return_context=False):
        """Reconstruct the sensor sequence and estimate its health indicator.

        Parameters
        ----------
        x : torch.Tensor
            Sensor sequences of shape (batch, time, channels).
        mask : torch.Tensor or None
            Validity mask of shape (batch, time), with zero marking padding.
        return_context : bool
            Include the transformed input and aligned mask in the result.

        Returns
        -------
        tuple
            Reconstruction of shape (batch, encoded_time, encoded_channels)
            and indicator of shape (batch, encoded_time, 1). In context mode
            the tuple also includes the reconstruction target and the mask
            aligned to encoded time, or None when no mask was supplied.
        """
        if self.feature_extractor is not None:
            x = self.feature_extractor(x)
            if mask is not None:
                mask = self.feature_extractor.patch_end_values(mask)
        padding = None if mask is None else (mask == 0).unsqueeze(-1)
        signal = x if padding is None else x.masked_fill(padding, 0)
        encoded, _ = self.encoder(signal)
        indicator = self.indicator(encoded)
        if padding is not None:
            indicator = indicator.masked_fill(padding, 0)
        decoded, _ = self.decoder(indicator)
        reconstruction = self.reconstruction(decoded)
        if return_context:
            return reconstruction, indicator, x, mask
        return reconstruction, indicator
