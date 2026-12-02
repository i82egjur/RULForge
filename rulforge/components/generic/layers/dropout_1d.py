from torch import nn


class Dropout1dCompat(nn.Dropout2d):
    """Drop whole input channels independently during training.

    Parameters
    ----------
    p : float, default=0.5
        Channel drop probability in [0, 1].
    inplace : bool, default=False
        Write the result into the input storage when enabled.

    Notes
    -----
    Add a singleton spatial axis to use the spatial dropout implementation
    in PyTorch 1.0.1, then remove that axis.
    """
    def forward(self, x):
        # (B, C, T) -> (B, C, T, 1)
        """Apply channel dropout to a time series without changing its shape.

        Parameters
        ----------
        x : torch.Tensor
            Floating channel-first sequences of shape (batch, channels, time).

        Returns
        -------
        torch.Tensor
            Tensor of shape (batch, channels, time).
        """
        x = x.unsqueeze(-1)
        x = super().forward(x)
        return x.squeeze(-1)
