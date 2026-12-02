from torch import nn


class ConditionedOperator(nn.Sequential):
    """Map degradation controls to parameters for a Koopman operator.

    Parameters
    ----------
    input_dim : int
        Width of each input feature vector.
    hidden_dim : int
        Width of the hidden representation. Default is ``128``.

    Notes
    -----
    The forward input has shape (..., input_dim). The output has shape
    (..., input_dim * input_dim). Each final axis contains the flattened
    coefficients of an input_dim by input_dim transition operator.
    """
    def __init__(self, input_dim, hidden_dim=128):
        """See the class documentation for initialization parameters."""
        super().__init__(nn.Linear(input_dim, hidden_dim), nn.SELU(inplace=True),
                         nn.Linear(hidden_dim, hidden_dim), nn.SELU(inplace=True),
                         nn.Linear(hidden_dim, hidden_dim), nn.SELU(inplace=True),
                         nn.Linear(hidden_dim, input_dim * input_dim))
