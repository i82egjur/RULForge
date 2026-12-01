from rulforge.components.generic.projectors.base import BaseProjector

class Flatten(BaseProjector):
    """Flatten all nonbatch axes into one feature vector.

    Parameters
    ----------
    output_size : int or None
        Declared flattened width for composition checks.
    """
    input_kind = ("vector", "sequence", "sampled_sequence", "channel_first_sequence",
                  "transformer_vector", "graph_nodes", "feature_map")
    output_kind = "vector"

    def __init__(self, output_size=None):
        super().__init__()
        self.output_size = output_size

    def forward(self, x):
        """Flatten all axes after the batch axis.

        Parameters
        ----------
        x : torch.Tensor
            Batched tensor with one or more nonbatch axes.

        Returns
        -------
        torch.Tensor
            Flattened representation with shape (batch, features).
        """
        return x.contiguous().view(x.size(0), -1)
