class EpochBatches:
    """Pair each labelled batch with a censored batch when available.

    Parameters
    ----------
    labelled : iterable
        Data on the corresponding labelled or unlabelled training path.
    censored : iterable or torch.Tensor
        Censored data stream or Boolean observation mask for the corresponding
        training operation.
    """
    def __init__(self, labelled, censored):
        """See the class documentation for initialization parameters."""
        self.labelled, self.censored = labelled, censored

    def __iter__(self):
        """Iterate over the configured batches or observations."""
        yield from self.labelled
        if self.censored is not None:
            yield from self.censored
