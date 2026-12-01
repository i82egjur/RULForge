class LabelledAndUnlabelled:
    """Iterate labelled and unlabelled sequence batches together.

    Parameters
    ----------
    labelled : iterable
        Data on the corresponding labelled or unlabelled training path.
    unlabelled : iterable
        Data on the corresponding labelled or unlabelled training path.
    """
    def __init__(self, labelled, unlabelled):
        """See the class documentation for initialization parameters."""
        self.labelled, self.unlabelled = labelled, unlabelled

    def __iter__(self):
        """Iterate over the configured batches or observations."""
        unlabelled = iter(self.unlabelled) if self.unlabelled is not None else None
        for x, y in self.labelled:
            if unlabelled is None:
                yield x, y, None
                continue
            try:
                auxiliary = next(unlabelled)
            except StopIteration:
                unlabelled = iter(self.unlabelled)
                auxiliary = next(unlabelled)
            yield x, y, auxiliary[0] if isinstance(auxiliary, (tuple, list)) else auxiliary
