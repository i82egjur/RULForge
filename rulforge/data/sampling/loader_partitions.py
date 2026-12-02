"""Construct methodology-specific batches from the existing dataset partitions."""

from dataclasses import dataclass
from .gnn_preprocess import graph_loader


@dataclass
class LoaderPartitions:
    """Hold method-specific loaders and the scale for returning RUL to dataset
    units.

    Parameters
    ----------
    train : object
        Method-specific loader or raw data slot for this split.
    validation : object
        Method-specific loader or raw data slot for this split.
    test : object
        Method-specific loader or raw data slot for this split.
    scale : object
        Multiplicative factor converting normalized RUL values to their
        original units. Default is ``None``.
    training_batches : object
        Additional train or validation batches for methods that retain raw
        split objects for prediction. Default is ``None``.
    validation_batches : object
        Additional train or validation batches for methods that retain raw
        split objects for prediction. Default is ``None``.
    prediction_validation : object
        Optional validation input stream dedicated to prediction. Default is
        ``None``.
    pretraining : iterable or None
        Optional input-only batches for modular reconstruction.
    """
    train: object
    validation: object
    test: object
    scale: object = None
    training_batches: object = None
    validation_batches: object = None
    prediction_validation: object = None
    pretraining: object = None

    @staticmethod
    def graph_batches(partitions, batch_size):
        """Attach batched graph loaders for training and validation.

        Parameters
        ----------
        partitions : rulforge.data.SensorPartitions or None
            Pre-windowed trajectory splits. For a named dataset, any embedded
            dataset identifier must agree.
        batch_size : int
            Positive number of examples per batch.
        """
        partitions.training_batches, partitions.validation_batches = (
            graph_loader(split["samples"], split["labels"], batch_size)
            for split in (partitions.train, partitions.validation))


graph_batches = LoaderPartitions.graph_batches
