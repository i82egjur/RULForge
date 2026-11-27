"""Construct methodology-specific batches from the existing dataset partitions."""
from dataclasses import dataclass
from importlib import import_module

from rulforge.data.partitions import SensorPartitions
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


def build_sampling(name, config, data, batch_size=None, seed_offset=0):
    """Resolve a sampling strategy that converts sensor partitions to loader
    partitions.

    Parameters
    ----------
    name : str
        Registered component name.
    config : mapping
        Resolved configuration containing the options for this operation.
    data : rulforge.data.SensorPartitions or rulforge.trainers.LoaderPartitions
        Data whose censoring and label metadata determine the relevant sampler
        options.
    batch_size : int or None
        Positive number of examples per batch. Default is ``None``.
    seed_offset : int
        Amount added to the configured sampler seed. Default is ``0``.

    Returns
    -------
    callable
        Function mapping sensor partitions to method-specific loader
        partitions.
    """
    try:
        entry = SAMPLING[name]
    except KeyError:
        raise ValueError("Unknown training.sampling {!r}. Available: {}".format(name, ", ".join(sorted(SAMPLING)))) from None
    module, function = entry.rsplit(".", 1)
    construct = getattr(import_module("." + module, __name__), function)
    options = dict(config.get("preprocessing", {}),
                   batch_size=config["batch_size"] if batch_size is None else batch_size)
    if config.get("training", {}).get("builder") in ("catalog_model", "gaussian_rul", "component_predictor"):
        options["evaluation_batch_size"] = config["evaluation_batch_size"]
    if isinstance(data, SensorPartitions):
        if data.censored_proportion is not None:
            options["censored_prop"] = data.censored_proportion
        if name == "gan":
            options["validation_labels_known"] = data.validation_labels_known
        if name == "preprocessing_similarity":
            options["shared_validation_runs"] = data.validation_labels_known
    if "seed" in options:
        options["seed"] += seed_offset

    def sample(partitions):
        if isinstance(partitions, LoaderPartitions):
            return partitions
        result = LoaderPartitions(*construct(*partitions.train, *partitions.validation,
                                             *partitions.test, **options))
        if config["training"].get("protocol") == "window_reconstruction":
            from .lstm import unlabelled_batches

            result.pretraining = unlabelled_batches(
                partitions.pretraining, result.train.dataset.x.shape[1:],
                batch_size=options["batch_size"], exponential_smoothing=options["exponential_smoothing"],
                smoothing_span=options["smoothing_span"])
        if name == "preprocessing_similarity":
            train_x, _ = partitions.train
            val_x, val_y = partitions.validation
            result.prediction_validation = (train_x, val_x, [labels[-1:] for labels in val_y])
        return result

    return sample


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


SAMPLING = {
    'contrastive_enhanced': 'contrastive_enhanced.preprocess_contrastive_object',
    'contrastive_loss': 'contrastive_loss.preprocess_contrastive_loss',
    'cvae': 'cvae.preprocess_contrastive',
    'gan': 'gan.preprocess_gan',
    'graph': 'gnn_preprocess.preprocessing_fcstgnn',
    'koopman': 'koopman.preprocess_koopman',
    'koopman_vae': 'koopman_vae.preprocess_koopman',
    'lstm': 'lstm.preprocess_lstm',
    'new_proposal': 'new_proposal.preprocessing_proposal',
    'preprocessing_similarity': 'preprocessing_similarity.preprocess_windowed_similarity',
    'rbm': 'rbm.preprocessing_rbm',
    'rvae': 'rvae.preprocess_rvae',
    'sam_svae': 'sam_svae.preprocess_samsvae',
    'siamese': 'siamese.preprocessing_siamese',
    'temporal_loss': 'temporal_loss.preprocess_temporal_loss',
}
