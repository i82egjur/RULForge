"""Pair windows by elapsed steps for enhanced contrastive training."""
from torch.utils.data import DataLoader

from rulforge.data.windows import regression_loaders
from .contrastive_loss import ContrastiveDataset, contrastive_partitions, trajectory_pairs


class EnhancedContrastiveSampling:
    @staticmethod
    def create_contrastive_pairs(unlabeled_windows, max_rul):
        """Construct within-trajectory pairs for the contrastive dataset.

        Parameters
        ----------
        unlabeled_windows : iterable
            Data on the corresponding labelled or unlabelled training path.
        max_rul : float or None
            RUL scale or cap in dataset units, according to the component.
        """
        return trajectory_pairs(unlabeled_windows, lambda _, left, right: float(right - left) / max_rul)

    @staticmethod
    def create_data_loaders(train_pairs, val_pairs, test_windows, test_ruls,
                            x_train, y_train, x_val, y_val, batch_size=64):
        """Package method-specific observations and targets in loaders.

        Parameters
        ----------
        train_pairs : sequence
            Paired observations and their objective targets.
        val_pairs : sequence
            Paired observations and their objective targets.
        test_windows : array-like
            Scored sensor windows of shape (windows, time, channels).
        test_ruls : array-like
            RUL targets aligned with the scored test windows.
        x_train : sequence of array-like
            Chronological training runs, one array of shape (windows, time,
            channels) per unit.
        y_train : sequence of array-like
            Per-run training RUL vectors aligned with the windows, in dataset
            units.
        x_val : sequence of array-like
            Chronological validation runs, one array of shape (windows, time,
            channels) per unit.
        y_val : sequence of array-like
            Per-run validation RUL vectors aligned with the windows, in dataset
            units.
        batch_size : int
            Positive number of examples per batch. Default is ``64``.
        """
        pairs = DataLoader(ContrastiveDataset(train_pairs), batch_size=batch_size, shuffle=True)
        validation_pairs = DataLoader(ContrastiveDataset(val_pairs), batch_size=batch_size)
        train, validation, test = regression_loaders(
            (x_train, y_train), (x_val, y_val), (test_windows, test_ruls), batch_size, eager=False)
        return (train, pairs), (validation, validation_pairs), test

    @staticmethod
    def preprocess_contrastive_object(x_train, y_train, x_val, y_val, x_test, y_test,
batch_size=64, unlabelled=()):
        """Prepare anchor and temporal-pair fitting data.

        Parameters
        ----------
        x_train : sequence of array-like
            Chronological training runs, one array of shape (windows, time,
            channels) per unit.
        y_train : sequence of array-like
            Per-run training RUL vectors aligned with the windows, in dataset
            units.
        x_val : sequence of array-like
            Chronological validation runs, one array of shape (windows, time,
            channels) per unit.
        y_val : sequence of array-like
            Per-run validation RUL vectors aligned with the windows, in dataset
            units.
        x_test : sequence of array-like
            Test runs in evaluation order, each containing windows of shape (time,
            channels).
        y_test : sequence of array-like
            Test RUL targets in dataset units, aligned to windows or terminal
            windows as required by the sampler.
        batch_size : int
            Positive number of examples per batch. Default is ``64``.
        """
        return contrastive_partitions((x_train, y_train), (x_val, y_val), (x_test, y_test), batch_size,
                                      lambda runs, scale, _: EnhancedContrastiveSampling.create_contrastive_pairs(runs, scale),
                                      EnhancedContrastiveSampling.create_data_loaders, unlabelled)


create_contrastive_pairs = EnhancedContrastiveSampling.create_contrastive_pairs
create_data_loaders = EnhancedContrastiveSampling.create_data_loaders
preprocess_contrastive_object = EnhancedContrastiveSampling.preprocess_contrastive_object
