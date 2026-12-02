from importlib import import_module
from ..partitions import SensorPartitions
from .loader_partitions import LoaderPartitions


class SamplingRegistry:
    @staticmethod
    def build_sampling(name, config, data, batch_size=None, seed_offset=0):
        """Resolve a sampling strategy that converts sensor partitions to loader
        partitions.

        Parameters
        ----------
        name : str
            Registered component name.
        config : mapping
            Resolved configuration containing the options for this operation.
        data : rulforge.data.SensorPartitions or rulforge.data.sampling.loader_partitions.LoaderPartitions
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
        construct = getattr(import_module(module), function)
        options = dict(config.get("preprocessing", {}),
                       batch_size=config["batch_size"] if batch_size is None else batch_size)
        if config.get("training", {}).get("builder") in ("catalog_model", "gaussian_rul", "component_predictor"):
            options["evaluation_batch_size"] = config["evaluation_batch_size"]
        if isinstance(data, SensorPartitions):
            if data.pretraining is not None and config["training"].get("protocol") != "window_reconstruction":
                if name not in ("contrastive_enhanced", "rbm", "cvae", "sam_svae", "rvae",
                                "koopman_vae", "kidm", "gan"):
                    raise ValueError("This method does not accept a separate unlabelled training stream")
                options["unlabelled"] = data.pretraining
            if data.training_censored is not None:
                if name not in ("rvae", "koopman_vae", "gan"):
                    raise ValueError("This method does not accept explicit censoring masks")
                options["censored_masks"] = data.training_censored
            if name == "gan":
                options["validation_labels_known"] = data.validation_labels_known
            if name == "preprocessing_similarity":
                shared = data.shared_validation_runs
                options["shared_validation_runs"] = data.validation_labels_known if shared is None else shared
        if "seed" in options:
            options["seed"] += seed_offset

        def sample(partitions):
            if isinstance(partitions, LoaderPartitions):
                return partitions
            test_x, test_y = partitions.test
            if name == "preprocessing_similarity":
                test_y = [target[-1:] for target in test_y]
            else:
                test_x = [run[-1:] if len(labels) == 1 else run for run, labels in zip(test_x, test_y)]
            prepared_options = dict(options)
            if name == "gan" and partitions.validation_metadata is not None:
                prepared_options["times_val"] = partitions.validation_metadata.timestamps
            result = LoaderPartitions(*construct(*partitions.train, *partitions.validation,
                                                 test_x, test_y, **prepared_options))
            if config["training"].get("protocol") == "window_reconstruction":
                from .lstm import unlabelled_batches

                result.pretraining = unlabelled_batches(
                    partitions.pretraining if partitions.pretraining is not None else partitions.train[0],
                    result.train.dataset.x.shape[1:],
                    batch_size=options["batch_size"], exponential_smoothing=options["exponential_smoothing"],
                    smoothing_span=options["smoothing_span"])
            if name == "preprocessing_similarity":
                train_x, _ = partitions.train
                val_x, val_y = partitions.validation
                result.prediction_validation = (train_x, val_x, [labels[-1:] for labels in val_y])
            return result

        return sample


SAMPLING = {
    'contrastive_enhanced': 'rulforge.components.representation_learning.metric_learning.sampling.contrastive_enhanced.preprocess_contrastive_object',
    'contrastive_loss': 'rulforge.components.representation_learning.metric_learning.sampling.contrastive_loss.preprocess_contrastive_loss',
    'cvae': 'rulforge.data.sampling.cvae.preprocess_contrastive',
    'gan': 'rulforge.components.representation_learning.generative.adversarial.sampling.preprocess_gan',
    'graph': 'rulforge.data.sampling.gnn_preprocess.preprocessing_fcstgnn',
    'kidm': 'rulforge.data.sampling.koopman.preprocess_koopman',
    'koopman_vae': 'rulforge.data.sampling.koopman_vae.preprocess_koopman',
    'lstm': 'rulforge.data.sampling.lstm.preprocess_lstm',
    'preprocessing_similarity': 'rulforge.data.sampling.preprocessing_similarity.preprocess_windowed_similarity',
    'rbm': 'rulforge.components.representation_learning.paired_windows.preprocessing_rbm',
    'rvae': 'rulforge.data.sampling.rvae.preprocess_rvae',
    'sam_svae': 'rulforge.data.sampling.sam_svae.preprocess_samsvae',
    'siamese': 'rulforge.components.representation_learning.metric_learning.sampling.siamese.preprocessing_siamese',
}
build_sampling = SamplingRegistry.build_sampling
