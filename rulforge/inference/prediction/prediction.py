"""Collect forecasts and associated representations from fitted models."""
from functools import partial

import numpy as np
import torch

from rulforge.configs.model_configuration import load_config
from rulforge.architectures.regressors.deterministic.least_squares import fit_latent_readout
from rulforge.inference.distributions import gaussian_moments
from rulforge.training.validation import point_validation_score as point_validation_score


class PredictionRunner:
    @staticmethod
    def predict_batches(method, model, loader, scale, device, official_targets=None):
        """Predict batches.

        Parameters
        ----------
        method : str
            Internal method preset identifier.
        model : torch.nn.Module
            Model supplying the forward and representation methods used here.
        loader : iterable or None
            Batches matching the model's sampling contract.
        scale : float
            Multiplicative factor converting normalized RUL values to their
            original units.
        device : str or torch.device or None
            Execution device. Where auto-selection is supported, None selects
            available CUDA or CPU.
        official_targets : numpy.ndarray or None
            Reference vector in dataset units. Collected targets must align with
            it. Default is ``None``.

        Returns
        -------
        dict
            Original-unit targets and point or probabilistic forecasts, with
            optional latent features and named binary event forecasts.
        """
        runner = PredictionRunner._batch_runner(method)
        return runner(model, loader, scale, device, official_targets)

    @staticmethod
    def _forward(model, x):
        if hasattr(model, "predict_with_representation"):
            output, latent = model.predict_with_representation(x)
            return output, (latent.reshape(x.size(0), -1),)
        return model(x), ()

    @staticmethod
    def _point_batch(model, x, y, device, draws, discriminator_layout=False):
        x = x.to(device)
        if discriminator_layout:
            x = model.discriminator.input_layout(x)
        output, latents = PredictionRunner._forward(model, x)
        point = output[0] if isinstance(output, tuple) else output
        return y, latents, (point.reshape(-1),)

    @staticmethod
    def _siamese_batch(model, x, y, device, draws):
        if isinstance(x, (tuple, list)):
            x, y = x[0], y[0]
        latent = model.embed(x.to(device))
        return y, (latent.reshape(x.size(0), -1),), (model.predict_y(latent).reshape(-1),)

    @staticmethod
    def _gaussian_batch(model, x, y, device, draws, sequential=False):
        output, latents = PredictionRunner._forward(model, x.to(device))
        if sequential:
            latents += (output["mu_p"][:, -1],)
            output = output["mu"][:, -1, 0], output["std"][:, -1, 0]
            y = y[:, -1]
        mean, std = output
        return y, latents, (mean.reshape(-1), std.reshape(-1))

    @staticmethod
    def _sample_batch(model, x, y, device, draws, posterior_mean=False):
        x = x.to(device)
        if posterior_mean:
            prediction, latent, _ = model(x, n_samples=draws, return_latent=True)
            latent = latent.reshape(x.size(0), -1)
        else:
            output = model(x, n_samples=draws)
            latent = output[1].mean(dim=0)
            prediction = output[0] if isinstance(output, tuple) else output
        return y, (latent,), (prediction.reshape(-1, y.numel()),)

    @staticmethod
    def _bayesian_batch(model, x, y, device, draws):
        x = x.to(device)
        if hasattr(model, "predict_components"):
            loc, std, latent = model.predict_components(x, draws)
            latents = (latent.mean(dim=0),)
        else:
            loc, std = model(x, sample=True, n_samples=draws)
            latents = ()
        return y, latents, (loc.reshape(draws, -1), std.reshape(draws, -1))

    @staticmethod
    def _conditional_batch(model, x, y, device, draws):
        loc, std = model.predict_conditionals(x.to(device), draws=draws or 1)
        return y, (), (loc.reshape(loc.size(0), -1), std.reshape(std.size(0), -1))

    @staticmethod
    def _point_result(model, columns, scale, options):
        return dict(y_pred=np.concatenate(columns[0]).astype(np.float64) * scale)

    @staticmethod
    def _gaussian_result(model, columns, scale, options):
        mean, std = (np.concatenate(parts) * scale for parts in columns)
        return dict(distribution=dict(kind="gaussian", mean=mean, std=std))

    @staticmethod
    def _sample_result(model, columns, scale, options):
        samples = np.concatenate(columns[0], axis=1).astype(np.float64) * scale
        return dict(distribution=dict(kind="samples", samples=samples))

    @staticmethod
    def _mixture_result(model, columns, scale, options, conditional=False):
        loc, std = (np.concatenate(parts, axis=1).astype(np.float64) * scale for parts in columns)
        result = dict(distribution=dict(kind="gaussian_mixture", loc=loc, scale=std))
        if conditional:
            convention = options.get("variance_convention", "population")
            moments = gaussian_moments(loc, std, convention)
            mean = moments.pop("mean")
            if len(loc) == 1:
                result["distribution"] = dict(kind="gaussian", mean=mean, std=std[0])
            result.update(y_pred=mean, uncertainty=dict(moments, variance_convention=convention))
            count = options.get("predictive_samples", 0)
            if count:
                indexes = np.arange(loc.shape[1])
                members = np.random.randint(len(loc), size=(count, len(indexes)))
                result["predictive_samples"] = np.random.normal(loc[members, indexes], std[members, indexes])
        return result

    @staticmethod
    def _collect_batches(model, loader, scale, device, official_targets=None, *,
                         batch, summarize, draw_preset=None, set_eval=True):
        options = getattr(model, "rul_config", {}).get("inference", {})
        draws = options.get("draws")
        targets, representations, columns = [], [], []
        if set_eval:
            model.to(device).eval()
        with torch.no_grad():
            if draws is None and draw_preset is not None:
                draws = load_config(draw_preset)["inference"]["draws"]
            for x, y, *_ in loader:
                target, latents, output = batch(model, x, y, device, draws)
                targets.append(target.cpu().numpy().reshape(-1))
                representations.extend(latent.cpu().numpy() for latent in latents)
                if not columns:
                    columns = [[] for _ in output]
                for column, value in zip(columns, output):
                    column.append(value.cpu().numpy())
        if not targets:
            raise ValueError("Evaluation loader has no targets")
        targets = np.concatenate(targets).astype(np.float64) * scale
        if official_targets is not None:
            if targets.shape != official_targets.shape or not np.allclose(targets, official_targets, atol=1e-4):
                raise ValueError("Evaluation samples do not match the official terminal RULs")
            targets = official_targets
        result = dict(y_true=targets, representations=np.concatenate(representations) if representations else None)
        result.update(summarize(model, columns, scale, options))
        return result

    @staticmethod
    def _batch_runner(prediction):
        if prediction == "gan":
            batch, result = partial(PredictionRunner._point_batch, discriminator_layout=True), PredictionRunner._point_result
        elif prediction == "siamese":
            batch, result = PredictionRunner._siamese_batch, PredictionRunner._point_result
        elif prediction in ("gaussian", "temporal_loss", "sam_svae"):
            batch = partial(PredictionRunner._gaussian_batch, sequential=prediction == "sam_svae")
            result = PredictionRunner._gaussian_result
        elif prediction in ("rvae", "koopman_vae", "rve"):
            return partial(PredictionRunner._collect_batches, batch=partial(PredictionRunner._sample_batch, posterior_mean=prediction == "rve"),
                           summarize=PredictionRunner._sample_result, draw_preset=prediction)
        elif prediction == "bayesian_lstm":
            return partial(PredictionRunner._collect_batches, batch=PredictionRunner._bayesian_batch, summarize=PredictionRunner._mixture_result, draw_preset=prediction)
        elif prediction == "conditional_gaussian":
            return partial(PredictionRunner._collect_batches, batch=PredictionRunner._conditional_batch,
                           summarize=partial(PredictionRunner._mixture_result, conditional=True), set_eval=False)
        else:
            batch, result = PredictionRunner._point_batch, PredictionRunner._point_result
        return partial(PredictionRunner._collect_batches, batch=batch, summarize=result)

    @staticmethod
    def koopman_predictions(model, train_loader, test_loader, device, return_representation=False):

        """Compute koopman predictions.

        Parameters
        ----------
        model : torch.nn.Module
            Model supplying the forward and representation methods used here.
        train_loader : iterable
            Training batches in the model's sampling format.
        test_loader : iterable
            Evaluation batches in the model's prediction format.
        device : str or torch.device or None
            Execution device. Where auto-selection is supported, None selects
            available CUDA or CPU.
        return_representation : bool
            Include latent representations with forecasts. Default is ``False``.

        Returns
        -------
        tuple of numpy.ndarray
            Vectors of predictions and targets, plus the test encodings if
            requested.
        """
        model.to(device).eval()

        def collect_latents(loader):
            latents, ruls = [], []
            with torch.no_grad():
                for batch in loader:
                    if isinstance(batch, dict):
                        x = batch['x0'].float().to(device)  # (batch, seq_len, n_features)
                        y = batch['RUL']
                    else:
                        x, y = batch
                        x = x.float().to(device)
                        x = x.unsqueeze(0)
                        y = y.reshape(-1)

                    latents.append(model.encode(x).cpu())
                    ruls.append(y.cpu().reshape(-1))

            return torch.cat(latents), torch.cat(ruls)

        train_obs, train_rul = collect_latents(train_loader)
        weight, intercept = fit_latent_readout(train_obs, train_rul)
        test_obs, test_rul = collect_latents(test_loader)

        result = (test_obs.mv(weight) + intercept).numpy(), test_rul.numpy()
        return (*result, test_obs.numpy()) if return_representation else result

    @staticmethod
    def label_scale(value):
        """Resolve the scale from a scalar or structured loader setting.

        Parameters
        ----------
        value : float or sequence or None
            Normalization scale returned by the sampler.

        Returns
        -------
        float
            Scalar label scale. A sequence supplies its first entry. None gives
            1.0.
        """
        if value is None:
            return 1.0
        if isinstance(value, (tuple, list)):
            value = value[0]
        return float(value)

    @staticmethod
    def prediction_inputs(method, test_loader, model, train_loader, scale, device, val=False):
        """Collect predictions and optional representations using the native
        evaluation contract.

        Parameters
        ----------
        method : str
            Internal method preset identifier.
        test_loader : iterable
            Evaluation batches in the model's prediction format.
        model : torch.nn.Module
            Model supplying the forward and representation methods used here.
        train_loader : iterable
            Training batches in the model's sampling format.
        scale : float
            Multiplicative factor converting normalized RUL values to their
            original units.
        device : str or torch.device or None
            Execution device. Where auto-selection is supported, None selects
            available CUDA or CPU.
        val : bool
            Select the validation-specific loader when required by the preset.
            Default is ``False``.

        Returns
        -------
        dict
            Inputs for the evaluator in the preset's native prediction format.
        """
        predict = PredictionRunner.resolve_prediction(method, getattr(model, "rul_config", None))
        return predict(model, test_loader, train_loader, scale, device, val)

    @staticmethod
    def _similarity_inputs(model, test_loader, train_loader, scale, device, val):
        from ..similarity import eval_method_similarity, extract_hi_training, windowed_similarity_predictions

        if isinstance(test_loader, tuple) and len(test_loader) == 3:
            return windowed_similarity_predictions(model, test_loader, device)
        predictions = eval_method_similarity(test_loader, extract_hi_training(model, train_loader), model=model)
        targets = [run[mask][-1].item() for _, labels, masks in test_loader
                   for run, mask in zip(labels, masks)]
        return dict(y_true=np.asarray(targets) * scale, y_pred=predictions)

    @staticmethod
    def _koopman_inputs(model, test_loader, train_loader, scale, device, val):
        if val:
            test_loader = test_loader[1]
        reference = getattr(train_loader[0], "labelled_reference", train_loader[0])
        prediction, target, latent = PredictionRunner.koopman_predictions(model, reference, test_loader, device,
                                                         return_representation=True)
        return dict(y_true=np.asarray(target) * scale, y_pred=np.asarray(prediction) * scale,
                    representations=latent)

    @staticmethod
    def _loader_inputs(model, test_loader, train_loader, scale, device, val, *, predict, graph_batch_size, index):
        if graph_batch_size is not None:
            from rulforge.data.sampling.gnn_preprocess import graph_loader

            test_loader = graph_loader(test_loader["samples"], test_loader["labels"], batch_size=graph_batch_size)
        if index is not None and isinstance(test_loader, (tuple, list)) and len(test_loader) == 2:
            test_loader = test_loader[index]
        return predict(model, test_loader, scale, device)

    @staticmethod
    def resolve_prediction(method, config):
        """Resolve the sampler and forecast contracts for a predefined method."""
        profile = config.get("training", {}) if config is not None else {}
        if method is not None and not profile:
            profile = load_config(method)["training"]
        prediction = profile.get("prediction", method)
        if prediction == "similarity":
            predict = PredictionRunner._similarity_inputs
        elif prediction == "kidm":
            predict = PredictionRunner._koopman_inputs
        else:
            graph_batch_size = None
            if profile.get("sampling") == "graph":
                graph_config = config if config is not None else load_config(method)
                graph_batch_size = graph_config["evaluation_batch_size"]
            index = {"first": 0, "second": 1}.get(profile.get("validation_loader"))
            predict = partial(PredictionRunner._loader_inputs, predict=PredictionRunner._batch_runner(prediction),
                              graph_batch_size=graph_batch_size, index=index)

        def collect(model, test_loader, train_loader, scale, device, validation):
            return predict(model, test_loader, train_loader, PredictionRunner.label_scale(scale), device, validation)

        return collect


predict_batches = PredictionRunner.predict_batches
koopman_predictions = PredictionRunner.koopman_predictions
label_scale = PredictionRunner.label_scale
prediction_inputs = PredictionRunner.prediction_inputs
resolve_prediction = PredictionRunner.resolve_prediction
