"""Health-indicator extraction and similarity-based RUL estimation."""
import torch
import numpy as np
from rulforge.data.trajectory_windows import extract_windows

class TrajectorySimilarity:
    @staticmethod
    def predict_health_indicator(model, loader, device):
        """Predict health indicator.

        Parameters
        ----------
        model : torch.nn.Module
            Model supplying the forward and representation methods used here.
        loader : iterable or None
            Batches matching the model's sampling contract.
        device : str or torch.device or None
            Execution device. Where auto-selection is supported, None selects
            available CUDA or CPU.
        """
        model.eval()
        H_pred = []
        with torch.no_grad():
            for x_batch, _, mask in loader:
                x_batch = x_batch.to(device)
                mask    = mask.to(device)
                # forward en la parte encoder → obtenemos l_pred
                _, l_pred, _, mask = model(x_batch, mask=mask, return_context=True)
                # l_pred: [B, T, 1] → pásalo a numpy y quita la última dim
                H_pred.extend([seq[valid].cpu().numpy() for seq, valid in zip(l_pred.squeeze(-1), mask)])
        return H_pred

    @staticmethod
    def eval_method_similarity(test_loader, H_train_pred, model):
        """Convert test windows to health indicators and match them against training
        histories.

        Parameters
        ----------
        test_loader : iterable
            Evaluation batches in the model's prediction format.
        H_train_pred : sequence of numpy.ndarray
            Ordered health-indicator histories of complete reference trajectories.
        model : torch.nn.Module
            Model supplying the forward and representation methods used here.
        """
        device = next(model.parameters()).device
        H_test_pred = TrajectorySimilarity.predict_health_indicator(model, test_loader, device)
        H_library = H_train_pred
        T_list     = [h.shape[0] for h in H_library]

        ruls = TrajectorySimilarity.predict_rul(H_test_pred, H_library, T_list, **TrajectorySimilarity._inference_config(model))
        return ruls

    @staticmethod
    def _inference_config(model):
        from rulforge.configs.model_configuration import load_config

        config = getattr(model, "rul_config", None) or load_config("similarity")
        return config["inference"]

    @staticmethod
    def predict_rul(H_test, H_library, T_library, delta_T=None, lam=None, gamma=None, top_k=None):
        """Match observed health-indicator prefixes against completed reference runs.

        Parameters
        ----------
        H_test : sequence of numpy.ndarray
            Observed health-indicator prefixes, one vector per test trajectory.
        H_library : sequence of numpy.ndarray
            Ordered health-indicator histories of complete reference trajectories.
        T_library : sequence of array-like
            Per-trajectory reference durations, in the same units as the matching
            range.
        delta_T : float or None
            Time per acquisition used to turn remaining steps into RUL. None uses
            the similarity preset. Default is ``None``.
        lam : float or None
            Positive scaling of the fitted variance discrepancy in the exponential
            similarity. Default is ``None``.
        gamma : float or None
            Threshold as a fraction of maximum similarity. None uses the similarity
            preset. Default is ``None``.
        top_k : int or None
            Maximum number of reference trajectories to combine. None uses the
            similarity preset. Default is ``None``.

        Returns
        -------
        list of float
            One similarity-weighted point prediction per prefix, with units
            determined by delta_T.

        Notes
        -----
        The best match for each reference minimizes the variance of the pointwise
        difference over equal-length segments. The variance removes a constant
        offset. Selected residual lengths are weighted by exponential similarity.
        """
        if any(value is None for value in (delta_T, lam, gamma, top_k)):
            defaults = TrajectorySimilarity._inference_config(None)
            delta_T = defaults["delta_T"] if delta_T is None else delta_T
            lam = defaults["lam"] if lam is None else lam
            gamma = defaults["gamma"] if gamma is None else gamma
            top_k = defaults["top_k"] if top_k is None else top_k
        rul_preds = []

        for Ht in H_test:
            Tt = Ht.shape[0]
            sims = []
            RULs = []
            for Hj, Tj in zip(H_library, T_library):
                # busca el mejor τ (desplazamiento)
                # limitamos τ para que Tt+τ ≤ Tj
                max_tau = Tj - Tt
                # vectorizamos intento de τ=0..max_tau
                # D(τ) = min_ψ Σ (Ht[i]+ψ - Hj[i+τ])²
                # la ψ óptima es mean(Hj[τ:τ+Tt] - Ht)
                if max_tau < 0:
                    continue
                segments = extract_windows(Hj[:, None], Tt).squeeze(-1)
                Dij = (segments - Ht).var(axis=1)
                tau_star = Dij.argmin()
                D_min = Dij[tau_star]
                # similitud
                sim = np.exp(-D_min / lam)
                sims.append(sim)
                # RUL local
                RULs.append((Tj - Tt - tau_star) * delta_T)

            if not sims:
                rul_preds.append(0.0)
                continue
            sims = np.array(sims)
            # seleccionar los que cumplan sim ≥ γ·max(sim)
            thresh = gamma * sims.max()
            idx = np.where(sims >= thresh)[0]
            # si hay más de top_k, quedarnos solo con las top_k
            if idx.size > top_k:
                idx = idx[sims[idx].argsort()[::-1][:top_k]]
            # ponderar
            num = (sims[idx] * np.array(RULs)[idx]).sum()
            den = sims[idx].sum()
            rul_preds.append(num / den if den>0 else np.mean(RULs))

        return rul_preds

    @staticmethod
    def extract_hi_training(model, train_loader):
        """Extract hi training.

        Parameters
        ----------
        model : torch.nn.Module
            Model supplying the forward and representation methods used here.
        train_loader : iterable
            Training batches in the model's sampling format.
        """
        return TrajectorySimilarity.predict_health_indicator(model, train_loader, next(model.parameters()).device)

    @staticmethod
    def windowed_similarity_predictions(model, partition, device):
        """Match one health-indicator observation per acquisition using complete
        prefixes.

        Parameters
        ----------
        model : torch.nn.Module
            Model supplying the forward and representation methods used here.
        partition : str or None
            Report split name. None uses the dataset metadata or defaults to
            'test'.
        device : str or torch.device or None
            Execution device. Where auto-selection is supported, None selects
            available CUDA or CPU.
        """
        train_x, test_x, test_y = partition
        model.eval()

        def trajectory(windows):
            observations = []
            with torch.no_grad():
                for batch in torch.from_numpy(windows).split(64):
                    _, indicator = model(batch.to(device=device, dtype=next(model.parameters()).dtype))
                    observations.append(indicator[:, -1, 0].cpu().numpy())
            return np.concatenate(observations)

        library = [trajectory(run) for run in train_x]
        histories = [trajectory(run) for run in test_x]
        predictions = TrajectorySimilarity.predict_rul(histories, library, [len(run) for run in library], **TrajectorySimilarity._inference_config(model))
        representations = np.asarray([history[-1] for history in histories]).reshape(-1, 1)
        return dict(y_true=np.concatenate(test_y), y_pred=predictions, representations=representations)


predict_health_indicator = TrajectorySimilarity.predict_health_indicator
eval_method_similarity = TrajectorySimilarity.eval_method_similarity
predict_rul = TrajectorySimilarity.predict_rul
extract_hi_training = TrajectorySimilarity.extract_hi_training
windowed_similarity_predictions = TrajectorySimilarity.windowed_similarity_predictions
