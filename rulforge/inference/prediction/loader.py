"""Prepare prediction data without rebuilding or resampling training streams."""
import numpy as np
from torch.utils.data import DataLoader

from rulforge.data.windows import WindowDataset, normalized_windows
from .prediction import label_scale


class PredictionLoader:
    @staticmethod
    def prediction_loader(trainer, runs, targets):
        config = trainer.hyperparameters
        profile = config["training"]
        sampling = profile["sampling"]
        scale = label_scale(trainer.loaders.scale)
        if sampling == "preprocessing_similarity":
            return trainer.data.train[0], runs, [target[-1:] for target in targets]
        if sampling == "sam_svae":
            runs = [run[-1:] for run in runs]
            steps = np.arange(runs[0].shape[1] - 1, -1, -1, dtype=np.float32)
            targets = [target[-1:] if target.ndim == 2 else target[-1:] + steps[None, :]
                       for target in targets]
        else:
            runs = [run[-1:] if len(target) == 1 else run for run, target in zip(runs, targets)]
        if sampling == "graph":
            return {"samples": np.concatenate(runs), "labels": np.concatenate(targets) / scale}
        options = config.get("preprocessing", {})
        windows, labels = normalized_windows(
            runs, targets, scale, exponential_smoothing=options.get("exponential_smoothing", False),
            smoothing_span=options.get("smoothing_span", 40))
        if sampling == "kidm":
            # KIDM's evaluation path consumes one window and target at a time.
            return WindowDataset(windows, labels)
        return DataLoader(WindowDataset(windows, labels), batch_size=config["evaluation_batch_size"])


prediction_loader = PredictionLoader.prediction_loader
