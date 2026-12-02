"""Prepare prediction windows using the fitted preprocessing settings."""

from torch.utils.data import DataLoader

from rulforge.data.windows import WindowDataset, normalized_windows


def prediction_loader(config, runs, targets, scale, *, batched=True):
    runs = [run[-1:] if len(target) == 1 else run for run, target in zip(runs, targets)]
    options = config.get("preprocessing", {})
    windows, labels = normalized_windows(
        runs, targets, scale, exponential_smoothing=options.get("exponential_smoothing", False),
        smoothing_span=options.get("smoothing_span", 40))
    data = WindowDataset(windows, labels)
    return DataLoader(data, batch_size=config["evaluation_batch_size"]) if batched else data
