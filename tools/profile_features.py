"""Measure shared feature extraction and LSTM inference on FEMTO1."""
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from benchmarks.datasets.femto import load_femto
from rulforge.data.features import FeatureExtractor
from rulforge.components.direct_regression.architectures.recurrent.lstm import LSTM


def main():
    torch.set_num_threads(2)
    torch.manual_seed(0)
    raw = torch.from_numpy(load_femto()[0][0][:32].copy())
    extractor = FeatureExtractor()
    model = LSTM(2, feature_extractor=extractor).eval()
    features = extractor(raw)
    core = LSTM(features.shape[-1]).eval()
    core.load_state_dict(model.state_dict())

    calls = {
        "unified": lambda: extractor(raw),
        "end_to_end": lambda: model(raw),
        "precomputed": lambda: core(model.norm(features)),
    }
    durations = {name: [] for name in calls}
    with torch.no_grad():
        for call in calls.values():
            for _ in range(12):
                call()
        for _ in range(9):
            for name, call in calls.items():
                start = time.perf_counter()
                for _ in range(100):
                    call()
                durations[name].append((time.perf_counter() - start) * 10)
        prediction_delta = (calls["end_to_end"]() - calls["precomputed"]()).abs().max().item()
    for name, values in durations.items():
        print("{} median {:.4f} ms".format(name, statistics.median(values)))
    print("cached_prediction_delta", prediction_delta)


if __name__ == "__main__":
    main()
