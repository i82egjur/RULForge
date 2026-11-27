# RULForge

Train and compare remaining useful life models on run-to-failure sensor data. The repository uses Python 3.7.12 and PyTorch 1.0.1 in the `k40` environment. Run examples from the repository root with the datasets already present. Set `RUL_DATASETS_DATA_ROOT` if the local dataset directory differs from the reader's default.

## Train and evaluate

```python
from rulforge import experiment

run = experiment("stacked-lstm-mlp", "FD001", overrides={"epochs": 1})
run.fit()
```

The one-epoch override is for a quick run. Omit it to reproduce the preset's epoch limit. For FEMTO1, the experiment applies the bearing feature extractor and uses the dataset's official test targets.

```python
from rulforge import experiment

run = experiment("lstm", "FEMTO1", overrides={"epochs": 1})
run.fit()
predictions = run.predict()
report = run.evaluate(prediction=predictions, metrics=["rmse", "phm2012_score", "crps"])
print(report["metrics"])
```

The report contains a value, status, and reason for each requested metric. An unavailable value is `None` in Python and `null` in JSON. Call `run.evaluate()` to use the preset's metric selection, which defaults to all metrics. Supply `output_path="femto-evaluation.json"` to write a strict JSON report to a new path.

## Discover and configure

Use `available_models()` for canonical predefined families and
`model_catalog("rvae")` for selectable variants. For example,
`load_config("rvae", "FD001", variant="latent-kl-readout")` resolves the
same configuration as the historical `rvae_nahuel` identifier.

Use `experiment("modular", ...)` to choose an encoder and readout
independently. [Getting Started](docs/getting-started.rst) has runnable
supervised and reconstruction examples, including head replacement and
encoder freezing. See the [architecture guide](docs/architectures/index.rst),
[loss catalog](docs/losses/index.rst) and [model catalog](docs/catalogs/models.rst)
for component contracts, predefined configurations and aliases.

```python
from rulforge import available_architectures, available_losses, available_methods, available_metrics, load_config

print(available_methods())
print(available_architectures("encoder"))
print(available_architectures("regressor"))
print(available_losses())
print(available_metrics())
print(load_config("lstm", "FD001")["architectures"])
```

Pass a mapping or a JSON file path as `overrides`. Override only the keys you want to change. This example changes the learning rate and batch size, replaces the encoder and regressor, and trains with MAE.

```python
from rulforge import experiment

run = experiment("lstm", "FD001", overrides={
    "epochs": 1,
    "lr": 0.0005,
    "batch_size": 64,
    "architectures": {
        "encoder": {"name": "bidirectional_lstm", "hyperparameters": {"hidden_dim": 16}},
        "regressor": {"name": "mlp_vector", "hyperparameters": {
            "hidden_dims": [32, 8], "activation": "tanh", "dropout": 0.1,
        }},
    },
    "losses": {"supervised": "mae"},
})
run.fit()
```

With `hidden_dims=[]`, an MLP consists of one affine layer. Use `mlp_vector` for scalar predictions shaped `[batch]` and `mlp` for `[batch, 1]`. Use the preset's encoder and regressor contracts when choosing replacements, especially for probabilistic methods.

## Score predictions and restore weights

```python
from rulforge import evaluate_predictions, experiment, load_model

metrics = evaluate_predictions([10, 25], [11, 23], metrics=["rmse", "crps"])

run = experiment("lstm", "FD001", overrides={"epochs": 1}, device="cpu")
run.fit()
run.save_checkpoint("fd001-lstm.pt")
restored = load_model("fd001-lstm.pt", device="cpu")
predictions = restored.predict()
```

Checkpoints store weights, parameter trainability, stage history, and the resolved experiment settings. Restoring a preset uses the original dataset to rebuild its input pipeline. Supply the same partitions or custom components when the original experiment used them. Load trusted checkpoint files only. A checkpoint supports inference and stage state restoration. A new fitting call creates optimizers.

## Extend a recurrent experiment

A custom vector encoder declares its `output_size` and `output_kind`. It receives a batch shaped `[batch, time, channels]`. The custom regressor receives its vector and returns one number per window. A point loss accepts two matching vectors and returns a scalar tensor.

```python
from torch import nn
from rulforge import experiment

class MeanEncoder(nn.Module):
    output_size = 14
    output_kind = "vector"

    def forward(self, windows):
        return windows.mean(dim=1)

def absolute_error(prediction, target):
    return (prediction - target).abs().mean()

run = experiment("lstm", "FD001", overrides={"epochs": 1},
                 encoder=MeanEncoder(), regressor=nn.Linear(14, 1), loss=absolute_error)
run.fit()
```

For custom training lifecycles, supply `trainer_class` as a subclass of `rulforge.trainers.BaseTrainer`. Advanced methods have their own input and objective contracts. You can also compose a trainer directly from modules, a loss, and a stage plan.

## Command line

```sh
python -m rulforge list models
python -m rulforge list methods
python -m rulforge list protocols
python -m rulforge list architectures
python -m rulforge train --method lstm --dataset FD001 --epochs 1 --device cpu --metrics rmse nasa_score --report fd001-report.json
python -m rulforge train --help
```

The public interface and extension boundaries are documented in [the API review](reports/public_api.md). The historical censoring sweep remains available through `python -m tools.censoring_sweep`.

## CeRULEo catalog

Use `experiment("CNLSTM", "FD001")` or any of the other seven CeRULEo
presets listed in the [integration report](reports/ceruleo_integration.md).
MultiTaskRUL adds a near-term failure probability alongside the RUL forecast.
XCM also exposes a single-window explanation.
