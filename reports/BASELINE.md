# Release integration baseline

Integration started at `fd994d4737ab33cf3339a93c0c9488a26aa118a4` on
`refactor/release-integration` with a clean working tree. GitHub returned
`594f6670bebf0e1c730bfcf8a3df72acfd042dbb` for `main` and
`b4d3642ead976c00fc2262bbff16efb65689e3ad` for `gh-pages`. The two
historical release branches and the integration branch exist locally.
GitHub branch search found none of their three ref names.

## Environment

- Host `tesla-k40`. Activated `k40` with the supplied Conda commands.
  Python 3.7.12, PyTorch 1.0.1, NumPy 1.19.2, SciPy 1.6.2 and
  scikit-learn 1.0.2. The baseline suite ran 141 tests with four skips.
- `torch.cuda.is_available()` returned false and `nvidia-smi` could
  not communicate with the driver. FD001 work used CPU and ran sequentially.
- An existing isolated Python 3.13.13 environment supplied PyTorch
  2.15.0+cpu, NumPy 2.5.5, Sphinx 8.2.3 and Lumina 2.19.1.
- The FD001 files were available under `~/dataset/CMAPSS`. The smoke
  protocol uses seed 7, one epoch, 30 time steps, 14 sensors, training
  assets 1–70, validation assets 71–90, and the 100 official test assets.
  SSL uses an additional disjoint unlabelled partition, assets 91–100.

## Documentation inventory at fd994d4

A fresh Sphinx build succeeded. The signature audit measured its rendered
fields against the live package. It found 628 missing constructor parameters
across 54 constructor pages, 45 parameterized constructors with no rendered
parameter fields, and 114 value-returning callables without a Returns field.
Across all audited signatures, 811 parameters were missing and 96 pages had
at least one issue. This confirms the scale of the previous estimates.
Fifty public classes had at least one member with a required Returns
omission. Constructors need Parameters when they take arguments. Returns
checks apply to functions and methods that return a value.

## Benchmark evidence

The earlier release's one-epoch FD001 results at
`e6d34b96f2cb14de3f48b826972b12740fa2afa9` reported RMSE of 25.4764
for LSTM, 84.1283 for Gaussian LSTM, 25.0751 for AE, and 22.0391 for SSL.
The source is `~/agents/rulforge_release/reports/benchmark-results-prior-run.csv`.
Original preset evidence is archived in that agent's
`reports/historical/reports/v0.1/fd001-preset-evidence.jsonl`. That JSONL contains 41 passing preset smoke cases with configuration, tensor and forecast evidence.
The integration reruns and their deltas are in REGRESSION_RESULTS.csv.
