# Packaging and compatibility

The normal source install uses `python -m pip install .`. The PEP 517 build
backend is setuptools, with version markers that retain the legacy build
tool range. Runtime requirements are NumPy, SciPy, PyTorch and scikit-learn.
The `docs`, `test` and `quantum` extras declare documentation tools,
reader test dependencies and TorchQuantum. The source distribution
includes the documentation requirements used by setup.py, the citation,
and the existing CeRULEo notice. A wheel built from the source distribution
contained the same attribution and no raw datasets.

## Verification environments

| Target | Evidence |
| --- | --- |
| Python 3.7.12 and PyTorch 1.0.1 | The legacy CPU suite, FD001 and checkpoint tests ran in the existing k40 environment. The wheel was also installed into a separate legacy virtual environment that reads its preinstalled dependencies. |
| Python 3.13.13 and PyTorch 2.15.0+cpu | The project built and installed in a separate virtual environment using the existing modern dependencies. `pip check` passed. The installed API smoke and documentation example checks run outside the checkout. |
| Python 3.11 and PyTorch 2.15.0+cpu | Proposed minimum for actively maintained modern Python. The hosted matrix is prepared. |
| Python 3.9 and PyTorch 2.6.0 CPU | Compatibility probe in the hosted matrix. Python 3.9 has reached end of life and local support has not been established. |
| CUDA and TorchQuantum | The driver and optional backend were unavailable for validation in this environment. |

The local installs used `--no-build-isolation --no-deps` because shell
network access prevented dependency resolution. The hosted modern workflow
uses the normal isolated install with the CPU PyTorch wheel and test extra.
The legacy inherited environment has pre-existing TensorFlow, TensorBoard,
NumPy, SciPy, estimator and protobuf conflicts reported by `pip check`.
The RULForge installed smoke is independent of those libraries.

Modern PyTorch uses complex FFT and STFT APIs while the k40 code path retains
the original real-imaginary pair operations and the same normalization.
Modern NumPy uses `trapezoid` with the original sample axes. Trusted
checkpoint restore explicitly retains the Python metadata needed by
survival and trajectory matching on current PyTorch.

Python metadata retains the legacy installation target. The two untested
modern matrix combinations and standalone numpydoc validation require hosted
CI. [Python version status](https://devguide.python.org/versions/)
[PyTorch CPU wheel index](https://download.pytorch.org/whl/cpu/torch/)
