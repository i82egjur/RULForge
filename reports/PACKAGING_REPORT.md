# Packaging and installation

Use `python -m pip install .` in an isolated environment. Select the CPU
PyTorch distribution for the platform first for CPU execution. The only
documented use of `--no-deps --no-build-isolation` is the preconfigured
Python 3.7 experimental workflow. Quickstart and FD001 examples can be
downloaded and run from outside the checkout.
[PyTorch installation selector](https://pytorch.org/get-started/locally/)

## Dependency floors

| Dependency | Declared minimum | Usage reviewed |
| --- | --- | --- |
| NumPy | 1.19.2 | Ordered sensor arrays, percentile and event operations, and independent random generators in examples. Window extraction and trapezoidal integration have version fallbacks. |
| SciPy | 1.6.2 | Normal CDF and inverse CDF, log-sum-exp, gamma-family functions, quadrature and band-pass filtering. |
| PyTorch | 1.0.1 | LSTM/GRU and differentiable training, distributions, and compatible tensor or checkpoint branches. Fourier handling is exercised in the legacy and modern suites. |
| scikit-learn | 1.0.2 | Nearest-neighbor queries for adversarial sampling and isotonic regression for representation scores. |

These minima describe the oldest tested runtime combination in this
checkout. The full range of newer combinations varies with Python,
platform and upstream package metadata. NumPy introduced `default_rng`
earlier than the tested floor. RULForge retains the already-verified
legacy version. [NumPy 1.17 release notes](https://numpy.org/doc/stable/release/1.17.0-notes.html)

## Version policy

The declared Python range remains `>=3.7` for the established research
environment. The proposed official minimum for stable maintenance is
Python 3.11. The repository matrix retains Python 3.9 with PyTorch 2.6.0
and Python 3.11 and 3.13 with PyTorch 2.15.0 to gather evidence at those
specific combinations. Other interpreter or accelerator versions need
their own validation. [CPython release lifecycle](https://www.python.org/downloads/)

Build requirements keep the existing Python-version markers. The
documentation extra remains on the modern Sphinx stack, the test extra
brings in benchmark test dependencies, and TorchQuantum is optional.
The legacy runtime and both existing CI dependency configurations were
preserved.

## Local verification

| Environment | Result |
| --- | --- |
| k40 with Python 3.7.12, PyTorch 1.0.1, NumPy 1.19.2, SciPy 1.6.2 and scikit-learn 1.0.2 | Built and installed a wheel into a separate venv using the existing setuptools and wheel. The installed documentation examples and API checks ran from outside the checkout. |
| Python 3.13.13, PyTorch 2.15.0+cpu, NumPy 2.5.5, SciPy 1.18.1 and scikit-learn 1.9.1 | Built a source distribution and then a wheel from it. Installed the wheel into a separate venv, ran `pip check` and the installed examples. |
| Hosted builds | Existing workflows now check the API and documentation inventories and rebuild a wheel from the source distribution. Candidate-hosted runs are pending review. |

The archive checks confirmed the configuration JSON files, the preserved
CeRULEo MIT notice and the package's new namespace modules. The sdist also
carries the public manifest and citation metadata. Licensing approval is
tracked separately in [THIRD_PARTY_REVIEW.md](THIRD_PARTY_REVIEW.md).

Artifact hashes at the validated code revision

- legacy wheel SHA-256 `9a5f9cd87b6da2e12db73ce67cec7a73884a5316bb2c495fba8d98f9bfcdf315`.
- modern wheel SHA-256 `883b0b38f6ee8655662ee9ec97f103b2d45375391425340e54a3e88a8d88759f`.
- modern sdist SHA-256 `c45a96e2375eac7273d5b3559f6933b9ebeae04384b8c64e4f0784b428e32973`.
