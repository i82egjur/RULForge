# RULForge scientific documentation homepage

The Lumina homepage now introduces RULForge v0.1.0, its scientific audience
and capabilities, installation, direct API usage, and methodological
references. Sphinx reads the version from the package configuration and
counts the live public catalogue entries. This build shows 26 estimator
classes and 159 component entries. The introduction and tutorial grouping
draw on the [TorchQuantum documentation homepage](https://torchquantum.readthedocs.io/en/latest/).

The sidebar opens Getting Started, Models, and Components at the first
level. Deeper branches open manually or along the active page's path.
Getting Started links Installation, Quickstart, Notebooks, and Usage
Examples. The difficulty-based tutorial guide reuses the canonical examples
and adds a downloadable sensor-preparation notebook. The Models and
Components sources and runtime code were preserved.

The homepage uses the prism and RULForge wordmark from the existing Lumina
header. A standalone RULForge logo asset, a public repository URL, and a
project citation could not be verified in the checkout. The scientific
references point to the published methods.

## Verification

- Built HTML with the existing documentation environment and warnings as
  errors. The output is in `docs/_build/scientific-html`.
- Ran both CPU examples and all notebook code cells. Both estimators
  returned one prediction per held-out window and a finite RMSE.
- Verified 93 local article links and assets, including tutorial anchors and
  the notebook download. Built and installed `rulforge-0.1.0` from source
  into a temporary local target without installing dependencies. Verified
  the installed public import, package metadata, and bundled presets.
- Checked light and dark rendering at 390 and 1440 pixels in Qt WebKit.
  The available Chromium process was blocked by the sandbox. Verified the
  desktop and mobile sidebar trees, their default expansion, and manual
  toggles in a separate JavaScript check using Lumina's sidebar code.

```bash
/tmp/rulforge-lumina-env/bin/python -m sphinx -j 4 -b html -W --keep-going docs docs/_build/scientific-html
```
