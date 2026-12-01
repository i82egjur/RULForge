# RULForge v0.1 code structure

| Source | Responsibility |
| --- | --- |
| [`rulforge.methods`](rulforge/methods) | Trainable recipes that select objectives, order training stages and define prediction behavior. See [Models](docs/models/index.rst). |
| [`rulforge.components`](rulforge/components) | Complete networks, reusable neural modules, objectives and training or inference strategies. See [Models](docs/models/index.rst) for method-specific parts and [Components](docs/components/index.rst) for reusable parts. |
| [`rulforge.core`](rulforge/core) | Internal stage execution, device handling, checkpoints and batch prediction. |
| [`rulforge.configs`](rulforge/configs) | Packaged defaults for recipe and architecture selections. |
| [`rulforge.data`](rulforge/data) | Sensor windows, trajectory metadata, survival targets and feature extraction. |
| [`rulforge.evaluation`](rulforge/evaluation) | Scores for point, probabilistic, survival and representation outputs. |
| [`docs`](docs) | Sphinx source with one canonical page per documented public API object. Scientific material lives alongside the generated hierarchy in `docs/_science`. |

For point prediction, construct `DirectRegression` with a named architecture,
a complete PyTorch module, or separate backbone, projector and regressor
components. Complete networks live in
[`rulforge.components.direct_regression.architectures`](docs/models/direct_regression/deterministic/DirectRegression.rst#available-architectures).
Probabilistic, survival and representation-learning recipes expose the components
and strategies that their training and inference procedures accept.

`scripts/generate_model_catalog.py` refreshes the documentation hierarchy and
[model catalogue](MODEL_CATALOG.md) from live exports and registrations.
Sphinx renders signatures and parameter docs from the checked-out Python code.
