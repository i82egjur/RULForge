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

An atomic layer performs one neural operation. `SameConv1d` and
`SameConv2d` preserve spatial extent through padding, and `LinearFlipout`
implements a stochastic affine transformation. `MultiHeadSelfAttention`
combines projections, masked attention and output projection.
`BayesianLSTMCell` combines gated recurrent transitions, and
`LSTMAutoencoder` combines a recurrent encoder, scalar health-indicator
projection and recurrent decoder.

`WeightPosterior` parameterizes weight distributions and supplies samples
and KL terms. `KoopmanOperator` transforms latent observables linearly.
`ConditionedOperator` builds an observable-specific matrix from a KIDM
representation, so it belongs with that method's components.
`GaussianRUL` combines a vector encoder and conditional Gaussian head.

`BaseRULModel` is the network interface for a prediction and its
representation. `EncodedRegressor` implements it by preparing the input,
encoding it, applying an optional projector and passing the result to
the prediction head. Check the producer and consumer contracts for tensor
layout, feature width and state structure at each composition boundary.

The public import surfaces are `rulforge.methods` for estimators,
`rulforge.components` for exported reusable modules, `rulforge.losses`
for objective discovery and construction, `rulforge.data` for trajectory
inputs, and `rulforge` for discovery and evaluation. Component references
also describe method-specific implementations and registered selections.
