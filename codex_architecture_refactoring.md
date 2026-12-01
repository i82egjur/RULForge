# RULForge: Global Architectural Refactoring

## Objective

Restructure the entire RULForge library into a coherent,
modular and maintainable scientific framework.

The architecture must be organized by computational and
methodological responsibilities, not by publications,
authors or upstream repositories.

Actually implement the refactoring.

Prioritize simplicity, composition, code reuse and
scientific fidelity.

## 1. Design principles

- One implementation per mathematically distinct component.
- Composition over inheritance.
- Configuration over duplicated classes.
- Separation of architecture, objectives and training.
- Explicit input and output contracts.
- Minimal number of abstraction layers.
- Preserve current scientific methods and public APIs.
- Remove obsolete and redundant implementations.

A new published method should require only a new
configuration whenever its components and training
protocols already exist.

Do not reverse previously completed consolidations.

In particular, preserve the current CVAE consolidation
and the RVE naming if already implemented.

## 2. Inspect the current library

Inspect:

- Current package structure.
- MODEL_CATALOG.md.
- Architecture registries.
- Model builders.
- Predefined configurations.
- Training implementations.
- Public API.
- Previous refactoring reports.

Use the current source code as the source of truth.

Identify existing components that already satisfy the
target architecture.

Do not rewrite functional implementations unnecessarily.

## 3. Target package structure

rulforge/
    core/
    data/
    architectures/
        encoders/
        regressors/
        decoders/
        components/
    models/
    learning/
    losses/
    training/
    inference/
    evaluation/
    configs/
    experiments/

Reuse existing modules when they already fulfill these
responsibilities.

Do not maintain parallel packages with equivalent roles.

## 4. Encoders

Organize encoders according to their computational
architecture.

architectures/encoders/
    __init__.py
    base.py
    recurrent/
        lstm.py
        gru.py
        stacked_lstm.py
    convolutional/
        cnn.py
        tcn.py
        inception.py
        multiscale.py
        multiview.py
    attention/
        transformer.py
        gated_transformer.py
    graph/
        astgcnn.py
        dvgtformer.py
        fc_stgnn.py
        hagcn.py
    hybrid/
        cnn_lstm.py
        residual_shrinkage.py
    dense/
        linear.py
        mlp.py
    probabilistic/
        gaussian.py
        bayesian.py
        diffusion.py

This structure describes target responsibilities.

Only create files and categories corresponding to
existing implementations.

Do not implement missing architectures.

### Base interface

Provide or reuse a minimal BaseEncoder interface
based on nn.Module.

Every encoder must expose its output contract.

Support the existing representation types, including:

- Vector: (B, D).
- Sequence: (B, T, D).
- Gaussian latent parameters.
- Location and diffusion coefficients.
- Graph representations.
- Recurrent sequences and hidden states.

Do not force every encoder to return a vector.

### Encoder consolidation

Consolidate equivalent architectures through parameters.

Examples:

- Bidirectional LSTM.
- Last-state LSTM.
- Sequence-returning LSTM.
- Stacked LSTM.
- Projected LSTM.

Use a shared implementation whenever differences can
be represented without altering computation.

Do not consolidate mathematically distinct recurrent
operations merely because their names are similar.

### Probabilistic encoders

Prefer composition of deterministic backbones and
probabilistic output mechanisms.

For example:

GaussianEncoder(
    backbone=LSTMEncoder(...),
    latent_dim=32,
)

Avoid separate GaussianLSTM, GaussianCNN and
GaussianTransformer implementations when they differ
only in their backbone.

Maintain explicit distinctions between:

- Gaussian latent distributions.
- Bayesian weight distributions.
- Diffusion coefficients.

Preserve the actual parameterization of each method,
including variance, log-variance and standard deviation.

Do not treat diffusion coefficients as predictive
standard deviations.

Preserve genuinely distinct probabilistic operations.

## 5. Regressors

Organize regressors according to the nature of their
prediction.

architectures/regressors/
    __init__.py
    base.py
    deterministic/
        linear.py
        mlp.py
        recurrent.py
        least_squares.py
    probabilistic/
        gaussian.py
        lognormal.py
        mixture.py
        quantile.py
        evidential.py
        diffusion.py
    survival/
        weibull.py
        discrete_hazard.py
    multitask/
        rul_failure.py

Only include currently implemented components.

Provide or reuse a minimal BaseRegressor interface.

Preserve existing prediction contracts:

- Point predictions.
- Distribution parameters.
- Quantiles.
- Survival predictions, if implemented.
- Multitask outputs.
- Health indicator sequences.

### Regressor consolidation

Consolidate equivalent MLP implementations.

Inspect existing identifiers such as:

- contrastive_mlp
- recurrent_mlp
- convolutional_mlp
- siamese_mlp
- koopman_mlp
- mlp_vector

Represent configurable differences using:

- Input dimensions.
- Hidden dimensions.
- Activation functions.
- Dropout.
- Normalization.
- Output activation.
- Output dimensions.
- Output shape.

Avoid publication-specific regression classes.

Preserve differences between (B,) and (B, 1)
when required by existing consumers.

Preserve independent multitask prediction heads.

Do not force least-squares estimators into a
gradient-based training interface.

## 6. Decoders

Organize decoders by decoding operation.

architectures/decoders/
    __init__.py
    base.py
    dense/
        mlp.py
        sequence_mlp.py
    recurrent/
        lstm.py
        gru.py
        seq2seq.py
    convolutional/
        cnn.py
    attention/
        transformer.py
    probabilistic/
        gaussian.py

Provide or reuse a minimal BaseDecoder interface.

Preserve supported decoding contracts:

- Latent vector to sensor window.
- Latent sequence to reconstructed sequence.
- Recurrent state to decoded sequence.
- Latent representation to observation distribution.

Consolidate equivalent implementations using parameters.

Do not assume all decoders are removed during inference.

Preserve decoders that participate in the predictive
forward pass, such as those used by LSTM-attention.

## 7. Auxiliary components

Move reusable auxiliary operations into:

architectures/components/

Organize existing components by functionality:

- Attention mechanisms.
- Projection heads.
- Pooling operations.
- Koopman operators.
- Dynamical transitions.
- Discriminators.
- Bayesian neural layers.
- Distribution heads.
- Representation adapters.

Do not classify a projector, discriminator or dynamical
operator as a decoder unless it actually performs
a decoding operation.

Avoid oversized utility modules.

Do not group implementations under BayesRUL, CeRULEo,
Providence or other upstream repository names.

Preserve scientific attribution in metadata and docs.

## 8. Complete models

Organize complete methods by methodological family.

models/
    __init__.py
    base.py
    builder.py
    registry.py
    direct_regression/
    contrastive/
    reconstruction/
    variational/
    bayesian/
    temporal/
    adversarial/
    distillation/
    energy_based/
    survival/

Only create families containing implemented methods.

### Methodological classification

Direct regression:
    LSTM, CNN, XCM, InceptionTime, GNNs.

Contrastive:
    CBHRL, USL, Siamese and related SSL methods.

Reconstruction:
    CNN-AE, Similarity and related methods.

Variational:
    CVAE, RVAE, RVE, SAM-SVAE.

Bayesian:
    Bayesian LSTM, Flipout, Radial and LRT.

Temporal:
    Koopman, Koopman-VAE, I-STaR.

Adversarial:
    GAN-based methods.

Distillation:
    Teacher-student and statistical pseudo-labels.

Energy-based:
    RBM-based methods.

Survival:
    Existing methods only, if available.

Assign other existing models according to their
actual methodology.

Support additional metadata tags for methods belonging
to multiple methodological families.

Do not classify all directly trained methods under
a generic "supervised" family.

Supervision is independent of methodology.

### Model composition

Use a shared BaseRULModel where appropriate.

Potential conceptual model families include:

- DirectRegressionModel
- ContrastiveModel
- AutoencoderModel
- VariationalModel
- BayesianModel
- TemporalModel
- AdversarialModel
- DistillationModel
- EnergyBasedModel
- SurvivalModel

Do not automatically implement one class per family.

Create a separate class only when execution behaviour
cannot be expressed by existing composition and
configuration mechanisms.

Models should primarily compose:

- Encoder.
- Regressor.
- Optional decoder.
- Optional auxiliary components.

Do not implement training loops, optimizers or
loss definitions inside architecture classes.

Preserve public fit() and predict() functionality
through the existing model or experiment interfaces.

## 9. Learning protocols

Organize learning/ around learning strategies.

Distinguish existing protocols such as:

- Direct regression.
- Reconstruction pretraining.
- Contrastive pretraining.
- Variational learning.
- Temporal learning.
- Adversarial learning.
- Bayesian learning.
- Distillation.

Do not create one training protocol per publication
when an existing protocol can express the differences.

A protocol must specify:

- Required components.
- Required data and labels.
- Required losses.
- Training stages.
- Trainable components.
- Weight transfer between stages.

Keep protocol definitions separate from their execution.

## 10. Losses

Organize losses according to their purpose.

losses/
    pretraining/
    regression/
    regularization/

Where appropriate, reuse a loss in multiple contexts
instead of duplicating its implementation.

Preserve all existing mathematical formulations.

Separate:

- Reconstruction objectives.
- Contrastive objectives.
- Variational objectives.
- Temporal objectives.
- Regression objectives.
- Probabilistic scoring rules.
- Regularization terms.

Do not modify reduction conventions, normalization,
loss weighting or gradient behaviour.

## 11. Training and fine-tuning

Organize training/ around optimization and execution.

Separate reusable responsibilities:

- Training loop.
- Validation.
- Optimizer construction.
- Scheduler construction.
- Early stopping.
- Checkpoint management.
- Fine-tuning policies.

Preserve existing fine-tuning strategies, including:

- Frozen encoder.
- Regression-head-only training.
- Joint fine-tuning.
- Progressive unfreezing.

Avoid duplicated training loops between methods.

Do not consolidate training procedures if their
optimization semantics differ.

Do not introduce an additional training framework.

## 12. Inference

Organize inference/ around predictive execution.

Preserve existing mechanisms for:

- Deterministic prediction.
- Probabilistic prediction.
- Monte Carlo dropout.
- Bayesian sampling.
- Deep ensembles.
- Predictive interval generation.

Do not duplicate backbone implementations.

Distinguish prediction semantics from uncertainty
estimation mechanisms.

Preserve sampling conventions and uncertainty
aggregation behaviour.

## 13. Configurations

Organize predefined model configurations by their
methodological family.

configs/
    models/
        direct_regression/
        contrastive/
        reconstruction/
        variational/
        bayesian/
        temporal/
        adversarial/
        distillation/
        energy_based/
        survival/
    datasets/

Reuse the current configuration format.

Do not create a parallel configuration system or
migrate formats without a functional requirement.

Each predefined configuration must specify, where
applicable:

- Model family.
- Encoder and parameters.
- Regressor and parameters.
- Decoder and parameters.
- Auxiliary components.
- Pretraining loss.
- Regression loss.
- Learning protocol.
- Fine-tuning policy.
- Optimization parameters.
- Uncertainty mechanism.

Preserve effective defaults and scientific presets.

Do not replace existing configurations with generic
illustrative examples.

## 14. Registry and model builder

Preserve the existing public component catalogs.

Maintain a single authoritative registry for each
component category.

Reuse the existing modular experiment interface.

The model builder must validate:

- Input and output dimensions.
- Representation semantics.
- Component compatibility.
- Required adapters.
- Required loss operands.
- Required labels.
- Required training components.

Reject incompatible configurations before training.

Do not silently introduce adapters that change the
scientific behaviour of existing methods.

Preserve historical identifiers through existing
compatibility mechanisms where necessary.

Do not expose obsolete identifiers as independent
public models.

## 15. Data and evaluation

Preserve existing dataset management, preprocessing,
feature extraction and censoring functionality.

Preserve centralized evaluation.

Maintain separation between:

- Deterministic metrics.
- Probabilistic metrics.
- Calibration metrics.
- Representation metrics.

Do not redesign these subsystems unless necessary
to integrate the target package structure.

## 16. Code reduction

After migrating each subsystem, remove:

- Redundant implementations.
- Obsolete modules.
- Unnecessary wrapper classes.
- Duplicate registries.
- Duplicate configuration definitions.
- Unused imports.
- Unnecessary forwarding methods.
- Dead code.

Do not remove shared scientific components.

Do not retain legacy packages containing duplicate
implementations.

Preserve required historical imports and checkpoint
resolution using existing compatibility mechanisms.

Do not introduce unnecessary abstraction layers
to reduce apparent duplication.

## 17. Documentation

Update Sphinx according to the final architecture.

Main functional sections:

- Encoders.
- Regressors.
- Decoders.
- Auxiliary components.
- Pretraining losses.
- Regression losses.
- Learning protocols.
- Training and fine-tuning.
- Inference and uncertainty.
- Predefined models.
- Data management.
- Evaluation.
- API reference.

Document each canonical architecture once.

List its configurable variants and the predefined
models that use it.

Regenerate MODEL_CATALOG.md from the current code.

Include actual component configurations and effective
hyperparameters.

Preserve scientific references and licensing notices.

## 18. Execution order

Phase 1:
    Inspect current structure and create a concise
    migration plan.

Phase 2:
    Consolidate interfaces and representation contracts.

Phase 3:
    Reorganize encoders, regressors and decoders.

Phase 4:
    Reorganize auxiliary components.

Phase 5:
    Reorganize complete models and configurations.

Phase 6:
    Separate learning, losses, training and inference.

Phase 7:
    Update registries, imports and model builder.

Phase 8:
    Remove obsolete implementations.

Phase 9:
    Update documentation and regenerate model catalog.

Phase 10:
    Perform targeted validation and finalize.

Work incrementally.

Update a short progress file after each phase so the
task can be resumed if interrupted.

Do not stop after producing an architectural proposal.

## 19. Lightweight validation

Avoid excessive testing and token consumption.

This is primarily a structural refactoring.

Perform only relevant validation:

- Verify package imports.
- Verify registry resolution.
- Instantiate all public predefined configurations
  on CPU where possible.
- Check representative forward passes.
- Check the modular experiment interface.
- Verify representative fit() and predict() workflows
  using minimal synthetic data.
- Verify numerical equivalence for components whose
  computations were consolidated.
- Verify representative historical checkpoint loading
  where module paths or parameter names changed.
- Build Sphinx with warnings treated as errors.

Reuse existing tests.

Do not:

- Run full training benchmarks.
- Run exhaustive dataset experiments.
- Perform hyperparameter optimization.
- Create large regression testing infrastructures.
- Generate hundreds of validation artifacts.
- Repeatedly execute the complete test suite.

For pure file moves, import and construction checks
are sufficient.

Use stronger targeted checks only when modifying
shared computational implementations.

Report any validation that could not be completed.

## 20. Restrictions

Do not:

- Introduce unimplemented architectures.
- Implement future survival methods.
- Modify scientific formulations.
- Change model hyperparameters.
- Change training or inference semantics.
- Modify historical experimental results.
- Upgrade Python or PyTorch.
- Introduce unnecessary dependencies.
- Perform unrelated research.
- Reintroduce previously removed redundant methods.

Maintain compatibility with the existing supported
Python and PyTorch environments.

The target structure is a design guide, not a reason
to introduce empty packages or artificial classes.

## 21. Deliverables

Produce:

reports/architecture_refactoring/PROGRESS.md
reports/architecture_refactoring/FINAL_REPORT.md
MODEL_CATALOG.md

The final report must contain:

- Final package structure.
- Classes before and after.
- Python files before and after.
- Lines of code before and after.
- Consolidated components.
- Removed redundant implementations.
- Preserved public methods.
- Compatibility mappings.
- Targeted validation results.
- Remaining limitations.
- Justification for deviations from the target structure.

Keep reports concise.

Actually implement the complete restructuring.

Prioritize a small, coherent and extensible scientific
library over an unnecessarily elaborate framework.
