# RULForge: Similarity-driven Architecture Consolidation

## Objective

Consolidate redundant encoders, regressors and decoders
identified by the structural similarity audit.

The consolidation threshold is similarity >= 60%.

The objective is to maintain one parameterizable
implementation per genuinely compatible architecture
family, rather than independent implementations
for each publication or upstream repository.

Actually implement, test and document the changes.

## 1. Baseline

The similarity audit was generated from Git revision:

594f6670bebf0e1c730bfcf8a3df72acfd042dbb

Inspect the current checkout and document differences
from the audited revision.

The audit contains:

- 31 encoder identifiers.
- 20 regressor identifiers.
- 9 decoder identifiers.
- 691 pairwise comparisons.
- 37 pairs with similarity >= 60%.
- 24 components involved in these comparisons.

The similarity index is defined as:

40% Torch operation similarity.
30% Call pattern similarity.
20% Shared local definitions.
10% Registered contract similarity.

This is structural similarity, not proof of numerical
or scientific equivalence.

Use the actual implementation as the source of truth.

Record current parameter counts, architecture contracts,
registry entries, configuration defaults, public presets,
test results and physical lines of Python code.

## 2. Encoder consolidation

### Group A: Recurrent LSTM

Components:

- bidirectional_lstm
- koopman_lstm
- last_state_lstm
- seq2seq_lstm

Similarities:

bidirectional_lstm / koopman_lstm: 82.9
bidirectional_lstm / last_state_lstm: 82.9
koopman_lstm / last_state_lstm: 82.9
bidirectional_lstm / seq2seq_lstm: 72.9
koopman_lstm / seq2seq_lstm: 72.9
last_state_lstm / seq2seq_lstm: 72.9

Consolidate into a common parameterizable LSTM encoder.

Inspect the existing LSTMEncoder implementation first.

Represent genuine differences through parameters such as:

- Hidden dimensions.
- Number of layers.
- Bidirectionality.
- Dropout.
- Normalization.
- Projection.
- Output representation.
- Hidden and cell state extraction.
- Initialization.

These parameters are illustrative.
Use only parameters justified by the current code.

Preserve the vector output of existing predictors and
the recurrent-state contract of seq2seq_lstm.

Do not change recurrent-state semantics.

### Group B: Variational CVAE encoders

Components:

- corrected_cvae
- cvae_features

Similarity: 81.4

Consolidate shared variational encoding functionality.

Preserve differences in:

- Intermediate feature extraction.
- Mean parameterization.
- Log-variance parameterization.
- Output tuple structure.
- Sequence representation.
- Readout compatibility.

The current registered contracts are:

corrected_cvae: logvar_sequence
cvae_features: feature_logvar_sequence

Preserve both contracts through explicit configuration.

Do not accidentally share parameters between independent
labelled and unlabelled encoders.

### Group C: Probabilistic LSTM

Components:

- diffusion_lstm
- gaussian_lstm

Similarity: 77.6

Consolidate their shared recurrent backbone, attention
and probabilistic head construction where equivalent.

Preserve the distinct registered contracts:

diffusion_lstm: diffusion
gaussian_lstm: normal

Investigate whether the differences can be expressed
using configurable output heads or parameterizations.

A diffusion coefficient is not necessarily equivalent
to predictive standard deviation.

Preserve horizon-dependent uncertainty, positivity
transformations, clamping and gradient semantics.

### Group D: Projected recurrent encoders

Components:

- catalog_lstm
- conv_projected_lstm

Similarity: 69.9

Consolidate their common recurrent and projection
architecture.

Represent optional convolutional preprocessing through
explicit configuration where mathematically equivalent.

Preserve Keras-compatible recurrent operations,
activation functions, recurrent dropout, initialization,
pooling and sequence transformations.

Do not replace scientifically distinct recurrent
operations with ordinary PyTorch LSTM operations
without verifying equivalence.

## 3. Regressor consolidation

### Group E: MLP regression heads

Components:

- mlp
- mlp_vector
- koopman_mlp
- affine
- contrastive_mlp
- convolutional_mlp
- siamese_mlp
- recurrent_mlp
- dense_column

Relevant similarities:

mlp / mlp_vector: 95.0
koopman_mlp / mlp: 89.7
koopman_mlp / mlp_vector: 84.7
affine / mlp: 82.4
contrastive_mlp / convolutional_mlp: 81.0
contrastive_mlp / siamese_mlp: 79.9
recurrent_mlp / siamese_mlp: 77.9
affine / mlp_vector: 77.4
contrastive_mlp / dense_column: 77.1
affine / koopman_mlp: 75.5
convolutional_mlp / siamese_mlp: 74.8
dense_column / siamese_mlp: 73.4
contrastive_mlp / recurrent_mlp: 70.6
convolutional_mlp / dense_column: 68.7
mlp_vector / siamese_mlp: 67.5
convolutional_mlp / recurrent_mlp: 67.1
contrastive_mlp / mlp_vector: 63.9
dense_column / recurrent_mlp: 63.8
koopman_mlp / siamese_mlp: 63.7
mlp / siamese_mlp: 62.5
contrastive_mlp / koopman_mlp: 62.1
dense_column / koopman_mlp: 61.2
convolutional_mlp / mlp_vector: 60.8
mlp_vector / recurrent_mlp: 60.8

This is the largest consolidation opportunity.

Inspect the existing MLPHead implementation and
dense layer construction utilities.

Prefer extending the existing canonical implementation
instead of creating another MLP implementation.

Express architectural differences using parameters:

- Hidden layer dimensions.
- Number of hidden layers.
- Activation functions.
- Dropout probabilities and placement.
- Normalization.
- Output activation.
- Bias.
- Initialization.
- Output dimensions.
- Output shape conventions.

An affine regressor may be represented by an MLP
with zero hidden layers if all semantics are equivalent.

Preserve both point prediction contracts:

- point_vector: shape (B,)
- point_column: shape (B, 1)

Verify that changes in output dimensions do not
introduce unintended broadcasting in regression losses.

Do not retain publication-specific MLP classes when
their behaviour can be represented by configuration.

### Group F: Linear regression heads

Components:

- linear
- health_indicator
- rul_failure

Similarities:

health_indicator / linear: 90.0
linear / rul_failure: 71.0
health_indicator / rul_failure: 66.0

The registered contracts differ:

linear:
    vector -> point_column

health_indicator:
    masked_sequence -> health_sequence

rul_failure:
    vector -> rul_failure_columns

Consolidate the underlying linear operations.

Preserve sequence masks, output activations,
independent prediction heads and multitask outputs.

If a multitask head requires separate trainable
transformations, implement it through composition
of the shared linear component.

Do not replace independent heads with shared weights.

Do not introduce a generic regressor with excessive
method-specific conditional branches.

## 4. Decoder consolidation

### Group G: Variational MLP decoders

Components:

- corrected_cvae_mlp
- cvae_mlp

Similarity: 81.9

Both produce sensor sequences of shape:

(B, T, output_dim)

Consolidate their implementations into a shared
parameterizable MLP decoder.

Preserve:

- Latent representation dimensions.
- Hidden layer configuration.
- Activation functions.
- Output transformations.
- Dropout.
- Initialization.
- Sequence processing.
- Reconstruction target semantics.

Reuse existing dense network utilities.

## 5. Consolidation rules

Review every pair with similarity >= 60%.

Do not assume similarity is transitive.

A connected group is a candidate for consolidation,
not automatic proof that every pair is equivalent.

For each group:

1. Inspect all original constructors and forward methods.
2. Identify genuinely shared computations.
3. Identify architectural and scientific differences.
4. Express configurable differences through parameters.
5. Reuse an existing canonical implementation.
6. Consolidate all compatible consumers.
7. Update registries and predefined configurations.
8. Verify equivalence.
9. Remove superseded implementations.

Where a complete merger is scientifically inappropriate,
extract shared functionality and document why separate
output contracts or specialized operations remain.

Do not use similarity alone as justification for
changing scientific behaviour.

## 6. Naming and public architecture catalog

Architecture names must describe their computational
mechanism, not their publication or upstream source.

Avoid maintaining separate architectural implementations
named after:

- BayesRUL.
- CeRULEo.
- Individual authors.
- Complete RUL methodologies.

Retain publication information in references,
predefined configurations and model documentation.

Expose canonical architecture identifiers.

Preserve historical identifiers through the existing
registry resolution mechanism when required.

Prefer historical identifier mappings to redundant
Python wrapper classes.

Do not introduce a second registry.

If several identifiers already resolve to one class,
consolidate configuration and metadata rather than
pretending that duplicated implementations exist.

## 7. Preserve predefined models

All existing predefined scientific methodologies
must remain directly usable.

Preserve the current catalog of:

- 40 public model families.
- 47 public configurations.
- 50 historical identifiers.

Verify the actual counts before modifying the code.

The complete model presets must continue selecting
the exact architecture parameters associated with
their original implementations.

Users must not manually reconstruct published methods.

Preserve model-specific architecture defaults,
training protocols and losses.

Do not modify scientific methods merely to simplify
architecture construction.

## 8. Numerical regression testing

Before changing each component, create reproducible
reference cases using synthetic inputs.

Compare before and after:

- Network topology.
- Parameter counts.
- Parameter initialization.
- State dictionary keys.
- Forward outputs.
- Intermediate representations.
- Loss values.
- Parameter gradients.
- Optimizer updates.
- Trainability flags.
- Stochastic sampling behaviour.
- Output contracts.

Use identical weights, inputs, devices and seeds.

Test every affected historical identifier and preset.

Preserve historical checkpoint compatibility.
Where parameter names must change, implement a minimal
and tested state migration mechanism.

Do not report equivalence without numerical evidence.

## 9. Integration testing

Run the existing complete test suite.

Validate all affected public model configurations.

Validate the modular experiment interface.

Test:

- Direct supervised learning.
- Reconstruction pretraining.
- Encoder freezing.
- Joint fine-tuning.
- Regression head replacement.
- Probabilistic prediction.
- Representation extraction.
- Configuration-time compatibility validation.

Use FD001 and FEMTO1 where available.

Execute small tests rather than full training benchmarks.

Maintain the currently supported Python and PyTorch
versions without upgrading dependencies.

## 10. Remove redundant code

After each successful consolidation, remove:

- Superseded architecture classes.
- Redundant constructors.
- Duplicate dense network definitions.
- Unnecessary factories and forwarding functions.
- Duplicate registry definitions.
- Obsolete configuration entries.
- Unused imports.
- Unnecessary files.

Preserve public aliases, scientific implementations,
existing checkpoints and historical experiment results.

The objective is to reduce actual implementation
complexity, not merely relocate code.

Do not create additional architectural layers merely
to achieve a lower class count.

## 11. Sphinx documentation

Update the existing Sphinx documentation.

The architecture catalog must present each canonical
implementation once.

For each architecture document:

- Computational mechanism.
- Supported parameters.
- Input and output contracts.
- Configurable architectural variants.
- Compatible training protocols.
- Associated predefined models.
- Scientific references.

Distinguish:

- Number of actual architecture implementations.
- Number of selectable architecture configurations.
- Number of historical aliases.

Generate catalogs from the actual registries.

Preserve functional navigation:

- Encoders.
- Regressors.
- Decoders.
- Pretraining losses.
- Regression losses.
- Training and fine-tuning.
- Predefined models.

Build Sphinx with warnings treated as errors.

## 12. Post-refactoring similarity audit

Recompute the architecture similarity audit using the
same metric as the original Excel, if its implementation
is available.

Distinguish shared canonical implementations from
duplicated source-code implementations.

Produce a report for every original pair >= 60%:

- Original component identifiers.
- Original similarity.
- Final canonical implementation.
- Configurable differences.
- Consolidation status.
- Numerical equivalence results.
- Remaining differences.
- Justification for any rejected merger.

Do not artificially reduce similarity scores by renaming
variables or moving identical code between files.

## 13. Deliverables

Generate:

reports/architecture_consolidation/baseline.json
reports/architecture_consolidation/pair_review.csv
reports/architecture_consolidation/component_mapping.csv
reports/architecture_consolidation/parameter_mapping.csv
reports/architecture_consolidation/preset_validation.csv
reports/architecture_consolidation/regression_tests.csv
reports/architecture_consolidation/progress.md
reports/architecture_consolidation/FINAL_REPORT.md

The final report must quantify:

- Encoders before and after.
- Regressors before and after.
- Decoders before and after.
- Actual implementation classes before and after.
- Registered identifiers before and after.
- Removed lines of code.
- Removed redundant files.
- Preserved scientific presets.
- Checkpoint compatibility.
- Test results.
- Documentation build results.
- Remaining similarities and their justification.

## 14. Execution order

1. Establish baseline and reference tests.
2. Consolidate MLP regressors.
3. Consolidate linear regression components.
4. Consolidate recurrent LSTM encoders.
5. Consolidate projected recurrent encoders.
6. Consolidate CVAE encoders and decoders.
7. Consolidate probabilistic LSTM components.
8. Remove superseded code.
9. Validate all affected presets.
10. Run the complete test suite.
11. Update and build Sphinx.
12. Generate final reports.

Work incrementally.

Actually implement the refactoring.

Prioritize scientific equivalence, readability and
reduction of duplicated implementations.

Do not sacrifice these properties to force every
candidate pair into a single class.
