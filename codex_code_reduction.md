# RULForge: Substantial Code Reduction and Refactoring

## Objective

Reduce the active rulforge/ package from approximately
34,233 physical Python lines to 25,000 lines or fewer.

Preserve all 50 predefined methods, public extension
points, scientific behaviour and experimental protocols.

Perform incremental, independently verifiable and
reversible changes.

Correctness and readability take priority over LOC reduction.

Actually implement the changes.

## 1. Establish the baseline

Inspect the current repository and the existing reports in
reports/architecture_audit/ or architecture_audit/.

Use the audit as supporting evidence, not as a substitute
for inspecting the current source code.

Record:

- Initial Git revision and existing local changes.
- Python and PyTorch versions.
- Initial physical Python lines per package.
- Public methods, presets, aliases and extension points.
- Existing test results and failures.
- Existing architecture, trainer and model relationships.

Execute existing tests before modifying code.

Create small reproducible synthetic inputs for affected
method families.

Save reference predictions, losses, gradients, parameter
states and representative legacy checkpoints.

Preserve existing user changes.

Maintain Python 3.7 and PyTorch 1.0.1 compatibility.
Do not install or upgrade dependencies.

## 2. Code reduction measurement

Count physical lines in every Python file under rulforge/,
including docstrings and __init__.py files.

Use the same measurement before and after every change.

Record added and removed lines per module.

Do not artificially reduce line counts through:

- Removing useful documentation.
- Compressing expressions.
- Moving executable logic into configuration files.
- Moving code outside the measured package.
- Generating code dynamically.

The reduction must represent genuine elimination of
redundancy or unnecessary responsibilities.

## 3. CNN family pilot

Start with RBM, pairwise SSL and convolutional
autoencoder methodologies.

Locate their exact preset names and historical aliases.

Trace each preset from experiment() through
models/_builders.py and its training and prediction plans.

Identify shared CNN prediction heads, weight transfer,
initialization and training behaviour.

Reuse the existing builders, plans and architectures.

Use callable strategies when only an operation varies
and its inputs, outputs and lifecycle are equivalent.

Remove redundant branches, wrappers and parameters
after migrating their consumers.

Preserve method-specific:

- Initialization.
- Pretraining objectives.
- Weight transfer.
- Architecture dimensions.
- Public component injection.
- Checkpoint compatibility.

Compare initial predictions, losses, gradients, updated
weights and transferred parameters before and after.

If the existing implementation already consolidates
all meaningful shared behaviour, skip this family.

## 4. Prediction consolidation

Inspect models/_assembly.py, existing model builders
and trainers/prediction.py.

Resolve prediction behaviour once during model assembly.

Remove redundant method-name dispatch during inference.

Start with deterministic prediction.

Then inspect Koopman and methods requiring regression
fitting from training data during prediction preparation.

Preserve:

- Prediction ordering.
- Inference modes.
- Output keys.
- Output dimensions.
- Physical units.
- Target transformations.
- Training-data dependencies.
- Probabilistic sampling behaviour.

Do not introduce a universal prediction function full
of method-specific conditional branches.

## 5. Training consolidation

Inspect all existing trainers and training plans.

Reuse Stage, existing plans and BaseTrainer._fit_stage.

Consolidate equivalent:

- Training loops.
- Validation loops.
- Optimizer construction.
- Scheduler management.
- Early stopping.
- Checkpoint restoration.
- Fine-tuning procedures.

Preserve parameter group ordering, loss reductions,
optimizer updates and scheduler execution order.

Pay particular attention to CNN and graph methods.

Preserve alternating adversarial optimization semantics.

Do not replace scientifically distinct training
procedures with an inappropriate generic implementation.

## 6. Data pipeline consolidation

Compare concrete readers, samplers and preprocessing
implementations.

Start with documented duplication across:

- LSTM.
- Graph models.
- RVAE.
- GAN.

Consolidate equivalent:

- Dataset selection.
- Trajectory alignment.
- Normalization.
- Window generation.
- Feature extraction.
- Sampling.
- Batch construction.

Use small functions with explicit inputs and outputs.

Preserve:

- Historical dataset partitions.
- Censoring.
- Unit completeness thresholds.
- Normalization fitting populations.
- Window boundaries.
- Sampling order.
- Replacement policies.
- Masks.
- Repeated labels.
- Terminal labels.
- Batch tensor shapes.

Prevent data leakage.

## 7. Architecture consolidation

Inspect all encoders, regressors, decoders, generators,
Bayesian layers and auxiliary components.

Reuse existing compositions such as EncodedRegressor
whenever computationally equivalent.

Consolidate implementations differing exclusively in
hyperparameters.

Reuse equivalent mathematical and neural operations.

Remove redundant architecture wrappers.

Preserve:

- Network topology.
- Initialization.
- Parameter names.
- Parameter counts.
- Tensor transformations.
- Gradients.
- Training and evaluation behaviour.
- Padding semantics, including even-sized kernels.
- Stochastic sampling.
- Auxiliary prediction heads.

Maintain direct access to every predefined published
method through the existing public API.

Do not create one new class per configuration.

Do not merge distinct scientific architectures merely
because they contain similar code.

## 8. Public interfaces and design

Use the existing public facade and dependency assembly.

Prefer callable strategies when behaviour is stateless.

Introduce classes only when they provide meaningful
state management or implement an existing public contract.

Do not introduce:

- A second preset registry.
- Parallel configuration systems.
- Redundant factories.
- Unnecessary abstract base classes.
- New compatibility wrappers without justification.
- Excessive module fragmentation.

Preserve the ability to reproduce published methods
without manually assembling their components.

Keep advanced architectural customization available.

## 9. Remove residual code

After each migration, remove code that has genuinely
lost its responsibility.

Inspect:

- Unused private functions.
- Obsolete branches.
- Redundant wrappers.
- Unused parameters.
- Duplicated architectures.
- Obsolete imports.
- Import-only modules.
- Empty directories.

Before deleting code, inspect:

- Public exports.
- Dynamic registries.
- Deferred imports.
- PyTorch hooks.
- CLI entry points.
- Historical aliases.
- Configuration references.
- Component injection mechanisms.

Do not classify a public extension point as unused
merely because it has no internal callers.

Preserve necessary checkpoint compatibility adapters.

## 10. Critical scientific contracts

Explicitly verify the following:

### RGCNU

Preserve its default point-estimation objective.
Verify output semantics and gradients of its branches.

### CVAE

Test both CVAE implementations using complete and
censored trajectories.

Characterize behaviour when a required trajectory
group is absent.

Preserve independent versus shared network parameters.

### Probabilistic predictions

Preserve predictive distribution parameterization,
sample dimensions, mixture components, scaling and
variance conventions.

Control random seeds and verify stochastic sampling
order and sample counts where relevant.

### Evaluation

Use batches of different sizes to detect differences
between global, weighted and batch-wise aggregation.

Preserve all metric definitions and report formats.

Do not silently correct or alter scientific protocols
during this refactoring.

Document suspected scientific issues separately.

## 11. Regression testing

For every affected family, compare:

- Public imports.
- Preset discovery.
- Configuration overrides and precedence.
- Component injection.
- Initial predictions.
- Forward outputs.
- Loss values.
- Parameter counts.
- Parameter names.
- Gradients.
- Weights after an optimization step.
- fit() return values.
- predict() outputs.
- encode() outputs.
- evaluate() outputs.
- JSON reports.
- Legacy checkpoint loading.
- Restored predictions.

Use identical inputs, devices and seeds.

Require exact equality where appropriate.

For floating-point comparisons, use existing test
tolerances or justify new tolerances before testing.

Execute targeted tests after each change.

Revert or repair changes that introduce regressions.

Execute the complete existing test suite at the end.

Do not fabricate results or mark untested methods
as successfully validated.

## 12. Execution strategy

Work incrementally in this order:

1. Baseline measurements and regression references.
2. CNN family pilot.
3. Prediction consolidation.
4. Training consolidation.
5. Data pipeline consolidation.
6. Architecture consolidation.
7. Residual code removal.
8. Full regression validation.

Maintain independently reversible changes.

Continue while meaningful reductions remain available.

If an abstraction temporarily increases code size,
identify the subsequent deletion that justifies it.

Measure the combined net reduction before expanding
that abstraction to other families.

Do not sacrifice capabilities, readability or scientific
correctness to achieve the 25,000-line target.

## 13. Deliverables

Generate:

reports/code_reduction/baseline.json
reports/code_reduction/progress.md
reports/code_reduction/module_reduction.csv
reports/code_reduction/refactoring_changes.md
reports/code_reduction/regression_results.csv
reports/code_reduction/preset_validation.csv
reports/code_reduction/checkpoint_compatibility.md
reports/code_reduction/FINAL_REPORT.md

The final report must include:

- Initial and final Git revisions.
- Initial and final LOC per module.
- Net and percentage reduction.
- Removed classes, functions and execution paths.
- Consolidated implementations.
- Affected presets.
- Public API compatibility.
- Scientific behaviour compatibility.
- Legacy checkpoint compatibility.
- Test commands and results.
- Skipped tests and reasons.
- Remaining redundancy.
- Whether the 25,000-line target was achieved.

If the target cannot be achieved safely, quantify the
remaining difference and explain the limiting factors.

Update progress.md after each completed intervention
so the task can be resumed if interrupted.

Do not stop after producing an analysis.
Actually implement and validate the refactoring.
