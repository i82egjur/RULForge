# RULForge: Modular Catalog and Public API Restructuring

## Objective

Restructure the public API, modular composition system
and predefined model catalog of RULForge.

Support two complementary workflows:

1. Reproducing an existing published RUL methodology.
2. Constructing a custom methodology from reusable components.

Prioritize modular composition before restructuring
the predefined models.

Actually implement, document and validate the changes.

This task is not a global code reduction exercise.

## 1. Baseline and repository inspection

Locate the active checkout containing rulforge/__init__.py.

Inspect:

- Existing public facade.
- Architecture registries.
- Model builders and assembly.
- Training plans and stages.
- Configuration resolution.
- Prediction and evaluation.
- Preset catalog.
- Existing tests.
- Architecture audit reports.

Record the initial Git revision, local changes,
available methods and test results.

Use the current source code as the source of truth.

Preserve existing user modifications.

Maintain compatibility with the supported environment.

Do not introduce unnecessary dependencies.

## 2. Modular public catalog

Establish seven clearly identifiable public categories:

1. Encoders.
2. Decoders.
3. Regressors.
4. Training protocols.
5. Pretraining losses.
6. Regression losses.
7. Evaluation metrics.

Every category must be:

- Discoverable through the public API.
- Documented.
- Selectable through experiment configuration
  where applicable.
- Connected to its actual implementation.
- Validated against compatible component contracts.

Reuse existing registries and configuration mechanisms.

Do not create parallel catalogs containing manually
duplicated definitions.

Generate documentation tables from the same definitions
used during configuration resolution and execution.

Preserve existing discovery functions and their consumers.

## 3. Encoder catalog

For every encoder expose:

- Canonical identifier.
- Public name.
- Constructor parameters.
- Expected sensor input.
- Supported tensor dimensions.
- Mask requirements, if applicable.
- Representation type.
- Output dimensions.
- Distribution parameters, if applicable.
- Architectural limitations.

Distinguish vector, sequence, graph, recurrent-state
and probabilistic representations.

Do not assume that every encoder produces a vector.

Reuse existing implementations.

## 4. Decoder catalog

For every decoder expose:

- Accepted representation or conditioning.
- Output type and dimensions.
- Compatible encoder outputs.
- Required auxiliary information.
- Training stages in which it participates.

Decoders must be optional.

A supervised encoder-regressor predictor must not
require a decoder.

A decoder used exclusively during pretraining must
not be required during downstream RUL inference.

Preserve generators and other specialized decoders
with distinct computational contracts.

## 5. Regressor catalog

For every regressor expose:

- Accepted representation.
- Required input dimensions.
- Output dimensions.
- Prediction semantics.
- Distribution parameterization.
- Auxiliary outputs.

Distinguish:

- Point RUL prediction.
- Probabilistic RUL prediction.
- Health indicator prediction.
- Survival prediction, where implemented.
- Multitask prediction.

Preserve existing uncertainty quantification mechanisms.

Do not interpret incompatible prediction types as
equivalent merely because tensor dimensions match.

## 6. Training protocol catalog

Training protocols must describe learning procedures,
not individual published model names.

Reuse existing trainers, plans and Stage implementations.

Inspect and expose the genuinely available protocols,
including supervised, reconstruction-based, relational,
adversarial, dynamical and variational procedures
where supported.

For each protocol document:

- Ordered training stages.
- Required datasets.
- Label requirements.
- Censored trajectory support.
- Sampling requirements.
- Required architectural components.
- Objectives applied in each stage.
- Parameters optimized in each stage.
- Weight transfer between stages.

Separate the following concepts:

A. Supervision:
   Which observations and labels are available.

B. Training protocol:
   Which learning objectives and stages are executed.

C. Fine-tuning policy:
   Which parameters are frozen, updated or progressively
   unfrozen.

Do not treat semi-supervised learning as synonymous
with a particular freezing policy.

Reuse existing fine-tuning mechanisms.

Do not create a trainer per predefined model.

## 7. Pretraining and regression losses

Expose separate discovery categories for:

- Pretraining objectives.
- Downstream regression objectives.

These categories may reference the same underlying
mathematical implementation.

For example, MSE may be used for reconstruction
or RUL regression.

Do not duplicate MSE simply because it participates
in different training stages.

For every loss document:

- Required operands.
- Accepted prediction types.
- Label requirements.
- Reduction semantics.
- Required auxiliary quantities.
- Compatible training stages.
- Configurable parameters.

Preserve composite objectives and auxiliary penalties.

The training plan determines where and how each
objective is applied.

## 8. Evaluation metric catalog

Expose the existing evaluation metrics through
the public facade.

For each metric document:

- Required prediction type.
- Required target information.
- Required trajectory metadata.
- Distribution requirements.
- Representation requirements.
- Aggregation convention.

Preserve the unified Evaluator.

Preserve deterministic, probabilistic, interval
and representation metrics.

Preserve the documented behaviour for unavailable
metrics and JSON serialization.

Do not duplicate evaluation implementations.

## 9. Modular composition workflow

Implement or refine the existing experiment API
so users can construct a predictor by selecting:

- Encoder.
- Regressor.
- Training protocol.
- Optional decoder.
- Optional pretraining loss.
- Regression loss.
- Evaluation metrics.
- Hyperparameters.

Integrate this workflow into the existing builders,
configuration resolver and trainer infrastructure.

Do not create a parallel experiment engine.

The same components must be used by both predefined
models and custom experiments.

Preserve specialized construction paths for models
requiring graphs, paired trajectories, censoring,
multiple encoders or other auxiliary information.

Not every component combination must be supported.

Validate compatibility during configuration resolution
whenever the required contracts are known.

Incompatible combinations must identify:

- The incompatible components.
- The actual representation or prediction type.
- The required type.
- The relevant training stage.

Avoid introducing an excessively complex type system.

## 10. Modular composition acceptance tests

Implement public API integration tests for the
following workflows.

### Test A: Direct supervised learning

Construct an LSTM encoder and MLP regressor.

Train using labelled sensor windows.

Use a supervised protocol and a compatible
regression objective.

Do not instantiate a decoder.

Verify:

- Successful construction.
- Forward and backward propagation.
- Encoder parameter updates.
- Regressor parameter updates.
- Prediction and evaluation.

### Test B: Reconstruction pretraining

Reuse the predictor specification from Test A.

Select a reconstruction-based training protocol.

Add a compatible decoder and reconstruction objective.

Pretrain using unlabelled sensor windows.

Then train the downstream RUL predictor using
labelled windows.

Verify:

- Encoder and decoder updates during pretraining.
- Correct transfer of pretrained encoder parameters.
- Correct parameter freezing or fine-tuning.
- Regression head updates.
- RUL inference without reconstruction targets.
- RUL inference without unnecessary decoder execution.

### Test C: Component replacement

Replace the MLP regressor with another compatible head.

Execute construction, training, prediction and evaluation.

Verify that the replacement does not require changes
to the encoder implementation or experiment engine.

### Test D: Incompatible composition

Construct an intentionally incompatible combination
of existing components.

Verify that configuration resolution raises a clear,
informative error.

Use small synthetic datasets and the actual public API.

Document the exact calls that successfully pass
these acceptance tests.

## 11. Predefined model catalog

Restructure the complete model catalog after the
modular composition workflow is functional.

Each model family must expose:

- Canonical identifier.
- Display name.
- Selectable variants.
- Historical aliases.
- Encoder.
- Regressor.
- Optional decoder.
- Auxiliary components.
- Training protocol.
- Fine-tuning policy.
- Losses per stage.
- Prediction type.
- Default configuration.
- Scientific reference.
- Implementation provenance.
- RULForge-specific adaptations.

Distinguish:

- Published methodologies.
- Baselines.
- Local variants.
- Experimental implementations.
- Unverified scientific attribution.

Preserve direct access to predefined methodologies.

Users must not manually assemble components to
reproduce an existing model configuration.

Avoid creating one Python class per preset when
the existing model assembly already supports it.

Preserve concrete implementations where method-specific
computational behaviour requires them.

## 12. Required model catalog corrections

### transformer

Verify whether the preset constructs GCU_Transformer.

If confirmed:

- Display name: GCU-Transformer.
- Maintain the historical transformer identifier.
- Expose an appropriate canonical model identifier.
- Keep encoder discovery separate from model discovery.

### attention

Verify the encoder-decoder and attention composition.

If confirmed, use the display name:

LSTM encoder-decoder with attention.

Preserve historical resolution.

### lstm

Verify the actual default components.

If confirmed, display:

Stacked LSTM with MLP regressor.

Keep LSTM as an encoder family independently of
the complete predefined model.

### vae

Inspect the actual implementation.

If it constructs the audited deterministic CNN
regression model:

- Introduce an accurate CNN model name.
- Introduce an appropriate canonical identifier.
- Retain vae as a historical alias.
- Preserve its exact historical configuration.

Do not describe a deterministic CNN as a variational
autoencoder.

Do not change the implementation merely to match
the historical name.

### rvae and rvae_nahuel

Group both configurations under the RVAE family.

Compare:

- Scientific references.
- Encoder.
- Decoder.
- Latent parameterization.
- Pretraining objective.
- Regression procedure.
- Prediction semantics.
- Checkpoint structure.

Expose meaningful variant names based on verified
implementation differences.

Preserve both historical identifiers.

Merge implementations only if computational and
historical compatibility is demonstrated.

### cvae and cvae_corrected

Group both configurations under the CVAE family.

Verify:

- Scientific provenance.
- Labelled and unlabelled encoder behaviour.
- Pretraining objectives.
- GRU or LSTM readout.
- Weight transfer.
- Prediction semantics.

Use descriptive variant names based on verified
differences.

Preserve historical identifiers and configurations.

Do not merge independent encoders or distinct training
objectives for the sake of simplification.

### temporal_loss
### temporal_legacy_experimental
### proposal

Remove these entries from:

- The main public model catalog.
- Default model discovery.
- Public examples.
- Automatically generated model documentation.

Preserve:

- Explicit historical configuration resolution.
- Explicit model construction when supported.
- Legacy checkpoint loading.
- Scientific implementation and configuration files.

Do not delete their implementations.

Inspect consumers that enumerate available models,
including benchmark scripts and CLI commands.

Clearly distinguish public catalog visibility from
actual implementation availability.

### Remaining models

Preserve all existing model configurations.

Verify scientific naming and attribution.

Group variants of the same publication where justified.

Distinguish the number of:

- Model families.
- Public selectable configurations.
- Historical configurations.
- Published scientific references.

Do not report these quantities as interchangeable.

## 13. Configuration and compatibility

Preserve the existing configuration resolution hierarchy.

Verify:

- Default component selections.
- Dataset-specific overrides.
- User overrides.
- Historical identifiers.
- Canonical identifiers.
- Variant selection.
- Component injection.
- Saved configuration loading.

Avoid duplicated defaults between model metadata,
architecture constructors and configuration files.

Catalog metadata must reflect effective behaviour.

Do not invent unsupported hyperparameters or
compatibility declarations.

Maintain existing configuration semantics.

## 14. Architecture organization

Inspect models/, architectures/, trainers/, losses/,
configs/ and evaluation/ as part of the integration.

Maintain clear responsibility boundaries.

models/:
    Predefined complete methodologies and their
    method-specific compositions.

architectures/:
    Neural networks and reusable neural components.

trainers/:
    Training protocols, stages and optimization.

losses/:
    Mathematical objectives.

configs/:
    Predefined configurations and overrides.

evaluation/:
    Metrics and evaluation procedures.

Reuse the existing registry and assembly mechanisms.

Remove redundant catalog definitions introduced by
historical organization.

Do not perform unrelated global refactoring.

Do not introduce additional abstraction layers
without a demonstrated need.

## 15. Public API validation

Provide tests covering:

- Discovery of all seven modular categories.
- Resolution of advertised component identifiers.
- Discovery of predefined model families.
- Resolution of selectable model variants.
- Historical aliases.
- Hidden historical models.
- Valid component composition.
- Invalid component composition.
- Configuration precedence.
- Public component injection.
- Prediction and evaluation.
- Saved configuration loading.
- Representative historical checkpoint loading.

Verify that published model names are not advertised
as training protocols merely because presets use them.

Verify that catalog entries correspond to real,
selectable implementations.

Execute the existing test suite before and after
the modifications.

Distinguish pre-existing failures from regressions.

Do not fabricate validation results.

## 16. Documentation

Inspect the existing documentation generator.

Preserve English NumPy-style docstrings and existing
Sphinx conventions where applicable.

Generate seven modular catalog tables directly from
the executable catalog definitions.

Generate a separate predefined model catalog.

Document:

- Component discovery.
- Modular experimentation.
- Supervised learning.
- Reconstruction pretraining.
- Fine-tuning policies.
- Component compatibility.
- Published model selection.
- Variant selection.
- Historical aliases.

Provide minimal executable examples based exclusively
on the verified public API.

Do not document hypothetical methods or signatures
that do not exist.

Build the documentation using the existing supported
documentation environment.

If documentation dependencies are unavailable, report
the blocker without modifying the research environment.

## 17. Scientific preservation

Do not silently change:

- Network architectures.
- Parameter initialization.
- Loss definitions.
- Training procedures.
- Default hyperparameters.
- Sampling mechanisms.
- Uncertainty estimation.
- Dataset partitions.
- Prediction semantics.
- Evaluation protocols.

Catalog restructuring must not alter scientific
behaviour.

Grouping implementations under a common model family
does not imply that their code must be merged.

Preserve publication attribution and licensing.

Record unresolved references explicitly.

## 18. Deliverables

Generate:

reports/modular_catalog/baseline.json
reports/modular_catalog/progress.md
reports/modular_catalog/component_catalog.json
reports/modular_catalog/model_catalog.csv
reports/modular_catalog/model_variants.csv
reports/modular_catalog/alias_mapping.csv
reports/modular_catalog/compatibility_matrix.csv
reports/modular_catalog/validation_results.csv
reports/modular_catalog/documentation_build.log
reports/modular_catalog/FINAL_REPORT.md

Update the actual source code, tests and documentation.

The final report must include:

- Initial and final Git revisions.
- Public API changes.
- All seven modular categories.
- Model families and selectable variants.
- Historical alias mappings.
- Hidden historical implementations.
- Component compatibility rules.
- Removed redundant catalog definitions.
- Tested modular workflows.
- Checkpoint compatibility results.
- Documentation build results.
- Unresolved scientific attribution.
- Remaining limitations.

## 19. Execution order

1. Inspect the current facade, registries and builders.
2. Establish regression references.
3. Define modular component contracts.
4. Expose the seven modular catalogs.
5. Implement modular experiment composition.
6. Validate supervised and reconstruction workflows.
7. Restructure predefined model metadata.
8. Correct model names and group variants.
9. Implement historical alias compatibility.
10. Hide experimental temporal presets.
11. Update documentation.
12. Run the complete test suite.
13. Build the documentation.
14. Generate the final report.

Work incrementally and preserve recoverable progress.

Actually implement the changes.

Prioritize public API clarity, scientific reproducibility
and ease of extension over unnecessary abstraction.

