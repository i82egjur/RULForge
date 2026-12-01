# RULForge: Technical Model Catalog

## Objective

Generate a comprehensive MODEL_CATALOG.md file at the
repository root describing every available predefined
model, architectural component and its main parameters.

Use the current implementation as the source of truth.

This is an inspection and documentation task.
Do not modify model implementations.

## 1. Inspect the library

Inspect:

- Public model registry.
- Encoder registry.
- Regressor registry.
- Decoder registry.
- Pretraining loss registry.
- Regression loss registry.
- Training protocols.
- Fine-tuning strategies.
- Model configuration files.
- Constructor signatures.
- Effective default hyperparameters.

Resolve inherited, overridden and dynamically assigned
configuration values.

Do not rely exclusively on existing documentation.

## 2. Global model comparison

Create a summary table containing every public
predefined model and configuration.

Columns:

- Model identifier.
- Encoder.
- Regressor.
- Decoder.
- Pretraining loss.
- Regression loss.
- Training protocol.
- Fine-tuning strategy.
- Prediction type.

Group variants under their canonical model family.

Distinguish historical aliases from independent models.

## 3. Individual model documentation

For every predefined model, document:

- Canonical identifier.
- Scientific reference.
- Architectural components.
- Layer-by-layer architecture.
- Input and output dimensions.
- Latent representation.
- Prediction type.
- Training stages.
- Pretraining and regression objectives.
- Fine-tuning strategy.
- Default hyperparameters.
- Available configurable parameters.
- Available variants.
- Implementation limitations.
- Source file locations.

Include a compact Mermaid architecture diagram
showing the actual computational pipeline.

## 4. Hyperparameter tables

For each model, separate hyperparameters into:

### Architecture parameters

- Hidden dimensions.
- Number of layers.
- Latent dimensions.
- Activation functions.
- Dropout.
- Attention configuration.
- Convolutional kernels.
- Other architecture-specific parameters.

### Pretraining parameters

- Learning rate.
- Batch size.
- Epochs.
- Optimizer.
- Weight decay.
- Early stopping.
- Loss weights.

### Regression and fine-tuning parameters

- Learning rate.
- Batch size.
- Epochs.
- Optimizer.
- Regression loss.
- Freezing policy.
- Regularization.

### Uncertainty parameters

Where applicable:

- Number of Monte Carlo samples.
- Ensemble size.
- Distribution parameters.
- Prior parameters.
- KL divergence weighting.

For each parameter provide:

| Parameter | Effective default | Type | Description |

Distinguish constructor defaults from effective
predefined model configuration defaults.

Do not invent missing parameter values.

## 5. Modular component catalog

Add independent sections for:

- Encoders.
- Regressors.
- Decoders.
- Pretraining losses.
- Regression losses.
- Training protocols.
- Fine-tuning strategies.

For each component document:

- Canonical identifier.
- Implementation class.
- Source file.
- Constructor parameters.
- Default values.
- Input and output contracts.
- Compatible components.
- Predefined models using it.

Group by computational functionality,
not by upstream repository.

## 6. Parameter counts

Instantiate models on CPU where possible.

Calculate:

- Total parameters.
- Trainable parameters.
- Encoder parameters.
- Regressor parameters.
- Decoder parameters.
- Auxiliary component parameters.

Use a common reference input configuration:

- Sequence length: 30.
- Input features: 14.

Explicitly identify models incompatible with this
configuration.

Do not modify architectures to make them compatible.

Report parameter counts separately for training
and inference where applicable.

## 7. Structural audit

Identify:

- Models sharing identical architectures.
- Models differing only in hyperparameters.
- Models differing only in loss functions.
- Models differing only in training protocols.
- Unused registered components.
- Redundant predefined configurations.

Report findings without modifying the implementation.

## 8. Validation

Verify that:

- Every public model is documented.
- Every public component is documented.
- All identifiers match the actual registries.
- All parameter names match constructor signatures.
- Effective defaults are correctly resolved.
- Architecture diagrams match actual implementations.
- Parameter counts are computed rather than estimated.

Do not run full training benchmarks.
Do not modify scientific implementations.

## 9. Deliverables

Generate:

MODEL_CATALOG.md
reports/model_catalog.json
reports/model_catalog_validation.md
scripts/generate_model_catalog.py

The Python script must allow regenerating the catalog
automatically after future library modifications.

Ensure deterministic ordering and reproducible output.

Actually generate all deliverables and execute
the catalog generator to validate its functionality.
