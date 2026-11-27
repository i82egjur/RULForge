# CeRULEo Integration and Architecture Refactoring

## Objective

Refactor the recently integrated CeRULEo models to follow
the existing RULForge architecture and eliminate redundant
implementations.

The affected models are:

- CNLSTM
- InceptionTime
- MSWRLRCN
- MVCNN
- MultiScaleConvolutional
- MultiTaskRUL
- XCM
- XiangQiangJianQiao

Actually implement the changes and validate them.

## 1. Architectural audit

Inspect the recently implemented CeRULEo models and compare
their internal components against the existing architecture
modules.

Identify:

- Encoders.
- Regression heads.
- Auxiliary prediction heads.
- Convolutional blocks.
- Recurrent components.
- Attention mechanisms.
- Feature extraction.
- Repeated network compositions.
- Hardcoded hyperparameters.
- Duplicated training and evaluation functionality.

Determine which functionality already exists in RULForge.

## 2. Extract architectural components

Move neural network implementations from models/ into
the existing architectures/ module.

Follow the current organizational conventions:

- Encoders into the encoder module.
- Regressors into the regressor module.
- Auxiliary reusable neural blocks into the corresponding
  architecture modules.
- Method-specific losses into losses/.
- Training procedures into trainers/.
- Predefined hyperparameters into configs/.

Do not create additional directories unless necessary.

Keep models/ exclusively for concrete published methods
that compose and orchestrate these components.

The user must still be able to instantiate every published
model directly without manually selecting its components.

## 3. Encoder consolidation

Compare the CeRULEo encoders with all existing encoders.

Reuse existing implementations whenever mathematically
and architecturally equivalent.

Consolidate encoders differing only in:

- Hidden dimensions.
- Number of layers.
- Convolutional filters.
- Kernel sizes.
- Dropout.
- Activation functions.
- Pooling configurations.

Express these differences through hyperparameters.

Preserve separate encoders when their computational
mechanisms genuinely differ.

Do not create one encoder class per publication if
an existing configurable encoder can reproduce it.

Do not create monolithic encoders with excessive
conditional branches.

## 4. Regressor consolidation

Inspect every regression head introduced by CeRULEo.

Reuse existing linear, MLP and recurrent regressors
where equivalent.

Remove duplicated dense prediction networks.

Move architecture-specific default dimensions and
activation functions into predefined configurations.

Preserve original output activations and initialization.

Pay particular attention to MultiTaskRUL, which requires
both RUL regression and auxiliary failure prediction.

Do not discard its auxiliary prediction task.

## 5. Auxiliary components

Inspect new convolutional, recurrent, multiscale and
attention blocks.

Reuse existing components when equivalent.

Extract genuinely reusable blocks into architectures/.

Keep architecture-specific small blocks inside their
corresponding encoder module.

Do not create a separate file or class for every
minor neural operation.

Avoid turning components/ into a collection of
complete model implementations.

## 6. Model composition

Simplify the concrete CeRULEo model classes.

They should primarily:

- Load their predefined configuration.
- Instantiate the required encoder and regressor.
- Instantiate auxiliary components when required.
- Compose the forward computation.
- Expose the standard prediction interface.

Remove redundant inheritance, forwarding methods,
architectural definitions and unnecessary wrappers.

Use the existing architecture registry where appropriate.

Preserve each original CeRULEo implementation as a
directly accessible predefined methodology.

Advanced component customization must remain optional.

## 7. Training and evaluation

Reuse the existing polymorphic training framework.

Use the supervised trainer for compatible methodologies.

Preserve specialized multi-task training behaviour
for MultiTaskRUL.

Remove any duplicated:

- Training loops.
- Validation loops.
- Optimizer initialization.
- DataLoader construction.
- Feature extraction.
- Prediction procedures.
- Evaluation metrics.

Use the centralized Evaluator and JSON reporting.

Ensure feature extraction is applied exactly once.

## 8. Hyperparameters

Move hardcoded architecture and training defaults into
the existing configuration system.

Preserve the original CeRULEo values.

Avoid duplicated defaults between model constructors,
architecture constructors and configuration files.

Do not invent new hyperparameters.

## 9. Scientific fidelity

Preserve the previously implemented CeRULEo behaviour:

- Network topology.
- Parameter counts.
- Weight initialization.
- Activation functions.
- Padding.
- Tensor transformations.
- Recurrent dropout.
- Loss functions.
- Regularization.
- Gradient propagation.
- Auxiliary outputs.

Do not merge architectures that are only superficially
similar.

Preserve upstream source references, commit SHA,
copyright notices and MIT license attribution.

## 10. Remove redundant code

After integrating the components:

- Delete superseded architecture definitions.
- Delete duplicated regression heads.
- Delete unused classes and functions.
- Delete redundant wrappers.
- Delete obsolete imports and configuration entries.
- Delete unnecessary import-only modules.
- Remove empty directories and Python caches.

Inspect dynamic registries, configuration references
and public exports before deletion.

Preserve all public published methodologies.

The objective is to reduce actual code duplication,
not merely relocate code to another directory.

## 11. Validation

For every affected model:

- Verify public imports and configuration loading.
- Compare parameter counts before and after.
- Compare forward outputs using identical weights.
- Compare losses and gradients.
- Verify optimizer updates.
- Verify feature extraction compatibility.
- Verify unified evaluation and JSON generation.

Run lightweight integration tests on:

- C-MAPSS FD001 without feature extraction.
- FEMTO1 with the default feature extractor.

Maintain Python 3.7.12 and PyTorch 1.0.1 compatibility.

Do not introduce dependencies.
Do not repeat full training experiments unnecessarily.
Execute GPU experiments sequentially.

## 12. Documentation

Preserve and update NumPy-style docstrings.

Ensure documentation remains compatible with Sphinx.

Generate reports/ceruleo_refactoring.md containing:

- Extracted encoders and regressors.
- Reused existing architectures.
- New reusable components.
- Deleted redundant implementations.
- Model-to-architecture mapping.
- Active lines of code before and after.
- Validation results.
- Remaining limitations.

## Execution rules

Actually modify the repository and execute validation.

Do not redesign the entire library.

Follow existing architectural conventions.
Prioritize readability, simplicity and scientific fidelity.
Preserve historical experimental results.

Begin by comparing the eight CeRULEo implementations
against the existing architecture catalog.
