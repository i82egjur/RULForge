# RULForge: Integration of CeRULEo Models

## Objective

Port all eight models from the CeRULEo Keras catalog
to native PyTorch and integrate them into RULForge.

The upstream source directory will be provided separately.

Models:

- CNLSTM
- InceptionTime
- MSWRLRCN
- MVCNN
- MultiScaleConvolutional
- MultiTaskRUL
- XCM
- XiangQiangJianQiao

Actually implement and validate every model.

## Environment

Python 3.7.12
PyTorch 1.0.1
Conda environment: k40
GPU: Tesla K40c

Do not install or upgrade dependencies.
Do not require sudo.
Do not introduce TensorFlow, Keras or Lightning
as runtime dependencies.

## 1. Upstream audit

Inspect the original CeRULEo implementations,
including associated:

- Layers.
- Loss functions.
- Training procedures.
- Dataset transformations.
- Hyperparameters.
- Publications.
- Examples and tests.

Inspect dependencies outside the catalog directory
when required to understand the complete methodology.

Record the upstream commit SHA and source files.

Check whether equivalent implementations already
exist in RULForge before adding new models.

Do not introduce duplicate implementations.

## 2. Architectural fidelity

Preserve:

- Network topology.
- Layer dimensions.
- Convolutional kernels.
- Padding and stride.
- Activation functions.
- Pooling operations.
- Tensor transformations.
- Weight initialization.
- Bias initialization.
- Dropout and recurrent dropout.
- Regularization.
- Output activation functions.

Explicitly investigate differences between Keras
and PyTorch semantics.

Implement equivalent operations using PyTorch 1.0.1
where native equivalents are unavailable.

Do not silently substitute recurrent dropout with
ordinary dropout.

Check convolutional padding, flatten ordering,
LSTM gate ordering and batch normalization semantics.

Document any unavoidable numerical or methodological
differences.

## 3. RULForge integration

Follow the current repository structure.

Do not redesign the existing library.

Reuse existing:

- Encoders.
- Regressors.
- Neural components.
- Architecture registries.
- Loss functions.
- Trainers.
- Feature extractors.
- Data preprocessing.
- Evaluation utilities.

Introduce new components only when existing ones
cannot faithfully reproduce the upstream behaviour.

Keep models/ as the user-facing catalog of complete
predefined scientific methodologies.

Every imported model must be directly accessible
without requiring users to assemble architectures,
losses and trainers manually.

Advanced component customization must remain optional.

Avoid unnecessary classes, wrappers and abstractions.

## 4. Hyperparameter configuration

Store predefined configurations using the existing
RULForge configuration system.

Preserve all documented CeRULEo default values.

Distinguish between:

- Architecture hyperparameters.
- Training hyperparameters.
- Dataset-specific parameters.
- Required parameters without upstream defaults.

Do not invent undocumented paper hyperparameters.

If an experimental default is necessary, explicitly
identify it as a RULForge benchmark configuration.

Do not perform hyperparameter optimization.

## 5. Training integration

Use the existing supervised trainer whenever possible.

Preserve original:

- Optimization objectives.
- Optimizers.
- Learning rates.
- Loss reductions.
- Regularization.
- Sample weighting.
- Training stages.

Implement additional training behaviour only when
scientifically necessary.

Pay particular attention to MultiTaskRUL.

Inspect its original composite loss, target generation,
RUL head, failure prediction head and loss weighting.

Preserve the auxiliary prediction task.

Do not reduce MultiTaskRUL to conventional single-output
RUL regression merely to reuse the supervised trainer.

Extend the existing trainer with a reusable multi-task
mechanism if required.

## 6. Dataset integration

Reuse the existing rul_datasets integration.

Support:

- C-MAPSS FD001 without feature extraction.
- FEMTO1 with the shared configurable feature extractor.

Preserve the original dataset partitions.

Avoid data leakage.

Do not create separate bearing implementations.

Apply feature extraction exactly once.

Validate input dimensions, sequence lengths and
architecture-specific minimum window requirements.

Do not silently change the architecture to accommodate
incompatible input dimensions.

## 7. Evaluation

Use exclusively the existing centralized Evaluator.

Generate standard JSON evaluation reports.

Report existing applicable metrics:

- RMSE.
- MAE.
- NASA Score for FD001.
- PHM2012 Score for FEMTO1.
- Representation metrics when available.

Unavailable probabilistic metrics must remain null.

Do not interpret auxiliary failure probabilities
as predictive RUL distributions.

For MultiTaskRUL, preserve auxiliary predictions
and evaluate them separately where appropriate.

Do not duplicate metric implementations.

## 8. Validation

For every model:

- Verify public imports.
- Verify default configuration loading.
- Verify initialization.
- Verify parameter counts.
- Verify intermediate tensor dimensions.
- Verify forward propagation.
- Verify backward propagation.
- Verify optimizer updates.
- Verify finite losses and predictions.
- Verify checkpoint serialization.
- Verify unified evaluation.

Where an existing Keras reference environment is
available, compare outputs using equivalent weights.

Otherwise, use controlled numerical tests and document
that cross-framework equivalence remains unverified.

Run lightweight end-to-end training tests on FD001
and FEMTO1.

Run GPU experiments sequentially.

Do not repeat expensive full training experiments.

Do not mark models as PASSED without successful tests.

Distinguish implementation validation from reproduction
of published experimental results.

## 9. Documentation and attribution

Add English NumPy-style docstrings compatible with
the existing Sphinx documentation conventions.

Document:

- Original publications.
- Architecture.
- Training objectives.
- Tensor dimensions.
- Hyperparameters.
- Usage examples.
- Known limitations.
- CeRULEo source references.
- Upstream commit SHA.

Preserve the complete upstream MIT license and
copyright notices in the appropriate third-party
license directory.

Clearly identify implementations adapted from CeRULEo.

Distinguish faithful ports of CeRULEo implementations
from verified reproductions of the original papers.

## 10. Deliverables

Generate:

reports/ceruleo_integration.md
reports/ceruleo_model_status.csv
reports/ceruleo_fd001_results.csv
reports/ceruleo_femto1_results.csv
reports/ceruleo_equivalence.md

The status CSV must include:

model
upstream_commit
source_file
existing_duplicate
implementation_status
architecture_equivalence
numerical_equivalence
fd001_status
femto1_status
notes

Update progress after completing each model.

## Execution rules

Implement one model at a time.

Reuse existing infrastructure.
Preserve all previously supported RULForge models.
Do not modify original datasets.
Do not fabricate validation results.
Do not introduce placeholder implementations.
Do not unnecessarily reorganize the repository.

Prioritize scientific fidelity, readability and
consistency with the existing public API.

Begin by inspecting the upstream source and current
RULForge architecture.

Upstream source directory: 
