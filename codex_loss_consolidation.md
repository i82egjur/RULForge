# RULForge: Global Loss and Metric Consolidation

## Objective

Audit and consolidate all mathematical objectives,
loss functions and evaluation metrics in RULForge.

Do not limit the analysis to squared error, NLL
and CRPS.

Identify every repeated mathematical computation
across the entire library and consolidate equivalent
implementations.

Actually implement the changes.

## 1. Global inventory

Inspect the current implementations in:

- losses/
- evaluation/
- learning/
- training/
- inference/
- models/
- Other packages containing mathematical objectives.

Identify every loss function and evaluation metric,
including computations embedded directly inside
training methods or model classes.

For each implementation, document:

- Class or function.
- Source file.
- Mathematical formulation.
- Input and output contracts.
- Configurable parameters.
- Reduction conventions.
- Distribution assumptions.
- Sampling conventions.
- Masking and censoring.
- Consumers.
- Equivalent or partially equivalent implementations.

Complete the inventory before modifying the code.

Generate:

    reports/loss_consolidation/INVENTORY.md

## 2. Identify mathematical duplication

Compare all identified implementations.

Investigate repeated computations involving:

- MSE.
- RMSE.
- NRMSE.
- Sampled RMSE.
- MAE.
- Absolute error.
- Negative log-likelihood.
- CRPS.
- KL divergence.
- Reconstruction error.
- Contrastive objectives.
- Temporal objectives.
- Ranking losses.
- Distance functions.
- Similarity functions.
- Survival likelihoods.
- Regularization terms.
- Composite losses.
- Any other existing mathematical objectives.

This list is not exhaustive.

Inspect every existing loss and metric, regardless
of whether it appears in this list.

Do not assume that different names imply different
mathematical formulations.

Do not assume that identical names imply equivalent
implementations.

## 3. Consolidation criteria

For every group of related implementations, determine
whether their differences are due to:

- Hyperparameters.
- Reduction operations.
- Normalization.
- Input dimensions.
- Distribution parameterization.
- Sampling.
- Weighting.
- Masking.
- Censoring.
- Numerical stabilization.
- Additional mathematical terms.
- Genuinely different mathematical formulations.

Apply the following rules:

A. Identical formulations:

   Maintain one canonical implementation.

B. Configurable differences:

   Maintain one parameterizable implementation.

C. Partially shared computations:

   Extract and reuse the common mathematical operation.

D. Composite objectives:

   Compose existing losses rather than duplicating them.

E. Mathematically distinct formulations:

   Preserve independent implementations.

Do not force unrelated objectives into a single
monolithic class with numerous conditional branches.

## 4. Squared error family

Consolidate compatible variants of:

- MSE.
- RMSE.
- NRMSE.
- Sampled RMSE.
- RMSE combined with BCLE.
- Other squared error variants.

Prefer a single configurable SquaredErrorLoss.

Preserve:

- Root application.
- Normalization conventions.
- Sample aggregation order.
- Reduction dimensions.
- Numerical stabilization.
- Gradient behaviour.

If BCLE is an independent mathematical objective,
reuse it through loss composition.

Inspect the actual BCLE implementation before deciding.

## 5. NLL family

Review all negative log-likelihood implementations.

Consolidate shared computations into a canonical
NLLLoss wherever mathematically appropriate.

Reuse existing distribution-specific implementations.

Distinguish:

- Gaussian likelihood.
- Weibull likelihood.
- Mixture likelihood.
- Sampled likelihood.
- Temporal likelihood.
- Censored likelihood.
- Other implemented distributions.

Preserve distribution parameterizations and numerical
stabilization.

Do not confuse mixture likelihood with the mean
of individual component likelihoods.

Preserve mathematically distinct partial likelihood
and survival objectives.

## 6. CRPS family

Review all CRPS implementations.

Consolidate compatible variants into CRPSLoss.

Preserve differences between:

- Analytical CRPS.
- Empirical CRPS.
- Monte Carlo estimators.
- Numerical integration.
- Biased and unbiased estimators.
- Distribution-specific computations.

Temporal CRPS should reuse the canonical CRPS
implementation if only its operands differ.

Do not classify every kernel-based scoring rule
as CRPS.

## 7. All remaining loss families

Apply the same consolidation process to every other
identified loss family.

Pay particular attention to:

- Repeated contrastive losses.
- Repeated KL divergence implementations.
- Repeated reconstruction objectives.
- Repeated distance calculations.
- Repeated regularization penalties.
- Losses differing only in weighting.
- Losses named after individual published methods.

Do not create a separate mathematical implementation
solely because a scientific method uses it.

Preserve method-specific objectives when they are
genuinely different.

## 8. Losses and evaluation metrics

Identify computations duplicated between training
losses and evaluation metrics.

For example:

- MSE loss and MSE metric.
- RMSE loss and RMSE metric.
- NLL loss and NLL metric.
- CRPS loss and CRPS metric.
- MAE loss and MAE metric.
- Other repeated scoring functions.

Both subsystems should reuse the same underlying
mathematical implementation.

Preserve their distinct responsibilities:

Loss:
    Differentiable optimization objective.

Metric:
    Evaluation and reporting.

Do not replace differentiable computations with
NumPy conversions or detached tensors.

Preserve dataset-level metric aggregation.

In particular, do not assume that averaging batch
RMSE values is equivalent to computing global RMSE.

Preserve the existing evaluation API and NaN
conventions for non-applicable metrics.

## 9. Composite objectives

Review every loss containing multiple mathematical
terms.

Examples:

- Reconstruction + KL divergence.
- RMSE + BCLE.
- Regression + regularization.
- NLL + auxiliary losses.
- CRPS + regularization.
- Contrastive + regression objectives.

Reuse existing composition mechanisms where possible.

If needed, introduce a minimal configurable
CompositeLoss implementation.

Preserve:

- Individual objectives.
- Loss weights.
- Dynamic weighting.
- Different operands for each objective.
- Reduction conventions.
- Gradient propagation.

Do not duplicate existing loss calculations inside
composite objectives.

## 10. Mathematical primitives

Identify repeated low-level computations such as:

- Squared differences.
- Absolute differences.
- Pairwise distances.
- Cosine similarity.
- Gaussian log probabilities.
- Distribution CDFs.
- Survival probabilities.
- KL divergence.
- Pairwise sample differences.

Assign each operation to its natural functional owner.

Reuse existing distribution classes, loss classes
and architectural components.

Do not introduce a generic mathematical Utils class.

Preserve the existing rule of one class per Python file.

Standalone functions must have a justified functional
owner or represent a genuinely transversal primitive.

## 11. Architecture and organization

Follow the current RULForge structure.

Maintain:

- One class per Python file.
- Packages organized by mathematical responsibility.
- Existing abstract loss interfaces.
- Composition over inheritance.
- Parameterization over duplicated classes.
- Direct public class imports.

Do not introduce parallel registries.

Do not create unnecessary wrappers.

Remove obsolete implementations after migrating
their consumers.

## 12. Preserve existing methods

Update all affected:

- Model constructors.
- Loss registries.
- Learning protocols.
- Training strategies.
- Evaluation metrics.
- Predefined configurations.
- Hyperparameter presets.
- Imports and exports.
- Documentation.

Preserve every existing scientific method and its
effective mathematical objective.

Historical loss identifiers may resolve to different
configurations of the same canonical implementation.

Do not create duplicate classes solely to preserve
historical identifiers.

Do not modify scientific formulations.

## 13. Lightweight validation

Use the existing k40 Conda environment.

Do not update dependencies.

Compare original and consolidated implementations
using small synthetic tensors.

Validate one representative case per distinct
mathematical behaviour.

Check:

- Numerical loss values.
- Representative gradients.
- Reduction semantics.
- Sampling conventions.
- Normalization.
- Censored observations where applicable.
- Composite objective weighting.
- Evaluation metric aggregation.

Do not run full training benchmarks.

Do not execute the complete test suite.

Do not perform hyperparameter optimization.

Keep validation proportional to the changes.

## 14. Documentation

Update Sphinx and the existing catalogs.

Document each canonical loss once.

Present configurable variants through expandable
sections.

Explain which evaluation metrics reuse the same
mathematical implementation.

Include mathematical definitions and concise examples.

Regenerate MODEL_CATALOG.md if applicable.

Build Sphinx once after completing the changes.

## 15. Deliverables

Generate:

    reports/loss_consolidation/INVENTORY.md
    reports/loss_consolidation/FINAL_REPORT.md
    reports/loss_consolidation/mapping.csv

The CSV must contain:

    original_implementation
    source_file
    mathematical_family
    canonical_implementation
    configuration
    consumers
    consolidation_status
    justification

The final report must quantify:

- Loss implementations before and after.
- Metric implementations before and after.
- Repeated mathematical computations eliminated.
- Classes and files removed.
- Lines of code removed.
- Canonical loss families.
- Shared computations between losses and metrics.
- Composite objectives consolidated.
- Numerical validation results.
- Remaining mathematically justified differences.

Actually implement the consolidation.

Do not stop after identifying duplication.

Prioritize mathematical correctness, code reduction,
simplicity and scientific reproducibility.
