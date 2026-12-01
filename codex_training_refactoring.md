# RULForge v0.1: Training and Inference Refactoring

## Objective

Remove training/ and inference/ as independent
top-level packages.

Separate scientific recipes, configurable strategies
and internal execution mechanisms.

Actually implement the refactoring.

Work exclusively in:

    /home/regea/rul_lib-v0.1

Do not modify the original rul_lib repository.

## 1. Target responsibilities

Establish three distinct levels:

methods/
    Defines what is trained, the learning objectives,
    training stages and prediction procedures.

components/
    Contains configurable and reusable strategies
    and methodological components.

core/
    Contains internal execution mechanisms required
    to train and evaluate neural networks.

Classify implementations according to their actual
responsibilities, not their current filenames.

## 2. Target structure

Use the following structure as a reference:

rulforge/
    methods/
        direct_regression/
        pseudo_label/
        survival/
        similarity/
        representation_learning/

    components/
        generic/
            encoders/
            projectors/
            regressors/
            decoders/
            layers/
            losses/
            training/
            inference/

        direct_regression/
        pseudo_label/
        survival/
        similarity/

        representation_learning/
            fine_tuning/
            metric_learning/
            reconstruction/
            generative/

    core/
        training/
        inference/

    data/
    configs/
    evaluation/
    catalog.py

Create directories only when they contain necessary
implementations.

Do not create empty packages or artificial abstractions.

## 3. Inspect training infrastructure

Review every file currently inside training/.

Identify:

- Generic training loops.
- Validation loops.
- Optimization strategies.
- Optimizer construction.
- Learning rate scheduling.
- Early stopping.
- Checkpoint management.
- Fine-tuning strategies.
- Parameter freezing.
- Method-specific training procedures.
- Sampling strategies.
- Training callbacks.
- Device management.
- Redundant implementations.

Inspect all consumers before moving or deleting code.

## 4. Internal training engine

Move genuinely generic execution mechanisms into:

    core/training/

These may include:

- Training and validation loops.
- Batch execution.
- Forward and backward passes.
- Gradient updates.
- Device management.
- Internal training state.
- Checkpoint execution.

Consolidate repeated execution mechanisms.

Keep the engine independent of particular scientific
methods.

The engine must not import concrete methods or
contain method-specific conditional branches.

Avoid creating a monolithic universal trainer.

Use the minimum infrastructure necessary.

## 5. Generic training components

Move configurable, reusable training strategies into:

    components/generic/training/

Examples include:

- Early stopping policies.
- Optimization policies.
- Learning rate strategies.
- Gradient clipping strategies.
- Other existing configurable training policies.

Only retain classes that provide meaningful behaviour.

Do not introduce custom wrappers around native
PyTorch optimizers or schedulers unless they add
necessary functionality.

Distinguish configurable policies from internal
execution details.

## 6. Representation learning strategies

Move reusable fine-tuning strategies into:

    components/representation_learning/fine_tuning/

Inspect existing strategies involving:

- Joint optimization.
- Frozen encoders.
- Encoder fine-tuning.
- Layer freezing.
- Progressive unfreezing.
- Regressor-only training.

Consolidate equivalent implementations.

Expose fine_tuning as a constructor argument
where the scientific method supports it.

Example:

    model = CVAE(
        encoder=encoder,
        decoder=decoder,
        regressor=regressor,
        fine_tuning=JointFineTuning(),
    )

This example is conceptual.

Use actual existing classes and supported
constructor signatures.

Preserve each method's original default strategy.

Do not add fine-tuning parameters to methods
where they have no meaningful role.

## 7. Method-specific training

Move methodological components to the corresponding
components/ family.

For example:

- Contrastive pair sampling:
  representation_learning/metric_learning/

- Reconstruction-specific training operations:
  representation_learning/reconstruction/

- Adversarial optimization:
  representation_learning/generative/

- Ensemble member training:
  direct_regression/ensemble/

- Teacher/student operations:
  pseudo_label/

- Survival-specific training operations:
  survival/

- Reference trajectory learning:
  similarity/

Place reusable operations at the narrowest common
scope of their actual consumers.

If an operation only defines the scientific recipe
of one method, keep it inside that method class
or its private implementation.

Do not create a component solely to relocate
a few lines of method-specific code.

## 8. Scientific recipes

Each class inside methods/ must define its own
scientific learning recipe.

The recipe determines:

- Required components.
- Required input data.
- Loss functions.
- Training stages.
- Pretraining.
- Fine-tuning.
- Parameter freezing.
- Prediction procedure.

The method delegates generic execution to core/
and reusable strategies to components/.

Do not duplicate training loops across methods.

Do not move complete scientific recipes into
generic training components.

Preserve the distinction between scientific
methodology and execution infrastructure.

## 9. Refactor inference

Inspect every file inside inference/.

Separate:

A. Generic internal prediction mechanisms.

B. Configurable inference strategies.

C. Method-specific predictive procedures.

Move generic internal execution into:

    core/inference/

Examples:

- Batch prediction.
- Device transfers.
- Evaluation mode management.
- Internal prediction collection.

Move reusable configurable inference strategies into:

    components/generic/inference/

Where their actual scope is generic.

Move method-specific strategies into their
corresponding component families.

Inspect:

- Monte Carlo Dropout.
- Bayesian weight sampling.
- Ensemble aggregation.
- Predictive distribution construction.
- Uncertainty decomposition.
- Survival prediction.
- Quantile estimation.
- Predictive intervals.
- Similarity-based prediction.

Preserve mathematical differences between
these predictive procedures.

Do not classify every probabilistic operation
as a generic inference strategy.

## 10. Dependency direction

Maintain the following dependency principles:

    methods -> components
    methods -> core
    components -> core

Core execution must not depend on concrete
scientific methods.

Generic components must not depend on
method-specific components.

Avoid circular imports.

The execution engine should interact with
components through existing minimal contracts.

Do not introduce abstract interfaces solely
to enforce a directory structure.

## 11. Minimize code

For every affected file, determine whether it
should be:

- Retained.
- Simplified.
- Consolidated.
- Migrated.
- Removed.

Remove:

- Duplicate training loops.
- Duplicate inference loops.
- Unused classes.
- Redundant callbacks.
- Unnecessary selectors.
- Obsolete registries.
- Configuration wrappers.
- Legacy signatures.
- Compatibility-only modules.
- Unnecessary argument forwarding.
- Dead code.

Maintain one class per Python file.

Do not merely move redundant code into another
directory.

Prefer composition and parameterization.

Do not introduce builders or factories.

## 12. Public API

Preserve direct class instantiation.

The user must be able to configure compatible
components through explicit constructors.

Preserve:

    model = MethodClass(...)
    model.fit(...)
    model.predict(...)

Expose configurable training or inference strategies
only where they provide meaningful flexibility.

Do not expose internal execution mechanisms as
public scientific methods.

Remove obsolete imports from:

    rulforge.training
    rulforge.inference

Do not retain legacy facade packages.

Update all active consumers to their canonical paths.

## 13. Scientific preservation

Preserve:

- Training objectives.
- Effective default parameters.
- Optimization procedures.
- Learning stages.
- Parameter freezing.
- Gradient propagation.
- Early stopping behaviour.
- Predictive distributions.
- Uncertainty semantics.
- Ensemble independence.
- Censoring support.
- Current checkpoint behaviour.

Do not modify mathematical formulations.

Do not reintroduce removed unpublished methods.

Do not restore the former models/, architectures/,
losses/ or learning/ implementation trees.

## 14. Execution strategy

Work incrementally:

1. Inspect training/ and inference/.
2. Identify duplicated implementations.
3. Extract necessary internal execution mechanisms.
4. Migrate generic configurable strategies.
5. Migrate method-specific components.
6. Simplify scientific recipes.
7. Update imports and constructors.
8. Remove obsolete top-level packages.
9. Validate affected behaviour.
10. Update documentation.

Implement changes immediately after identifying
their correct destination.

Do not spend excessive tokens on planning.

Do not repeat previous repository-wide audits.

Maintain a concise progress file:

    reports/training_refactoring/PROGRESS.md

## 15. Lightweight validation

Use the existing environment:

    Conda: k40
    Python: 3.7.12
    PyTorch: 1.0.1

Do not upgrade or install dependencies.

Verify that rulforge is imported from rul_lib-v0.1.

Reuse existing baseline and migration reports.

Perform targeted checks for:

- Public method construction.
- Component injection.
- Minimal supervised training.
- Minimal representation pretraining.
- Fine-tuning and parameter freezing.
- Adversarial training, if affected.
- Ensemble member independence.
- Probabilistic inference.
- Survival prediction.
- Current checkpoint restoration.

Use synthetic data whenever possible.

Use FD001 only when real data is required.

Run sequentially.

Do not repeat full benchmarks or entire test suites.

Distinguish existing failures from newly
introduced regressions.

## 16. Documentation

Update:

    CODE_STRUCTURE.md
    MODEL_CATALOG.md
    README.md
    docs/

Document:

- Internal execution infrastructure.
- Public configurable training strategies.
- Public configurable inference strategies.
- Method-specific learning recipes.
- Canonical import paths.
- Current constructor signatures.

Remove references to obsolete top-level packages.

Build documentation once using:

    python -m sphinx

Use an existing compatible documentation environment.

Missing Sphinx must not block implementation.

## 17. Deliverables

Generate:

    reports/training_refactoring/FINAL_REPORT.md

Include:

- Original and final package structures.
- Migrated training mechanisms.
- Migrated inference mechanisms.
- Configurable strategies.
- Removed classes and files.
- Remaining justified abstractions.
- Lines of code before and after.
- Targeted validation results.
- Remaining limitations.

Distinguish moved code from genuinely deleted code.

## 18. Acceptance criteria

The task is complete only when:

- training/ no longer exists as a top-level package.
- inference/ no longer exists as a top-level package.
- Internal execution mechanisms reside in core/.
- Configurable strategies reside in components/.
- Scientific recipes reside in methods/.
- No active imports depend on obsolete paths.
- Existing scientific functionality is preserved.
- Direct class construction remains functional.
- Targeted training and prediction checks pass.

Do not commit inside the Codex sandbox.

Do not allow Git metadata permissions to block
implementation.

Actually implement the refactoring.

Prioritize simplicity, scientific correctness
and minimal code duplication.
