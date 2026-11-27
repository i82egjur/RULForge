# RULForge: Final Architecture and Developer Experience Review

## 1. Objective

Perform a comprehensive architectural review and
reorganization of the entire RULForge repository.

The library is intended for public release as a scientific
Python library for Remaining Useful Life estimation.

The final structure must be intuitive, consistent,
maintainable and easy to document.

A researcher unfamiliar with the project should understand
its organization by reading the future documentation and
navigating its source code.

Actually implement justified architectural improvements.

Prioritize simplicity and scientific correctness over
design patterns and excessive modularity.

## 2. Environment

Repository: /home/regea/rul_lib
Conda environment: k40
Python: 3.7.12
PyTorch: 1.0.1
GPU: NVIDIA Tesla K40c

Do not introduce or upgrade dependencies.
Do not require sudo.
Execute GPU experiments sequentially.

## 3. Comprehensive repository audit

Inspect the entire repository before making changes.

Identify:

- Public interfaces.
- Internal implementation modules.
- Published model implementations.
- Architectural building blocks.
- Training procedures.
- Loss functions.
- Data preprocessing.
- Evaluation procedures.
- Hyperparameter configurations.
- Experiment entry points.
- Tests and examples.
- Legacy code.
- Generated artifacts.
- Development scripts.
- Unnecessary abstraction layers.
- Circular dependencies.
- Redundant module organization.

Identify the actual dependency graph between modules.

Measure active lines of code, files, classes and modules
before refactoring.

Create reports/project_architecture_audit.md.

Do not assume previous refactoring decisions were optimal.

## 4. Repository organization

Review the entire directory structure.

Prefer clear, conventional and descriptive names.

Consider the following responsibilities:

models/
architectures/
trainers/
losses/
data/
evaluation/
configs/
tests/
examples/
docs/

Adapt this structure to the actual implementation.

Rename refactor_trainer/ to trainers/ if appropriate.

Remove obsolete development-oriented directory names.

Determine whether data_preprocessing/ should be renamed
to data/ and simplified.

Avoid unnecessary nested directories.

Do not create directories without a clear responsibility.

Keep historical code and generated reports isolated
from the distributable library.

Review whether the current Python package layout is
appropriate for eventual public distribution.

Do not introduce packaging complexity unnecessarily.

## 5. Models directory: primary public interface

The models/ directory must represent predefined
implementations of published RUL methodologies.

Users must not need to manually assemble architectures,
losses and trainers to reproduce an existing paper.

Preserve every scientifically distinct published method.

Each published method must have:

- A clear and recognizable name.
- A directly accessible public interface.
- Predefined architecture configuration.
- Predefined loss configuration.
- Predefined training procedure.
- Predefined hyperparameters.
- Consistent fit, prediction and evaluation behaviour.

Preserve the original methodology as the default.

Advanced customization must remain optional.

Do not replace published implementations with an
unstructured collection of arbitrary combinations.

Review whether each concrete model class is necessary.

Remove redundant inheritance, duplicated compositions
and unnecessary forwarding methods.

Keep method-specific forward computations when required.

Organize methods using consistent file and class names.

Do not create an additional facade class for each method
if the existing public interface can provide this behaviour.

## 6. Scientific reproducibility

Preserve the existing implementation of each publication.

Inspect available references, original configurations,
historical implementations and existing documentation.

Distinguish between:

- Faithful published implementations.
- Implementation adaptations.
- Methodological extensions.
- Experimental variants.
- Unverified reproductions.

Do not claim exact reproduction without evidence.

Record discrepancies between the available implementation
and the documented original methodology.

Do not silently modify architectures, objectives,
hyperparameters or training procedures.

Preserve distinct published methods even when they
share most architectural components.

## 7. Architecture module

Review all architecture implementations.

Maintain clear responsibilities for:

- Encoders.
- Regressors.
- Decoders.
- Generators.
- Reusable neural components.

Merge architectures differing exclusively in configurable
hyperparameters.

Preserve separate architectures when their computational
mechanisms genuinely differ.

Review the components/ directory.

Remove complete models and training-specific functionality
from components/.

Retain only cohesive, reusable neural building blocks.

Integrate small architecture-specific components into
their corresponding modules when appropriate.

Avoid unnecessary factories, registries and wrappers.

Do not create universal architectures with excessive
conditional branches.

Use explicit public interfaces instead of accessing
internal network attributes directly.

Ensure parameter registration, initialization and
gradient propagation remain unchanged.

## 8. Training module

Review the existing trainer hierarchy.

Preserve training categories justified by actual
differences in the learning procedure:

- Supervised.
- Relational.
- Reconstruction.
- Dynamics.
- Adversarial.
- Generative.

Consolidate trainers when their differences can be
expressed through existing strategies or configuration.

Use inheritance for genuinely shared lifecycle behaviour.

Use composition for overlapping learning mechanisms.

Avoid excessive inheritance and trivial subclasses.

Encapsulate:

- Training and validation loops.
- Optimization.
- Device management.
- Checkpointing.
- Early stopping.
- Prediction.
- Fine-tuning.
- Logging.

Keep sampling and optimization strategies only when
they provide meaningful reuse.

Trainers must not contain hardcoded model architectures
or duplicated mathematical loss implementations.

## 9. Data module

Review and simplify all data-related functionality.

Separate responsibilities clearly:

- Dataset loading.
- Partitioning.
- Normalization.
- Window generation.
- Feature extraction.
- Dataset construction.
- Sampling.
- DataLoader construction.

Keep methodology-specific batch orchestration within
the corresponding trainer or sampling strategy.

Preserve trajectory metadata, timestamps, censoring
and label availability.

Preserve the existing configurable feature extractor.

Ensure feature extraction is applied exactly once.

Maintain support for conventional sensor data and
bearing vibration data through the same model interfaces.

Prevent data leakage.

## 10. Loss and evaluation modules

Review the separation between training objectives
and evaluation metrics.

Consolidate duplicated mathematical primitives where
appropriate.

Preserve gradient propagation in training losses.

Maintain a single public evaluation entry point.

Preserve:

- Representation metrics.
- Deterministic regression metrics.
- Probabilistic regression metrics.
- Configurable metric selection.
- JSON report generation.

Unavailable metrics must be serialized as null
with an explicit reason.

Avoid unnecessary classes containing only trivial
forwarding methods.

## 11. Configuration system

Review all predefined hyperparameter configurations.

Preserve paper-specific default values.

Avoid redundant configuration files and excessive nesting.

Separate:

- Model architecture parameters.
- Training parameters.
- Loss parameters.
- Dataset parameters.
- Evaluation parameters.

Provide a consistent mechanism for overriding individual
hyperparameters.

Users should not need to understand the complete internal
configuration hierarchy.

Validate configurations before training.

Reject unsupported component combinations explicitly.

## 12. Public API and user experience

Design the public interface around three user profiles.

### Standard user

Load a predefined published method, select a dataset,
train, predict and evaluate.

This should require minimal boilerplate.

### Researcher

Load a predefined method and modify selected:

- Hyperparameters.
- Encoders.
- Regressors.
- Losses.
- Feature extractors.
- Training strategies.

### Developer

Implement custom architectures, losses or training
procedures using existing public interfaces.

Provide consistent naming across all methods.

Review constructor signatures.

Avoid exposing internal implementation details.

Review existing registries and factories.

Users should not need to manually interact with every
registry to perform a standard experiment.

Provide descriptive exceptions and clear error messages.

Maintain one coherent public API rather than several
competing entry points.

Do not introduce a GUI or web framework.

## 13. Module cohesion and code readability

Review every active Python module.

Identify files containing:

- Only imports.
- Only aliases.
- Trivial wrappers.
- Redundant compatibility interfaces.
- Very small classes.
- Fewer than 50 substantive lines.

Consolidate fragmented modules when their responsibilities
are closely related.

Do not use file length as an automatic deletion criterion.

Preserve necessary public exports and cohesive components.

Improve:

- Naming conventions.
- Constructor signatures.
- Function length.
- Import organization.
- Type annotations.
- Public docstrings.
- Error messages.

Remove comments that merely repeat the code.

Preserve comments explaining scientific decisions.

Prefer explicit implementation over clever abstractions.

## 14. Dependency direction

Establish clear dependency boundaries.

Architectures and losses must not depend on concrete
published model implementations.

Data utilities must not depend on specific trainers.

Evaluation must remain independent of concrete models.

Trainers should operate on injected components.

Published models may compose architectures, losses,
trainers and predefined configurations.

Avoid circular dependencies.

Avoid global mutable state.

Avoid duplicated sources of configuration defaults.

## 15. Legacy and cleanup

Identify remaining legacy compatibility layers.

Remove obsolete internal APIs when no longer necessary.

Remove unused classes, functions and modules.

Remove redundant model aliases and obsolete configurations.

Remove generated caches and temporary development files.

Remove empty directories.

Preserve datasets, historical experimental results,
Git history and the unused_code/ archive.

Ensure active code never depends on unused_code/.

Do not delete existing user changes indiscriminately.

Inspect Git status before making changes.

## 16. Testing

Validate every active predefined methodology.

Verify:

- Public imports.
- Configuration loading.
- Default model initialization.
- Custom hyperparameter overrides.
- Architecture compatibility.
- DataLoader construction.
- Forward propagation.
- Backward propagation.
- Optimization.
- All required training stages.
- Prediction.
- Representation extraction.
- Unified evaluation.
- JSON serialization.
- Checkpoint behaviour.

Run lightweight end-to-end tests on:

- C-MAPSS FD001.
- FEMTO1 with the default feature extractor.

Compare numerical outputs, parameter counts and gradients
before and after architectural consolidation where applicable.

Execute GPU experiments sequentially.

Do not repeat expensive full training unless necessary
to investigate a regression.

Do not claim full scientific validation from smoke tests.

## 17. Architectural documentation preparation

Full user documentation will be generated in a later task.

For now, establish a stable structure that is easy
to document.

Generate reports/final_project_structure.md containing:

- Complete active directory tree.
- Responsibility of every module.
- Dependency relationships.
- Public API entry points.
- Internal versus public interfaces.
- Model catalog.
- Model-to-trainer mapping.
- Model-to-architecture mapping.
- Configuration hierarchy.
- Standard execution lifecycle.
- Extension points for future developers.

Provide a few minimal executable API examples.

Do not spend resources writing extensive tutorials
or polished documentation at this stage.

## 18. Quantitative assessment

Measure before and after:

- Active Python files.
- Active lines of code.
- Number of model classes.
- Number of architecture classes.
- Number of trainer classes.
- Number of registries.
- Number of public entry points.
- Number of duplicated components.
- Maximum directory nesting.
- Validation success rate.

Exclude generated artifacts and historical archives.

Do not optimize these measurements at the expense
of scientific correctness or readability.

## 19. Deliverables

Generate or update:

reports/project_architecture_audit.md
reports/final_project_structure.md
reports/public_api.md
reports/model_catalog.csv
reports/dependency_review.md
reports/architecture_changes.md
reports/architecture_validation.csv
reports/architecture_summary.json
reports/progress.md

Record every significant architectural decision and
its justification.

Document unresolved issues and deferred improvements.

## 20. Execution strategy

Work incrementally:

1. Audit the current repository.
2. Establish the target architecture.
3. Define the intended public API.
4. Reorganize modules.
5. Simplify implementations.
6. Update dependencies and imports.
7. Remove obsolete code.
8. Validate all active methodologies.
9. Generate the architecture reports.

Actually implement the improvements.

Do not stop after generating recommendations.

The available token budget may be used extensively
when necessary, but avoid repetitive repository scans,
unnecessary abstraction and redundant experiments.

Maintain persistent progress so that another agent
can resume if the quota is exhausted.

The task is complete when the repository is coherent,
readable, scientifically faithful and ready for the
subsequent documentation phase.
