# RULForge: Comprehensive Software Architecture Audit

## Objective

Perform an exhaustive static analysis of the entire
RULForge codebase.

Evaluate its architecture, maintainability, modularity,
scientific reproducibility, extensibility and developer
experience.

This is an analysis-only task.
Do not modify, relocate or delete existing source code.

## 1. Repository inventory

Inspect every active directory, module and submodule.

Generate a complete directory tree, excluding:

- Dataset files.
- Historical experimental results.
- unused_code/.
- Python caches.
- Git internals.
- Generated artifacts.

Explain the responsibility of every directory and module.

Identify public interfaces and internal implementation
modules.

## 2. Class and function inventory

Use Python AST-based static analysis to identify every:

- Class.
- Function.
- Method.
- Abstract class.
- Class method.
- Static method.
- Decorator.
- Public interface.

For each element, record:

- Name.
- File path.
- Module.
- Line number.
- Lines of code.
- Signature.
- Parent classes.
- Responsibility.
- Internal references.
- Public or private status.
- Documentation status.
- Potential redundancy.

Include nested classes and functions.

Generate machine-readable CSV and JSON inventories.

Distinguish confirmed usage from uncertain usage,
including dynamically registered implementations.

## 3. Dependency analysis

Analyse dependencies at three levels:

- Package and module dependencies.
- Class inheritance and composition.
- Function and method calls.

Identify:

- Circular dependencies.
- Excessive coupling.
- Incorrect dependency directions.
- Highly dependent modules.
- Isolated modules.
- Dynamic imports.
- Registry-based dependencies.

Generate Mermaid dependency diagrams.

Distinguish statically resolved dependencies from
dynamic or unresolved dependencies.

## 4. Models

Inspect every predefined RUL methodology.

For each model, identify its:

- Encoder.
- Regressor.
- Decoder.
- Auxiliary components.
- Training strategy.
- Loss functions.
- Configuration.
- Uncertainty quantification mechanism.
- Feature extraction.
- Prediction interface.
- Scientific reference, when documented.

Determine whether models contain duplicated
architectural or training functionality.

Preserve the distinction between published methods
and configurable experimental combinations.

Generate a complete model-component mapping.

## 5. Architectures

Analyse all encoders, regressors, decoders, Bayesian
layers and auxiliary neural components.

Identify:

- Structurally equivalent implementations.
- Classes differing only in hyperparameters.
- Redundant compositions.
- Unnecessary wrappers.
- Excessive inheritance.
- Components with unclear responsibilities.
- Architecture-specific operations incorrectly
  placed in shared modules.

Analyse whether existing abstractions provide
meaningful reuse.

## 6. Trainers

Analyse the complete training framework.

Map:

- Trainer inheritance.
- Optimization strategies.
- Training stages.
- Pretraining.
- Fine-tuning.
- Validation.
- Early stopping.
- Checkpointing.
- Stochastic inference.
- Ensemble training.

Identify duplicated training logic and unclear
responsibility boundaries.

Determine whether trainers remain independent of
concrete published models.

## 7. Losses and evaluation

Inventory all mathematical objectives and metrics.

Identify:

- Duplicated mathematical implementations.
- Inconsistent reduction conventions.
- Redundant interfaces.
- Training objectives implemented outside losses/.
- Evaluation metrics implemented outside evaluation/.
- Inconsistent probabilistic parameterizations.
- Differences between standard deviation, variance
  and log variance conventions.

Analyse uncertainty decomposition and predictive
distribution aggregation.

## 8. Data pipeline

Trace the complete data lifecycle:

Raw data
-> preprocessing
-> normalization
-> feature extraction
-> window generation
-> sampling
-> batching
-> model input
-> prediction
-> evaluation.

Identify duplicated transformations, unclear tensor
contracts and potential data leakage.

Analyse how labelled and censored trajectories
are represented and consumed.

## 9. Configuration system

Inspect all configuration files and registries.

Identify:

- Duplicate default values.
- Hardcoded hyperparameters.
- Unused configuration keys.
- Inconsistent naming.
- Redundant configurations.
- Excessive nesting.
- Unsupported component combinations.

Explain the configuration resolution process and
hyperparameter override hierarchy.

## 10. Code quality

Measure where statically possible:

- Lines of code.
- Number of files.
- Number of modules.
- Number of classes.
- Number of functions and methods.
- Cyclomatic complexity.
- Inheritance depth.
- Dependency fan-in and fan-out.
- Documentation coverage.
- Test coverage, if existing measurements are available.

Identify:

- Dead code candidates.
- Duplicate code.
- Files containing only imports.
- Excessively fragmented modules.
- Oversized classes and functions.
- Functions with excessive parameters.
- Long inheritance hierarchies.
- Excessive conditional branching.

Do not classify public APIs as unused merely because
they lack internal callers.

## 11. Scientific reproducibility

Analyse whether published methods remain identifiable
and reproducible through their predefined configurations.

Inspect:

- Scientific references.
- Hyperparameter provenance.
- Architectural fidelity.
- Training procedure provenance.
- Random seed management.
- Dataset partitioning.
- Evaluation consistency.
- Third-party licensing and attribution.

Do not claim scientific fidelity without evidence.

## 12. Public API and developer experience

Evaluate the library from three perspectives:

1. A user reproducing a published methodology.
2. A researcher customizing an existing methodology.
3. A developer implementing a new methodology.

Analyse:

- Ease of installation.
- Discoverability.
- Import conventions.
- Constructor consistency.
- Error messages.
- Configuration complexity.
- Extensibility.
- Documentation readiness.

Determine whether the project can be understood
without reading its entire source code.

## 13. Proposed architecture

Based on the actual implementation, propose an
improved repository structure.

For every proposed change, explain:

- Current problem.
- Supporting evidence.
- Proposed solution.
- Expected benefit.
- Implementation complexity.
- Scientific regression risk.
- Priority.

Do not recommend abstractions without demonstrating
their practical value.

Distinguish necessary improvements from optional
stylistic changes.

## 14. Deliverables

Generate all outputs inside:

reports/architecture_audit/

Required files:

README.md
repository_tree.txt
module_inventory.csv
class_inventory.csv
function_inventory.csv
code_inventory.json
module_dependencies.mmd
class_hierarchy.mmd
execution_flow.mmd
model_component_mapping.csv
architecture_catalog.csv
trainer_catalog.csv
loss_catalog.csv
configuration_audit.md
code_quality_metrics.json
redundancy_analysis.md
scientific_reproducibility.md
public_api_review.md
documentation_coverage.json
proposed_structure.md
prioritized_refactoring_plan.md

Additionally, generate:

ARCHITECTURE_REPORT.md

This report must consolidate the main findings,
architectural diagrams, quantitative measurements,
critical issues and recommendations.

## 15. Constraints

- Do not modify the library source code.
- Do not install dependencies.
- Do not execute training experiments.
- Do not invent measurements or validation results.
- Use static analysis tools and Python AST.
- Maintain compatibility with Python 3.7.
- Inspect the complete active codebase.
- Use precise file and line references for findings.
- Record analysis limitations.

Prioritize evidence-based architectural assessment
over generic software engineering recommendations.
