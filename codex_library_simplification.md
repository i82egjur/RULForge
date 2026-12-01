# RULForge: Global Library Simplification

## Objective

Perform a complete file-by-file review of RULForge.

Reduce the library to the minimum code necessary
to provide a scientifically rigorous, modular and
usable RUL estimation framework.

Combine code minimization, legacy removal, dependency
reduction and public API simplification.

Actually implement all justified changes.

RULForge is under active development. Historical
internal APIs must not dictate its architecture.

## 1. Essential library responsibilities

The installable rulforge package should focus on:

- Encoders.
- Projectors.
- Regressors.
- Decoders.
- RUL models.
- Representation learning.
- Survival modelling.
- Uncertainty quantification.
- Loss functions.
- Training and fine-tuning.
- Inference.
- Evaluation.
- Model persistence.

Critically evaluate everything outside these
responsibilities.

The library must accept externally supplied data
without requiring predefined datasets.

## 2. Complete file-by-file audit

Inspect every Python file inside rulforge/.

For each file, determine:

- Actual responsibility.
- Lines of code.
- Classes and functions.
- Direct and indirect consumers.
- Public API relevance.
- Scientific relevance.
- Duplicated functionality.
- Unnecessary abstraction.
- Whether it belongs inside the installable package.

Assign one action:

KEEP:
    Essential and already sufficiently simple.

SIMPLIFY:
    Essential but unnecessarily complex.

CONSOLIDATE:
    Duplicates functionality available elsewhere.

EXTERNALIZE:
    Useful functionality outside the library scope.

REMOVE:
    Dead, redundant, obsolete or unnecessary code.

Generate the inventory before modifying the code:

    reports/library_simplification/file_audit.csv

Columns:

    file
    lines_before
    responsibility
    consumers
    action
    justification
    destination
    lines_after
    status

Every original Python file must be reviewed.

Use actual implementations and consumers rather
than relying on filenames or existing documentation.

## 3. Remove all unnecessary legacy compatibility

Identify and remove:

- Legacy constructor signatures.
- Historical parameter aliases.
- Deprecated keyword arguments.
- Legacy positional argument handling.
- Argument translation dictionaries.
- Deprecated methods.
- Historical configuration formats.
- Compatibility-specific branches.
- Obsolete import paths.
- Legacy registry identifiers.
- Compatibility-only classes.
- Historical checkpoint migration infrastructure.
- Dynamic signature manipulation.
- Signature reconstruction utilities.
- Deprecated initialization pathways.

Do not preserve obsolete functionality merely
because previous refactoring agents retained it.

Historical internal compatibility is not a
requirement.

Preserve the current canonical API and scientific
functionality.

Do not modify or delete historical checkpoint files
or experimental results.

If historical checkpoint conversion remains useful,
externalize it into scripts/.

## 4. Canonical constructor signatures

Every public class must have one clear constructor
signature.

Expose meaningful hyperparameters explicitly.

Remove multiple names for the same parameter.

Avoid generic **kwargs unless genuinely needed
for extensible component composition.

Do not silently accept obsolete parameters.

Maintain one authoritative source of default values.

Do not maintain parallel initialization pathways.

## 5. Direct class instantiation

Every public scientific model must be directly
importable and instantiable as a Python class.

Required public workflow:

    from rulforge.models import LSTM

    model = LSTM(
        hidden_dim=64,
        num_layers=2,
        dropout=0.1,
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

The example is illustrative.

Use actual current classes and constructor parameters.

Model construction must occur through __init__.

Remove unnecessary alternative construction methods:

- build()
- build_model()
- build_architecture()
- create_model()
- from_config()
- ModelBuilder
- ModelFactory
- Experiment
- ConfiguredModel

Inspect equivalent mechanisms regardless of
their actual names.

Do not simply rename builders or factories.

Private initialization helpers may remain only
when they prevent meaningful duplication.

Do not expose them as alternative construction APIs.

Every public scientific model must have a directly
instantiable class without duplicating architectures
or training loops.

## 6. Remove unnecessary abstractions

Critically inspect all:

- Registries.
- Factories.
- Builders.
- Selectors.
- Resolvers.
- Adapters.
- Managers.
- Controllers.
- Dispatchers.
- Configuration wrappers.
- Compatibility wrappers.
- Forwarding classes.
- Intermediate configuration objects.

Pay particular attention to:

    registry.py
    decoder_selection.py
    configured_selection.py

Remove these files wherever possible.

Prefer direct construction and composition.

Do not replace an unnecessary abstraction with
another abstraction under a different name.

Do not merely relocate unnecessary code.

Keep only the minimum logic required for real
public functionality.

## 7. Preserve unified projector composition

The unified projector API is a current functional
requirement, not a legacy compatibility mechanism.

Preserve:

    projector="original"
    projector="dense"
    projector=["attention", "dense"]
    projector=CustomProjector(...)
    projector=["mean_pooling", CustomProjector(...)]
    projector=None

Preserve:

- Original transformation pipelines.
- Named transformation selection.
- Sequential composition.
- External nn.Module identity.
- Parameter registration.
- Representation compatibility.
- Access to original encoded representations.

Use a minimal local name-to-class mapping when
named resolution is necessary.

Do not maintain a global registry solely for this.

Do not reintroduce aggregator as an independent
public abstraction.

## 8. Externalize dataset management

Remove dataset-specific responsibilities from
the core rulforge package.

Externalize:

- Dataset downloading.
- Dataset extraction.
- Dataset-specific loading.
- Dataset-specific parsers.
- Hardcoded dataset paths.
- Predefined dataset identifiers.
- Dataset-specific preprocessing.
- Dataset-specific feature engineering.
- Benchmark-specific train/test splits.
- Artificial censoring experiments.
- Dataset-specific normalization statistics.
- Dataset-specific window generation policies.

Move useful functionality outside the installable
package into appropriate directories:

    scripts/
    examples/
    benchmarks/

Delete unnecessary functionality instead of
merely relocating it.

Use rul_datasets externally in examples and
benchmarks where appropriate.

Do not require rul_datasets as a mandatory
runtime dependency.

Users must be able to provide their own data.

Retain only generic input handling required for:

- fit()
- predict()
- Batch construction.
- Labelled trajectories.
- Unlabelled trajectories.
- Validation data.
- Right-censored observations.
- Temporal representation handling.

Preserve asset identity, temporal ordering,
sequence lengths and censoring semantics.

Do not remove generic data handling genuinely
required by scientific training protocols.

## 9. Externalize experimental functionality

Remove from the installable package:

- Experiment orchestration.
- Benchmark runners.
- Multi-seed execution.
- Hyperparameter optimization.
- Optuna integrations.
- Experimental plotting.
- CSV aggregation.
- Statistical significance analyses.
- Publication-specific figures.
- Research report generation.
- Dataset comparison scripts.

Move useful implementations into scripts/
or benchmarks/.

Preserve historical experimental results.

Do not expose experimental orchestration as part
of the public model API.

Do not reintroduce an Experiment abstraction.

## 10. Minimize architecture implementations

Inspect every encoder, projector, regressor,
decoder and auxiliary component.

Identify duplicated:

- Neural layers.
- Network construction.
- Forward computations.
- Tensor transformations.
- Attention mechanisms.
- Pooling operations.
- Output projections.
- Activation handling.
- Weight initialization.
- Probabilistic heads.

Consolidate mathematically equivalent implementations
through configurable parameters.

Preserve scientifically distinct architectures.

Keep architecture-specific auxiliary components
close to their owners.

Place shared components at the nearest common
functional package.

Do not duplicate implementations to make
architectures appear self-contained.

## 11. Minimize losses and evaluation metrics

Audit every loss function and evaluation metric,
including computations embedded in model classes
and training procedures.

Identify repeated mathematical formulations.

Investigate all existing families, including:

- MSE.
- RMSE.
- NRMSE.
- Sampled RMSE.
- MAE.
- NLL.
- CRPS.
- KL divergence.
- Reconstruction objectives.
- Contrastive objectives.
- Temporal objectives.
- Ranking losses.
- Distance functions.
- Regularization terms.
- Survival likelihoods.
- Composite objectives.

This list is not exhaustive.

Consolidate mathematically equivalent implementations.

Parameterize configurable differences.

Reuse the same underlying mathematical computations
between training losses and evaluation metrics
where appropriate.

Preserve their different responsibilities and
aggregation semantics.

Use loss composition for independent auxiliary terms.

Do not implement the same mathematical objective
inside multiple method-specific classes.

Preserve:

- Differentiability.
- Reduction semantics.
- Normalization.
- Sample aggregation order.
- Distribution parameterization.
- Masking.
- Censoring.
- Numerical stability.

Do not force mathematically distinct objectives
into a monolithic generic loss class.

## 12. Minimize training infrastructure

Identify duplicated:

- Training loops.
- Validation loops.
- Optimizer construction.
- Learning rate scheduling.
- Early stopping.
- Device transfers.
- Batch handling.
- Gradient computation.
- Checkpoint management.
- Fine-tuning procedures.
- Encoder freezing.
- Progressive unfreezing.

Reuse minimal common execution mechanisms.

Preserve genuinely distinct optimization procedures.

Do not create a universal trainer with excessive
method-specific conditional branches.

Do not retain independent training implementations
solely because they originate from different papers.

Remove unnecessary callbacks and intermediate objects.

## 13. Minimize inference infrastructure

Consolidate duplicated:

- Prediction loops.
- Distribution construction.
- Monte Carlo sampling.
- Ensemble aggregation.
- Uncertainty estimation.
- Quantile computation.
- Predictive intervals.
- Survival inference.
- Device conversion.
- Output formatting.

Reuse existing distribution implementations.

Preserve distinctions between:

- Latent distributions.
- Predictive distributions.
- Bayesian weight distributions.
- Survival distributions.
- Risk scores.

Do not change scientific semantics.

## 14. Simplify configuration

Prefer explicit constructor parameters.

Remove:

- Redundant configuration objects.
- Nested configuration wrappers.
- Duplicate default values.
- Intermediate configuration selections.
- Repeated parameter mappings.
- Configuration objects that only forward arguments.
- Unnecessary configuration validation layers.

Preserve scientific hyperparameters as effective
constructor defaults or reproducible current presets.

Maintain one authoritative source of defaults.

Retain declarative component configuration only
where it provides genuine current functionality.

Do not introduce a new configuration framework.

## 15. Review every class and function

For each class, determine:

- Does it implement a distinct responsibility?
- Does it contain meaningful behaviour?
- Can an existing class perform the same operation?
- Is it only forwarding arguments?
- Can parameters replace it?
- Can composition replace it?
- Does it justify its maintenance cost?

Remove unnecessary classes.

Maintain one class per Python file.

Functions should belong to their responsible
classes whenever appropriate.

Use:

- Instance methods for state-dependent operations.
- Static methods for stateless owned operations.
- Class methods for genuine class-level behaviour.

Retain transversal mathematical primitives as
functions only when class ownership would introduce
artificial coupling.

Do not create generic Utils or Helpers classes.

Do not introduce artificial abstract interfaces.

## 16. Simplify every retained implementation

Review every retained Python file.

Reduce code through:

- Existing PyTorch functionality.
- Existing standard-library functionality.
- Removal of repeated validation.
- Removal of redundant assignments.
- Removal of unnecessary tensor conversions.
- Removal of unnecessary intermediate objects.
- Removal of unused arguments.
- Removal of unreachable branches.
- Removal of obsolete compatibility logic.
- Reuse of existing implementations.

Preserve meaningful docstrings and scientific comments.

Do not use code golfing or artificially compact syntax.

Do not remove necessary error handling.

Readability and maintainability take precedence
over artificial line-count reduction.

## 17. Minimize dependencies

Audit all declared dependencies.

Distinguish:

- Essential runtime dependencies.
- Optional dependencies.
- Documentation dependencies.
- Testing dependencies.
- Dataset dependencies.
- Benchmark dependencies.
- Experimental dependencies.

Remove unnecessary mandatory runtime dependencies.

Keep optional functionality optional.

Do not upgrade Python, PyTorch or existing dependencies.

Do not introduce dependencies solely to replace
a small amount of existing code.

## 18. Preserve scientific functionality

Do not remove scientifically distinct public methods
merely to reduce code size.

Preserve:

- Mathematical formulations.
- Network topology.
- Effective scientific hyperparameters.
- Training objectives.
- Optimization procedures.
- Prediction semantics.
- Survival and censoring support.
- Uncertainty quantification.
- Published references.
- Licensing notices.

Do not reintroduce unpublished proposals previously
removed from RULForge.

Historical API compatibility is not required.

Current scientific functionality is required.

Preserve saving and loading through the current
canonical model API.

Report intentional compatibility breaks.

## 19. Migrate all active consumers

Update:

- Internal library modules.
- Public imports.
- Model constructors.
- Examples.
- Existing tests.
- Benchmark scripts.
- Documentation.
- Configuration files.
- Model catalog generators.

All active consumers must use the canonical API.

Do not retain obsolete interfaces merely because
an old benchmark still uses them.

Update that benchmark instead.

Remove obsolete tests exclusively dedicated to
unsupported legacy behaviour.

Preserve tests covering scientific functionality.

Do not modify existing historical experimental
results or checkpoint files.

## 20. Execution strategy

Work incrementally:

1. Inventory every Python file.
2. Remove dead and unreachable code.
3. Remove legacy signatures and compatibility layers.
4. Externalize dataset-specific functionality.
5. Externalize experimental functionality.
6. Remove builders, selectors and redundant registries.
7. Establish canonical direct class constructors.
8. Consolidate architectures.
9. Consolidate losses and evaluation metrics.
10. Simplify training.
11. Simplify inference.
12. Simplify configurations.
13. Minimize dependencies.
14. Migrate all active consumers.
15. Perform final file-by-file inspection.
16. Update documentation.
17. Execute targeted validation.

Maintain:

    reports/library_simplification/PROGRESS.md

Update the progress report after each subsystem.

Ensure the task can be resumed if interrupted.

Do not overwrite unrelated user changes.

Do not stop after producing an audit.

## 21. Lightweight validation

Mandatory environment:

    Repository: /home/regea/rul_lib
    Conda environment: k40
    Python: 3.7.12
    PyTorch: 1.0.1

Restrictions:

- Do not update dependencies.
- Do not use sudo.
- Do not use uv.
- Run validations sequentially.
- Use synthetic data whenever possible.
- Use only FD001 when real data is required.

Perform only relevant checks:

- Syntax and imports.
- Public class instantiation.
- Representative forward and backward passes.
- Minimal fit() and predict() workflows.
- External data input.
- Custom projector composition.
- Current checkpoint saving and loading.
- Numerical equivalence of consolidated operations.
- One final Sphinx build.

For pure file relocations, import checks are sufficient
unless serialization behaviour is affected.

Do not:

- Run full training benchmarks.
- Repeatedly execute the complete test suite.
- Perform hyperparameter optimization.
- Perform historical checkpoint audits.
- Create extensive testing infrastructure.

Validate changed computations before removing
their original implementations.

## 22. Measure actual reduction

Measure before and after:

- Python files.
- Packages.
- Classes.
- Standalone functions.
- Physical Python lines.
- Non-blank, non-comment source lines.
- Runtime dependencies.
- Public model families.
- Architecture implementations.
- Loss implementations.
- Training implementations.

Distinguish:

A. Deleted code.
B. Consolidated duplicate code.
C. Simplified code.
D. Externalized code.
E. Newly introduced code.

Measure separately:

- Installable rulforge package.
- Complete repository, excluding generated files,
  datasets, environments and experimental artifacts.

Moving code outside rulforge/ is not equivalent
to deleting code from the repository.

Do not manipulate formatting to manufacture
a lower line count.

Do not impose an arbitrary target.

## 23. Final audit

Reinspect every remaining Python file.

Every retained file, class and abstraction must
have a clear functional justification.

Check for remaining:

- Legacy signatures.
- Historical aliases.
- Builders.
- Factories.
- Redundant registries.
- Selection wrappers.
- Dataset-specific logic.
- Experimental orchestration.
- Duplicate mathematical computations.
- Unnecessary dependencies.

Do not stop after achieving a particular percentage
of reduction.

Stop when further simplification would compromise
scientific correctness, essential functionality
or maintainability.

## 24. Documentation

Update:

- README.md.
- Sphinx documentation.
- MODEL_CATALOG.md.
- Public API examples.
- Installation requirements.

Document only canonical constructor signatures.

Every public model example must prioritize:

    model = ModelClass(...)
    model.fit(...)
    model.predict(...)

Remove builder-based and experiment-based examples.

Demonstrate dataset-independent training.

Preserve expandable documentation sections.

Avoid oversized tables.

Regenerate existing catalogs rather than maintaining
duplicate handwritten information.

## 25. Deliverables

Generate:

    reports/library_simplification/file_audit.csv
    reports/library_simplification/PROGRESS.md
    reports/library_simplification/FINAL_REPORT.md

The final report must include:

- Code statistics before and after.
- Percentage reduction.
- Files removed.
- Files externalized.
- Classes consolidated.
- Legacy signatures removed.
- Builders and factories removed.
- Dependencies removed.
- Final package structure.
- Canonical public model constructors.
- Preserved scientific methods.
- Intentional compatibility breaks.
- Remaining justified abstractions.
- Basic validation results.

Keep reports concise.

Actually implement the complete simplification.

The final library should be small, direct,
scientifically rigorous and easy to maintain.

Do not preserve historical complexity without
a current functional justification.
