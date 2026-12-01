# RULForge v0.1: Legacy Tree Removal and Code Deduplication

## Objective

Inspect and clean the current RULForge v0.1 worktree:

    /home/regea/rul_lib-v0.1

The repository currently contains both the previous
package structure and the refactored methods/components
structure.

Eliminate this coexistence.

The new architecture must contain the actual production
implementations, not wrappers around the old packages.

Actually implement the cleanup.

Do not stop after producing an inventory.

## 1. Working restrictions

Work exclusively in:

    /home/regea/rul_lib-v0.1

Do not modify:

    /home/regea/rul_lib

Verify that the current branch is v0.1.

Do not create another branch or worktree.

Do not reset existing changes.

Do not perform git commits inside the sandbox.

Git commits will be performed externally.

Do not allow Git metadata permissions to block
implementation.

## 2. Inspect the current implementation

Inspect every Python file inside rulforge/.

Pay particular attention to:

    rulforge/models/
    rulforge/architectures/
    rulforge/losses/
    rulforge/learning/
    rulforge/methods/
    rulforge/components/

Determine whether each original implementation:

- Is duplicated in the new structure.
- Is imported by the new structure.
- Is a compatibility wrapper.
- Contains functionality not yet migrated.
- Is no longer used.
- Is genuinely shared infrastructure.

Inspect actual imports, dynamic resolution mechanisms,
configuration files and runtime consumers.

Do not assume that a file is necessary simply because
another obsolete file imports it.

## 3. Establish the canonical architecture

The canonical public architecture is:

    rulforge/
        methods/
        components/
        configs/
        data/
        training/
        inference/
        evaluation/
        core/
        catalog.py

Use the existing methods/components taxonomy.

Do not redesign the taxonomy again.

Preserve genuinely necessary shared infrastructure.

The former models, architectures and losses packages
must not remain independent implementation trees.

Distribute any remaining useful implementation
according to its actual responsibility.

## 4. Remove the old models package

Compare every implementation in:

    rulforge/models/

with:

    rulforge/methods/

For each original model:

A. If an equivalent implementation exists in methods/,
   remove the duplicate.

B. If methods/ only imports the implementation from
   models/, move the actual implementation into methods/.

C. If the original file contains reusable architectural
   components, move them into components/.

D. If the implementation is obsolete, remove it.

E. If the implementation contains necessary scientific
   behaviour not yet migrated, migrate that behaviour.

Update every active consumer.

Remove rulforge/models/ after its useful functionality
has been migrated.

Do not retain it as a legacy compatibility facade.

## 5. Remove the old architectures package

Compare:

    rulforge/architectures/

against:

    rulforge/components/

Move reusable architectural implementations into their
appropriate canonical packages.

Generic components belong in:

    components/generic/

Including:

- Encoders.
- Projectors.
- Regressors.
- Decoders.
- Neural layers.

Method-specific components belong in:

    components/<methodological_family>/

Use the narrowest common scope of actual consumers.

Remove duplicate encoders, regressors, decoders,
projectors, layers and auxiliary components.

Preserve complete architectures where they represent
a genuinely distinct implementation.

Remove rulforge/architectures/ after migrating all
necessary functionality.

Do not preserve old architecture import paths.

## 6. Remove the old losses package

Compare:

    rulforge/losses/

against losses already implemented under components/.

There must be one canonical implementation for each
mathematical operation.

Generic losses belong in:

    components/generic/losses/

Method-specific objectives belong within their
corresponding methodological components.

Inspect all existing loss families, including:

- MSE, RMSE, NRMSE and sampled RMSE.
- MAE.
- NLL.
- CRPS.
- KL divergence.
- Contrastive objectives.
- Temporal objectives.
- Reconstruction objectives.
- Survival likelihoods.
- Composite objectives.
- Regularization penalties.

Consolidate equivalent implementations.

Parameterize configurable differences.

Reuse existing objectives through composition.

Preserve mathematical formulations, reductions,
normalization, gradients, sampling and censoring.

Remove rulforge/losses/ after migrating all necessary
implementations.

Do not maintain parallel loss registries.

## 7. Review the old learning package

Inspect:

    rulforge/learning/

Determine which functionality belongs to:

- The scientific method.
- Method-specific components.
- Generic training infrastructure.
- Fine-tuning strategies.

Distribute remaining necessary implementations
accordingly.

The scientific recipe belongs to methods/.

Reusable methodological operations belong to components/.

The shared optimization engine belongs to training/.

Remove learning/ if all its responsibilities have
been migrated.

Do not retain duplicate training protocols.

## 8. Eliminate legacy compatibility

Remove obsolete:

- Import paths.
- Compatibility wrappers.
- Legacy signatures.
- Historical constructor aliases.
- Model builders.
- Factory wrappers.
- Redundant selectors.
- Duplicate registries.
- Configuration translation layers.
- Historical model classes.
- Deprecated public methods.
- Unnecessary forwarding modules.

RULForge v0.1 does not need to preserve the internal API
of previous development versions.

Migrate active consumers rather than maintaining
obsolete interfaces.

Historical checkpoints and results must not be deleted.

If historical conversion tools are genuinely useful,
keep them outside the installable package.

Do not restore unpublished experimental methods.

## 9. Inspect registries and selectors

Pay particular attention to:

    registry.py
    decoder_selection.py
    configured_selection.py
    catalog.py

Remove unnecessary construction and resolution layers.

Public methods must be instantiated directly:

    from rulforge.methods import MethodClass

    model = MethodClass(...)
    model.fit(...)
    predictions = model.predict(...)

Preserve named component selection where it is part
of the current functional API.

Keep a single authoritative resolution mechanism.

Do not preserve registries whose only purpose is
supporting obsolete model construction pathways.

The catalogue should describe available functionality,
not introduce an unnecessary construction layer.

## 10. Detect dependencies on the old tree

Search the entire active repository for references to:

    rulforge.models
    rulforge.architectures
    rulforge.losses
    rulforge.learning
    rulforge.trainers

Also inspect:

- Relative imports.
- Dynamic imports.
- String-based class resolution.
- JSON configurations.
- __init__.py exports.
- Package installation configuration.
- Documentation generators.
- CLI commands.
- Tests.
- Benchmarks.
- Examples.

Update every active consumer to the canonical structure.

Do not modify historical research results merely
because they mention obsolete identifiers.

The new implementation must not import production
code from the old tree.

## 11. Detect dead code globally

Inspect every remaining Python file.

Identify:

- Unused classes.
- Unused functions.
- Unused imports.
- Unreachable branches.
- Unused arguments.
- Duplicate implementations.
- Empty wrappers.
- Obsolete configuration objects.
- Unnecessary intermediate modules.
- Empty packages.
- Orphaned JSON configurations.

Remove them when their lack of current functionality
has been established.

Check public exports and dynamic consumers before
classifying code as unused.

Do not remove public extension points simply because
internal code does not currently use them.

Maintain one class per Python file.

Do not create artificial utility classes.

## 12. Externalize auxiliary functionality

The installable package must remain focused on
RUL estimation.

Move useful non-core functionality outside rulforge/,
including:

- Dataset-specific loading.
- Dataset downloads.
- Dataset-specific preprocessing.
- Benchmark orchestration.
- Experiment management.
- Hyperparameter optimization.
- Research utilities.

Reuse the existing benchmarks/, scripts/ and tools/
directories.

Delete auxiliary code that no longer serves a purpose.

Preserve generic trajectory processing, censoring,
window construction and batching when required by
the scientific methods.

## 13. Preserve scientific functionality

The cleanup must preserve the actual current methods
and their effective scientific configurations.

Pay particular attention to:

- DirectRegression.
- HeteroscedasticRegression.
- MCDropoutRegression.
- DeepEnsembleRegression.
- LocalReparameterizationRegression.
- FlipoutRegression.
- RadialVariationalRegression.
- RVE.
- Survival methods.
- Similarity.
- Pseudo-labelling.
- Representation learning methods.

Use the actual current inventory rather than assuming
all these class names have already been implemented.

Preserve:

- Default architectures.
- Configurable components.
- Training objectives.
- Fine-tuning strategies.
- Predictive distributions.
- Censoring support.
- Ensemble independence.
- Current checkpoint saving and loading.

Do not remove scientifically distinct functionality
merely to reduce the line count.

## 14. Execution strategy

Work incrementally.

Phase 1:
    Inspect old and new implementations.

Phase 2:
    Migrate necessary functionality from models/.

Phase 3:
    Migrate necessary functionality from architectures/.

Phase 4:
    Migrate necessary functionality from losses/.

Phase 5:
    Simplify learning/ and shared infrastructure.

Phase 6:
    Update all active imports and consumers.

Phase 7:
    Physically remove obsolete packages.

Phase 8:
    Remove remaining dead and duplicated code.

Phase 9:
    Perform targeted validation.

Phase 10:
    Update documentation and code structure.

Do not spend excessive tokens producing inventories.

Maintain a concise progress file:

    reports/v01_cleanup/PROGRESS.md

Record completed phases so work can be resumed.

## 15. Lightweight validation

Use:

    Conda environment: k40
    Python: 3.7.12
    PyTorch: 1.0.1

Do not update dependencies.
Do not install new dependencies.
Do not use sudo or uv.

Reuse the existing baseline and migration reports:

    reports/v0.1/

Do not repeat the extensive original baseline audit.

After each migration phase, verify affected imports
and public constructors.

Perform targeted checks for:

- Direct class instantiation.
- Named component resolution.
- Custom component injection.
- Representative forward passes.
- Representative gradients.
- Minimal fit() and predict() workflows.
- Current checkpoint saving and restoration.
- Mathematical equivalence of consolidated losses.

Use synthetic data whenever possible.

Use FD001 only when a real dataset is required.

Run everything sequentially.

Do not run full benchmarks or repeat the entire
historical checkpoint audit.

Distinguish pre-existing failures from regressions
introduced by the cleanup.

Verify rulforge.__file__ to ensure validation imports
the v0.1 worktree.

## 16. Documentation

Update:

    README.md
    CODE_STRUCTURE.md
    MODEL_CATALOG.md
    docs/

Remove all documentation references to obsolete
public packages and legacy classes.

Document the actual methods/components architecture.

Regenerate the documentation using the existing
generator.

Build using:

    python -m sphinx

Use an existing compatible documentation environment
if available.

Missing Sphinx must not block source-code cleanup.

Do not attempt to manage HTTP servers or tmux
from inside Codex.

## 17. Measure actual reduction

Measure before and after:

- Python files.
- Packages.
- Classes.
- Standalone functions.
- Physical source lines.
- Non-blank, non-comment source lines.

Distinguish:

- Deleted code.
- Consolidated duplicate code.
- Migrated code.
- Externalized code.
- Newly introduced code.

Do not count moving a file as deleting its code.

Do not use code golfing or remove useful documentation
to manufacture a lower line count.

## 18. Final acceptance criteria

The cleanup is complete only when:

- methods/ contains the real scientific implementations.
- components/ contains the real reusable components.
- models/ has been removed.
- architectures/ has been removed.
- losses/ has been removed.
- learning/ has been removed if its responsibilities
  have been fully migrated.
- No active production code depends on obsolete paths.
- No compatibility facades recreate the old tree.
- Public methods are directly instantiable.
- Necessary scientific functionality remains available.
- Targeted validations have been completed.
- The original rul_lib checkout remains untouched.

Do not delete a package until its necessary
functionality has been migrated.

Do not declare success based only on imports.

## 19. Deliverables

Generate:

    reports/v01_cleanup/PROGRESS.md
    reports/v01_cleanup/FINAL_REPORT.md
    reports/v01_cleanup/removed_files.csv

The CSV should identify:

    original_file
    action
    canonical_destination
    justification

The final report must contain:

- Removed packages.
- Removed files.
- Removed legacy mechanisms.
- Migrated implementations.
- Consolidated implementations.
- Code statistics before and after.
- Final package structure.
- Preserved scientific methods.
- Validation results.
- Remaining justified limitations.

Actually implement the cleanup.

Do not stop after analysis.

Do not repeat the original migration planning.

Prioritize removing obsolete code, duplication
and unnecessary abstractions.
