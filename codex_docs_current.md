# RULForge: Current Documentation and Code Structure

## Objective

Synchronize the entire RULForge documentation with
the current implementation of the library.

Remove obsolete documentation and generate a complete
Markdown description of the current code structure.

Actually implement, build and validate the changes.

The current source code is the only authoritative
source of truth.

## 1. Inspect the current library

Inspect the complete current rulforge/ package.

Identify all currently implemented and publicly
available:

- Scientific methods.
- Representation learning methods.
- Direct regression methods.
- Pseudo-labelling methods.
- Survival methods.
- Similarity-based methods.
- Encoders.
- Regressors.
- Decoders.
- Projectors.
- Generic components.
- Method-specific components.
- Loss functions.
- Training and fine-tuning strategies.
- Evaluation metrics.

Adapt this inventory to the actual current package
structure.

Do not assume that previous module names,
taxonomies or class signatures remain valid.

Inspect public exports and actual implementations.

Distinguish public classes from internal components.

## 2. Remove all legacy documentation

Inspect:

- Documentation source files.
- Generated documentation.
- Scientific descriptions.
- API reference.
- Model catalogues.
- Loss catalogues.
- Navigation trees.
- Documentation generators.
- README.md.
- MODEL_CATALOG.md.
- Code examples.
- Public docstrings.

Remove references to:

- Deleted models.
- Consolidated model variants.
- Deleted loss implementations.
- Removed architectural components.
- Obsolete module paths.
- Legacy signatures.
- Historical parameter aliases.
- Deprecated constructor arguments.
- Builders and factories.
- Removed registries.
- Redundant selection mechanisms.
- Deprecated configuration objects.
- Removed unpublished experimental methods.

Delete obsolete documentation pages.

Do not retain legacy sections or migration guides
for unsupported internal development APIs.

Do not restore deleted classes to satisfy
documentation references.

## 3. Synchronize scientific documentation

Preserve existing scientific descriptions,
mathematical formulations and references whenever
they remain consistent with the implementation.

Update descriptions affected by recent changes.

Pay particular attention to:

- Configurable representation learning methods.
- Consolidated loss functions.
- Architectural component injection.
- Current training strategies.
- Current model constructors.
- Current default configurations.
- Removed legacy functionality.

For every public scientific method, document:

- Methodological foundation.
- Actual mathematical formulation.
- Default architecture.
- Configurable components.
- Training procedure.
- Input and output requirements.
- Constructor parameters.
- Public methods.
- Executable examples.
- Scientific references.
- Relevant limitations.

Do not rewrite verified scientific content
unnecessarily.

Do not invent capabilities or scientific claims.

## 4. Representation learning documentation

Inspect the current representation learning
implementations.

Document their distinction between:

- Learning methodology.
- Encoder.
- Regressor.
- Decoder.
- Projector.
- Learning objective.
- Fine-tuning strategy.

For every applicable method, explain:

- Original default components.
- Replaceable components.
- Mandatory components.
- Optional components.
- Representation compatibility.
- Training-only components.
- Inference components.

Document the actual supported constructor options.

Where supported, explain component selection through:

- Predefined component names.
- Preconfigured component instances.
- Custom torch.nn.Module instances.
- Original default configurations.

Do not assume all methods support every component.

Use direct class instantiation in all examples.

Do not use build() methods, builders, factories
or obsolete registry-based construction.

## 5. Loss documentation

Inspect every current public loss implementation.

Ensure consolidated losses have one canonical
documentation page.

Document all supported configurations within
that page.

Pay particular attention to:

- MSE, RMSE and NRMSE.
- Sample-based squared error.
- NLL.
- CRPS.
- Composite objectives.
- Other consolidated mathematical families.

Document actual parameters, equations,
reduction conventions and supported distributions.

Distinguish training losses from evaluation metrics.

Remove pages for obsolete loss classes.

## 6. Synchronize API documentation

Extract directly from the current source:

- Public import paths.
- Constructor signatures.
- Parameter defaults.
- Public methods.
- Method signatures.
- Type annotations.
- Source code locations.

Do not manually maintain duplicate signatures.

Verify that all documented parameters exist.

Remove inherited methods that do not provide
meaningful user-facing functionality.

All model examples must use direct construction:

    model = ModelClass(...)
    model.fit(...)
    model.predict(...)

Use actual supported signatures.

Do not invent compatibility aliases.

## 7. Catalogues and navigation

Update the existing catalogues using the current
functional taxonomy.

Preserve useful scientific classifications,
including relationships between:

- Learning methodologies.
- Supervision regimes.
- Architectural families.
- Prediction paradigms.
- Training strategies.

Every canonical component must have exactly
one documentation page.

Alternative classifications must link to the
same page.

Catalogue tables should contain only:

- Component name.
- Concise methodological description.
- Documentation link.

Remove outdated counts and hardcoded inventories.

Calculate all catalogue counts from the actual
current implementation.

## 8. Generate CODE_STRUCTURE.md

Create the following file in the repository root:

    CODE_STRUCTURE.md

This file must describe the actual current codebase,
not an idealized or proposed architecture.

Write it in professional English.

Include the following sections.

### 8.1 Architectural overview

Explain the organization of the library and
the responsibilities of its principal packages.

Describe the relationship between:

- Scientific methods.
- Generic components.
- Method-specific components.
- Losses.
- Training.
- Inference.
- Evaluation.

Adapt this description to the actual implementation.

### 8.2 Complete package tree

Generate a directory tree containing every Python
source file inside the current rulforge/ package.

Exclude:

- __pycache__.
- Generated documentation.
- Virtual environments.
- Temporary files.
- Experimental artifacts.

Include a concise description of each package
and Python file.

Do not omit internal auxiliary modules.

### 8.3 Methods

For every public scientific method, report:

- Class name.
- Source file.
- Public import path.
- Methodological family.
- Configurable components.
- Learning strategy.
- Prediction semantics.

Group methods according to the current
implemented taxonomy.

### 8.4 Components

Describe the organization of:

- Generic components.
- Encoders.
- Regressors.
- Decoders.
- Projectors.
- Method-specific components.

Identify which components are shared and which
belong to individual methodological families.

### 8.5 Losses

List the canonical loss implementations.

For each, identify:

- Source file.
- Mathematical family.
- Supported configurations.
- Principal consumers.

Distinguish shared mathematical implementations
from method-specific objectives.

### 8.6 Execution flow

Explain the actual workflow from:

    External data
        -> Model construction
        -> Training
        -> Fine-tuning, where applicable
        -> Inference
        -> Evaluation

Include a compact Mermaid diagram representing
the real architecture.

Do not imply that every method follows an
identical training procedure.

### 8.7 External functionality

Describe useful functionality located outside
the installable package, including:

- Dataset loading.
- Benchmark scripts.
- Experimental utilities.
- Examples.
- Documentation generators.
- Tests.

Explain the distinction between the installable
library and repository-level auxiliary code.

### 8.8 Code statistics

Report exact current counts of:

- Python source files.
- Packages.
- Classes.
- Public scientific methods.
- Public architectural components.
- Canonical losses.
- Training strategies.
- Evaluation metrics.
- Python source lines.

Explain the counting conventions.

Distinguish canonical implementations from
configurable variants.

Do not estimate counts.

### 8.9 Reproducibility

Include:

- Generation date.
- Current Git commit.
- Whether the working tree is modified.
- Python version.
- PyTorch version.
- Relevant documentation environment.

Ensure the document is a verifiable snapshot
of the current codebase.

## 9. Documentation generator

Inspect and reuse the existing generator.

Ensure future documentation regeneration:

- Discovers the current public API.
- Updates constructor signatures automatically.
- Updates catalogue counts.
- Removes orphaned generated pages.
- Preserves valid manually maintained scientific
  descriptions.
- Excludes private and removed components.

Avoid introducing another documentation framework.

Maintain a single source of truth.

## 10. Preserve the current visual design

Retain the existing scientific documentation style.

Preserve:

- Current Sphinx theme.
- Navigation structure.
- Mathematical rendering.
- Architectural diagrams.
- Expandable sections.
- Syntax highlighting.
- Source code links.
- Search functionality.

Do not redesign the website unnecessarily.

## 11. Lightweight validation

Use the existing environment:

    Repository: /home/regea/rul_lib
    Conda environment: k40
    Python: 3.7.12
    PyTorch: 1.0.1

Do not upgrade dependencies.
Do not use sudo or uv.

Verify:

- All documented public methods exist.
- All public methods have documentation.
- All documented imports are valid.
- Constructor signatures match the source.
- Catalogue counts match actual implementations.
- No obsolete generated pages remain.
- Internal links resolve.
- Mathematical expressions render correctly.
- CODE_STRUCTURE.md matches the actual source tree.

Check whether the previously reported ProjectionHead
annotation and SAMSVAE LaTeX issues still exist.

Correct them only if they remain present.

Reuse previous validation results where the
corresponding files and implementations are unchanged.

Do not repeat expensive validation unnecessarily.

Do not run full test suites or training benchmarks.

## 12. Build the documentation

Use:

    python -m sphinx

Identify the actual existing documentation source,
configuration and output directories.

The previous scientific HTML output was:

    docs/_build/scientific-html

Verify this path before using it.

Perform a clean build that removes stale generated
HTML pages and search index entries.

Do not delete documentation source files during
build cleanup.

Correct avoidable warnings.

Do not attempt to manage tmux or HTTP listeners
from inside the Codex sandbox.

The external launcher will handle deployment.

## 13. Restrictions

This is a documentation synchronization task.

Do not:

- Refactor runtime implementations.
- Modify scientific algorithms.
- Change public constructors.
- Restore legacy compatibility.
- Introduce runtime dependencies.
- Modify experimental results.
- Modify historical checkpoints.

Only update documentation, docstrings,
documentation generators and related metadata.

Do not overwrite unrelated user changes.

## 14. Deliverables

Produce:

    CODE_STRUCTURE.md
    MODEL_CATALOG.md
    Updated documentation sources
    Updated generated HTML documentation
    reports/docs_current.md

The final report must include:

- Current public method inventory.
- Current architectural component inventory.
- Current canonical loss inventory.
- Obsolete documentation removed.
- Updated documentation pages.
- Exact documentation coverage.
- Code structure statistics.
- Build results.
- Remaining unresolved issues.
- Actual generated HTML output directory.

Perform the work autonomously.

Prioritize accuracy, synchronization,
maintainability and low token consumption.

Do not repeat the previous scientific documentation
refactoring from scratch.
