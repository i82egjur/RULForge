# RULForge: Scientific and API Documentation Refactoring

## Objective

Redesign and extend the entire existing RULForge
documentation to combine a conventional Python API
reference with rigorous scientific and methodological
descriptions of the implemented algorithms.

Use PyTorch documentation as a reference for API
presentation and Scikit-learn documentation as a
reference for methodological explanations.

Actually implement and build the documentation.

The documentation must be suitable for researchers
who want to understand, reproduce, extend and compare
RUL estimation methodologies.

## 1. Initial inspection

Inspect the entire current RULForge source tree
and existing documentation before making changes.

Review:

- Public model classes.
- Encoders.
- Projectors.
- Regressors.
- Decoders.
- Loss functions.
- Learning protocols.
- Training and fine-tuning strategies.
- Survival methods.
- Uncertainty quantification.
- Evaluation metrics.
- Public constructor signatures.
- Existing Sphinx configuration.
- Documentation generators.
- Scientific references.
- Existing examples.
- MODEL_CATALOG.md.

Use the current source code as the source of truth.

Previous refactoring agents may have changed class
names, signatures, module locations and public APIs.

Do not rely on outdated documentation.

Generate a concise initial coverage inventory at:

    reports/documentation_refactoring/INVENTORY.md

## 2. General documentation requirements

Write all documentation in professional academic
English.

Preserve current library functionality.

Do not modify scientific implementations.

Do not introduce dependencies into the core library.

Do not document as public components:

- Deprecated classes.
- Legacy signatures.
- Historical aliases.
- Private auxiliary classes.
- Internal helper functions.
- Removed experimental proposals.
- Obsolete builders or experiment factories.

Extract constructor signatures, default parameters
and public methods directly from the source code.

Avoid:

- Generic descriptions.
- Unsupported scientific claims.
- Repeated information.
- Excessive documentation volume.
- Artificially generated explanations that do not
  describe the actual implementation.

Explain what each algorithm does, why it does it
and how it is implemented in RULForge.

## 3. Documentation navigation

Preserve the existing functional and methodological
taxonomies.

Organize the main documentation around:

    Getting Started
    User Guide
    Models
    Architectures
        Encoders
        Projectors
        Regressors
        Decoders
    Loss Functions
    Learning and Training
    Inference and Uncertainty
    Evaluation
    API Reference
    References

Adapt these sections to the current public API.

Do not create empty categories.

Maintain one authoritative documentation page
per public implementation.

Different taxonomies should link to the same page
instead of generating duplicate documentation.

## 4. Public model documentation

Create an individual documentation page for every
public scientific model.

Use the following standardized structure.

### 4.1 Class signature

At the top of the page display:

- Public class name.
- Fully qualified import path.
- Actual constructor signature.
- Link to the implementation source code.

Use Sphinx autodoc or the existing equivalent
documentation generation mechanism.

Do not manually reproduce signatures.

### 4.2 Overview

Write two or three substantive paragraphs describing:

- Scientific and methodological foundations.
- The problem addressed by the model.
- Its distinguishing characteristics.
- Its application to Remaining Useful Life estimation.

Explain how the method differs from conventional
direct RUL regression.

Where applicable, explain why the approach may be
useful under limited labelled data, censoring or
predictive uncertainty.

Do not claim superiority without evidence.

### 4.3 Architecture

Describe the actual computational architecture.

Explain the roles and interactions of:

- Encoder.
- Projector.
- Regressor.
- Decoder.
- Auxiliary components.

Document only components actually used by the model.

Explain:

- Input representations.
- Intermediate representations.
- Latent dimensions.
- Feature transformations.
- Prediction outputs.
- Information flow between components.

Distinguish training-only components from components
required during inference.

Include a compact Mermaid or SVG architecture diagram.

The diagram must reflect the actual computational
graph, including relevant branches.

Do not generate generic diagrams that are identical
for scientifically different models.

Link architectural components to their respective
API documentation pages.

### 4.4 Mathematical formulation

Present the fundamental equations governing
the implemented methodology.

Include, where applicable:

- Representation learning objectives.
- Reconstruction objectives.
- Contrastive learning.
- Variational inference.
- Temporal dynamics.
- Survival likelihoods.
- Predictive distributions.
- Regularization.
- Regression objectives.

Define all mathematical notation.

Explain the relationship between equations and
the corresponding implementation.

Use consistent mathematical notation throughout
the documentation.

Use LaTeX equations rendered through MathJax
or the existing mathematical rendering mechanism.

Verify every equation against the source code.

Do not merely reproduce equations from the
original publication when RULForge implements
a different formulation.

Clearly distinguish:

- Original scientific formulation.
- Actual implemented formulation.
- RULForge-specific adaptations.

Document important reduction, weighting and
normalization conventions.

### 4.5 Training strategy

Describe the actual training procedure.

Where applicable, explain:

- Supervised learning.
- Unsupervised learning.
- Semi-supervised learning.
- Pretraining.
- Fine-tuning.
- Encoder freezing.
- Joint optimization.
- Required labelled observations.
- Required unlabelled observations.
- Loss functions.
- Optimization objectives.
- Uncertainty quantification.
- Censored observations.

Explain which parameters and components are
optimized at each training stage.

Distinguish learning methodology from label
availability.

A variational or contrastive model must not be
automatically classified as semi-supervised unless
its implementation actually supports that setting.

### 4.6 Parameters

Document every public constructor parameter.

For each parameter include:

- Name.
- Type.
- Effective default value.
- Purpose.
- Admissible values.
- Relevant compatibility restrictions.

Use NumPy-style parameter documentation where
consistent with existing docstrings.

Extract signatures and defaults automatically.

Do not invent admissible parameter ranges that
are not supported by the implementation.

Organize extensive parameters using expandable
sections where appropriate:

- Architectural parameters.
- Learning parameters.
- Optimization parameters.
- Probabilistic parameters.

Do not duplicate parameter definitions between
manually maintained pages and generated API entries.

### 4.7 Input and output

Document the actual input and output contracts.

Include:

- Tensor dimensions.
- Batch dimensions.
- Sequence dimensions.
- Feature dimensions.
- Latent representations.
- Required labels.
- Optional inputs.
- Masks and sequence lengths.
- Censoring indicators.
- Prediction dimensions.

For probabilistic models, explicitly identify
the meaning of each returned parameter.

Distinguish:

- Mean.
- Standard deviation.
- Variance.
- Log-variance.
- Distribution parameters.
- Predictive samples.
- Quantiles.
- Survival probabilities.
- Hazard functions.
- Risk scores.

Do not interpret a risk score as a RUL distribution.

### 4.8 Public methods

Document actual user-facing methods.

Include, where implemented:

    fit()
    predict()
    forward()
    encode()
    transform()
    reconstruct()
    predict_distribution()
    predict_survival()
    save()
    load()

These names are illustrative.

Only document methods that actually exist.

For every public method explain:

- Arguments.
- Return values.
- Behaviour.
- Data requirements.
- Important restrictions.

Avoid documenting inherited PyTorch methods unless
their behaviour has been modified or extended.

### 4.9 Examples

Provide minimal executable examples demonstrating:

1. Importing the model class.
2. Direct instantiation.
3. Training.
4. Prediction.

The preferred public workflow is:

    from rulforge.models import SomeModel

    model = SomeModel(...)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

Use actual implemented signatures.

Do not introduce public examples using:

- Builders.
- Factories.
- Experiment objects.
- Internal registries.
- Legacy signatures.
- Predefined dataset identifiers.

Use externally supplied data.

For semi-supervised and survival models, demonstrate
the additional data required by their real training
interfaces.

Use small synthetic examples where feasible.

Clearly distinguish runnable examples from
illustrative mathematical pseudocode.

### 4.10 Notes and limitations

Explain relevant:

- Scientific assumptions.
- Distributional assumptions.
- Computational complexity.
- Data requirements.
- Censoring restrictions.
- Architecture compatibility.
- Numerical limitations.
- Uncertainty interpretation.
- Known implementation deviations.

Do not invent limitations.

Do not present untested capabilities as supported.

### 4.11 References

Include:

- Original scientific publication.
- Authors.
- Publication year.
- DOI or official publication URL.
- Original implementation repository, if available.
- Relevant methodological references.

Clearly document differences between the original
publication and the RULForge implementation.

Distinguish faithful ports, adaptations and
independent implementations.

Never invent references.

If scientific attribution cannot be verified,
report the uncertainty explicitly.

### 4.12 See also

Cross-reference related:

- Models.
- Encoders.
- Projectors.
- Regressors.
- Decoders.
- Loss functions.
- Learning protocols.
- Training strategies.

Use actual Sphinx cross-references.

Avoid manually maintained duplicate descriptions.

## 5. Loss function documentation

Create one individual page per canonical public
loss implementation.

For unified loss classes, document all supported
configurations within the same page.

For example, if MSE, RMSE and NRMSE share a canonical
implementation, explain their differences as
configurations of that implementation.

Apply the same principle to NLL, CRPS and any
other consolidated loss families.

Do not create separate pages for historical aliases.

Each loss page must contain:

### Class signature

- Fully qualified import path.
- Actual constructor signature.
- Source code link.

### Overview

Explain:

- Mathematical motivation.
- Optimization purpose.
- Appropriate applications.
- Compatible prediction representations.

### Mathematical formulation

Provide the complete implemented loss equation.

Define every variable.

Document, where applicable:

- Reduction.
- Normalization.
- Weighting.
- Sampling.
- Distribution parameterization.
- Numerical stabilization.
- Masking.
- Censoring.
- Composite terms.

Distinguish mathematical variants rather than
assuming equivalence from similar names.

### Parameters

Document every actual constructor parameter,
including its type, default and admissible values.

### Input and output

Specify:

- Expected operands.
- Tensor dimensions.
- Batch semantics.
- Sample dimensions.
- Required targets.
- Returned loss dimensions.
- Reduction behaviour.

### Examples

Provide minimal executable examples using the
canonical public implementation.

Demonstrate integration with compatible models
or training strategies where appropriate.

### Notes and limitations

Describe:

- Differentiability.
- Numerical stability.
- Distributional assumptions.
- Computational complexity.
- Estimator properties.
- Censoring restrictions.

### References

Provide original methodological references.

### See also

Link alternative and complementary objectives.

## 6. Training losses versus evaluation metrics

Explicitly distinguish:

- Differentiable objectives used for optimization.
- Metrics used for evaluation and reporting.

When both reuse the same mathematical computation,
cross-reference the shared implementation.

Explain relevant differences in:

- Batch aggregation.
- Dataset-level aggregation.
- Normalization.
- Reduction.
- Gradient requirements.
- Predictive distribution requirements.

For example, averaging batch RMSE values is not
generally equivalent to global dataset RMSE.

Document existing NaN conventions for metrics
that are not applicable.

Do not claim that every metric is suitable
as a training loss.

## 7. Architecture documentation

Extend the existing documentation of:

- Encoders.
- Projectors.
- Regressors.
- Decoders.

For every public architectural component document:

- Actual constructor signature.
- Computational purpose.
- Input representation.
- Output representation.
- Tensor dimensions.
- Configurable parameters.
- Relevant mathematical operations.
- Compatible downstream components.
- Minimal executable example.
- Scientific references where appropriate.

Do not organize components by upstream repository.

Document canonical implementations once.

Explain configurable variants within the same page.

Do not create a separate public page for every
private auxiliary class.

### Unified projector

Document the actual supported projector interface.

Where supported by the current implementation,
explain:

    projector="original"
    projector="dense"
    projector=["attention", "dense"]
    projector=CustomProjector(...)
    projector=None

Explain operation ordering, representation contracts
and external nn.Module compatibility.

Do not reintroduce aggregator as an independent
public architectural category.

## 8. Learning and training documentation

Describe each existing public learning protocol
and training strategy.

Explain:

- Required components.
- Required data.
- Objective functions.
- Optimization stages.
- Parameter updates.
- Weight transfer.
- Fine-tuning.
- Compatibility restrictions.

Distinguish:

- Model methodology.
- Architecture.
- Supervision regime.
- Learning objective.
- Optimization procedure.

Do not duplicate complete model descriptions.

Cross-reference models and losses using each
training strategy.

## 9. Catalogues

Maintain existing scientific and architectural
taxonomies.

Use compact catalogue tables containing only:

| Name | Methodological description | Documentation |

The name or documentation column must link to
the individual component page.

Descriptions should normally be one or two sentences.

Do not include large parameter tables in catalogue
pages.

Do not duplicate complete architecture descriptions
inside catalogue tables.

Detailed information belongs in individual pages.

Preserve multiple useful classifications through
cross-references to the same canonical pages.

## 10. Visual design

Use a restrained scientific documentation style.

The target layout is:

- Left sidebar: documentation navigation.
- Central column: scientific and technical content.
- Right sidebar: current page table of contents.

Provide:

- Syntax-highlighted Python examples.
- LaTeX mathematical equations.
- Consistent architectural diagrams.
- Searchable API reference.
- Responsive layout.
- Readable typography.
- Clear section hierarchy.
- Source code links.

Avoid:

- Excessive cards.
- Decorative icons.
- Commercial website aesthetics.
- Large banners.
- Excessive colors.
- Oversized comparison tables.
- Unnecessary visual elements.
- Excessive nesting.

Use expandable sections for extensive secondary
details when this improves readability.

Keep the overview, fundamental equations and
minimal usage examples visible by default.

Reuse the existing Sphinx theme if it supports
the required layout.

Consider a documentation-only theme change only
if technically necessary.

Do not add dependencies to the core library.

## 11. Single source of truth

Reuse the existing documentation generator
whenever technically feasible.

Automatically extract:

- Public class names.
- Constructor signatures.
- Default parameter values.
- Public methods.
- Method signatures.
- Type annotations.
- Parameter docstrings.
- Return documentation.
- Source locations.

Store scientific explanations either:

- Alongside the responsible implementation.
- In dedicated documentation source files.

Choose one authoritative location per explanation.

Do not maintain duplicate parameter documentation.

Prefer reusable documentation templates to
repeated handwritten page structures.

Inspect and update existing source-code docstrings.

Only modify docstrings and documentation metadata
inside the core source code.

Do not modify runtime behaviour.

## 12. Documentation templates

Create reusable templates for:

- Public models.
- Loss functions.
- Architectural components.
- Learning and training strategies.
- Evaluation metrics.

Use the existing documentation format, whether
reStructuredText or MyST Markdown.

Do not migrate the entire documentation format
without a functional reason.

Reuse supported Sphinx extensions where appropriate:

- autodoc
- autosummary
- napoleon
- mathjax
- viewcode
- intersphinx

Use the currently installed documentation
dependencies whenever possible.

Keep the generation process deterministic.

Ensure that adding a new public model does not
require duplicating the entire page structure.

## 13. Scientific consistency

For every documented model and loss:

1. Inspect the implementation.
2. Identify the actual mathematical operations.
3. Verify the effective parameter values.
4. Inspect relevant training procedures.
5. Verify scientific attribution.
6. Write the methodological description.
7. Generate the API reference.
8. Cross-reference related components.

Do not use the original paper as a substitute
for inspecting the implementation.

When the implementation differs from the paper,
explicitly document the differences.

Do not invent:

- Parameters.
- Public methods.
- Mathematical formulations.
- Scientific references.
- Model capabilities.
- Benchmark results.
- Performance improvements.

Flag unresolved issues rather than guessing.

## 14. Coverage verification

Compare the current public API against the
generated documentation.

Verify that:

- Every public model has exactly one canonical page.
- Every public loss has exactly one canonical page.
- Every documented constructor matches the source.
- Every documented public method exists.
- Every documented default matches the source.
- Every public architecture is discoverable.
- All catalogue links resolve.
- Related components are cross-referenced.
- Deprecated and private components are excluded.

Count canonical implementations separately from
configurable variants and aliases.

Generate:

    reports/documentation_refactoring/coverage.csv

Columns:

    component_type
    public_name
    import_path
    source_file
    documentation_page
    signature_verified
    mathematical_formulation_verified
    references_verified
    example_status
    documentation_status
    notes

## 15. Lightweight validation

Use the existing environment:

    Repository: /home/regea/rul_lib
    Conda environment: k40
    Python: 3.7.12
    PyTorch: 1.0.1

Do not upgrade core dependencies.

Do not use sudo or uv.

Use an existing separate documentation environment
if available and compatible with API extraction.

Perform:

- One complete Sphinx HTML build.
- Internal link and cross-reference checks.
- Public documentation coverage checks.
- Constructor signature verification.
- Representative executable examples.
- Mathematical rendering checks.
- Architectural diagram rendering checks.
- Visual inspection of generated pages.

Treat avoidable Sphinx warnings as errors.

Do not repeatedly rebuild the complete documentation
unless necessary to correct a failed build.

Do not run:

- Full library test suites.
- Training benchmarks.
- Hyperparameter optimization.
- Extensive numerical regression tests.
- GPU experiments.

Execute examples using small synthetic inputs and
minimal training iterations.

This is a documentation task, not a scientific
benchmark or architecture refactoring.

## 16. Deliverables

Produce:

- Updated Sphinx documentation website.
- Individual pages for all public models.
- Individual pages for all canonical public losses.
- Updated architecture documentation.
- Updated training and evaluation documentation.
- Updated source-code docstrings.
- Reusable documentation templates.
- Updated documentation generator, if necessary.
- Generated HTML documentation.

Generate the following reports:

    reports/documentation_refactoring/INVENTORY.md
    reports/documentation_refactoring/coverage.csv
    reports/documentation_refactoring/PROGRESS.md
    reports/documentation_refactoring/FINAL_REPORT.md

The final report must include:

- Model documentation coverage.
- Loss documentation coverage.
- Architecture documentation coverage.
- Verified signatures.
- Verified mathematical formulations.
- Verified scientific references.
- Executed examples.
- Documentation build results.
- Modified files.
- Remaining warnings.
- Unresolved scientific attribution.
- Final documentation structure.
- Exact build and serving commands.

Keep reports concise.

## 17. Execution strategy

Work autonomously and incrementally:

1. Inspect the current implementation.
2. Complete the documentation inventory.
3. Establish reusable templates.
4. Improve source-code docstrings.
5. Document all public models.
6. Document all public losses.
7. Update architecture documentation.
8. Update learning and training documentation.
9. Update catalogues and navigation.
10. Improve visual presentation.
11. Verify documentation coverage.
12. Build and validate the documentation.
13. Generate the final report.

Update PROGRESS.md after each stage.

Allow the work to be resumed after interruption.

Do not stop after documenting a small subset of models.

Actually complete the documentation.

Prioritize scientific accuracy, API consistency,
maintainability and simplicity over documentation
volume.

Do not redesign the library or modify scientific
implementations.
