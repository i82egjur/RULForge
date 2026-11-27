# RULForge: Sphinx Documentation and User Experience

## Objective

Review and restructure the entire Sphinx documentation
of RULForge following the completed modular catalog
refactoring.

The documentation must explain the library according to
functional responsibilities, rather than the origin
of its implementations.

Users should be able to understand and use RULForge
without reading its internal source code.

Actually modify, build and validate the documentation.

## 1. Inspect the current implementation

Read:

- rulforge/ public API.
- Architecture registries.
- Encoder, regressor and decoder implementations.
- Training protocols and fine-tuning strategies.
- Loss and evaluation catalogs.
- Predefined model configurations.
- Existing Sphinx documentation.
- reports/modular_catalog/FINAL_REPORT.md.
- Existing executable examples and tests.

The active source code is the source of truth.

Do not document hypothetical interfaces.

Preserve the completed modular catalog implementation.

## 2. Documentation organization

Reorganize the main navigation into:

1. Getting Started
2. Architectures
3. Loss Functions
4. Training and Fine-tuning
5. Predefined Models
6. Data Management
7. Evaluation
8. API Reference

Use clear and consistent terminology.

Avoid organizing architectures by upstream repository,
publication, author or historical implementation origin.

BayesRUL, CeRULEo, Providence and other sources must
appear in references and implementation provenance,
not as independent architecture categories.

## 3. Architectures

Create three primary architecture sections:

### Encoders

List all available encoding architectures.

Organize them according to their actual computational
mechanisms, such as:

- Dense and MLP.
- Recurrent.
- Convolutional.
- Attention and Transformer.
- Graph-based.
- Variational.
- Dynamical.
- Other supported mechanisms.

Only include categories represented in the library.

For every encoder provide:

- Public identifier.
- Class name.
- Architectural description.
- Input tensor shape.
- Output representation and shape.
- Configurable hyperparameters.
- Compatible downstream components.
- Limitations.
- Scientific references.
- Minimal construction example.
- Link to its API reference.

### Regressors

List every available regression architecture.

Distinguish:

- Linear.
- MLP.
- Recurrent.
- Probabilistic.
- Evidential.
- Multitask.
- Survival-based, where implemented.

Explain the accepted latent representation and
prediction semantics.

Document whether an output represents a point estimate,
mean, variance, standard deviation, distribution
parameters or auxiliary predictions.

### Decoders

List all available decoding architectures.

Distinguish reconstruction, conditional generation,
variational decoding and other existing mechanisms.

Explain:

- Accepted latent representation.
- Required conditioning.
- Output tensor shape.
- Compatible training protocols.
- Whether the decoder is needed during RUL inference.

### Auxiliary components

Document reusable architectural components where relevant.

Avoid presenting internal implementation details
as primary user-facing architectures.

## 4. Architecture catalog tables

At the beginning of each architecture section,
provide a complete comparison table.

Suggested columns:

- Architecture.
- Identifier.
- Input type.
- Output type.
- Main configurable parameters.
- Compatible protocols.
- Reference.

Generate catalog information from the actual public
registries whenever possible.

Avoid maintaining duplicate handwritten catalogs.

Group equivalent architecture configurations under
the same implementation.

Do not present identical architectures as different
entries merely because they originate from different
scientific publications.

## 5. Loss Functions

Create two primary sections:

### Pretraining losses

Document all available objectives used for representation
learning, including applicable:

- Reconstruction objectives.
- Contrastive objectives.
- Temporal objectives.
- Variational objectives.
- Dynamical objectives.
- Regularization terms.

### Regression losses

Document all available objectives used for downstream
RUL prediction, including applicable:

- Point regression.
- Gaussian negative log-likelihood.
- Probabilistic scoring rules.
- Evidential objectives.
- Survival objectives.
- Composite objectives.

For every loss provide:

- Public identifier.
- Mathematical definition.
- Expected operands.
- Required labels.
- Tensor dimensions.
- Reduction convention.
- Configurable parameters.
- Compatible training protocols.
- Scientific reference.
- Usage example.

Use MathJax for mathematical equations.

A loss may appear in both catalogs without duplicating
its underlying implementation or full API documentation.

## 6. Training and Fine-tuning

Clearly distinguish three independent concepts:

- Supervision and label availability.
- Training protocol.
- Fine-tuning policy.

### Training protocols

Document every supported training protocol.

Explain:

- Required architectural components.
- Required datasets.
- Label availability.
- Censoring support.
- Ordered training stages.
- Losses used at each stage.
- Parameters updated at each stage.
- Weight transfer between stages.
- Compatible prediction outputs.

Use diagrams where they improve understanding.

Do not classify individual published models as
training protocols.

### Fine-tuning strategies

Document every implemented fine-tuning strategy,
including where applicable:

- Frozen encoder.
- Regression-head-only training.
- Joint fine-tuning.
- Progressive unfreezing.
- Other supported policies.

Explain which parameters are updated and when.

### Uncertainty quantification

Document the available uncertainty mechanisms,
independently of their backbone architectures.

Include supported implementations of:

- Heteroscedastic neural networks.
- Deep ensembles.
- Monte Carlo dropout.
- Local reparameterization.
- Flipout.
- Radial Bayesian neural networks.

Explain compatibility restrictions, predictive sampling,
aleatoric uncertainty and epistemic uncertainty.

Do not duplicate backbone documentation.

## 7. Predefined Models

Create a separate catalog for completely assembled
RUL methodologies.

These are ready-to-use implementations requiring
no manual architecture composition.

Use the current public catalog, expected to contain
40 model families and 47 public configurations.

Recalculate these counts from the actual source code.

Preserve historical aliases and model variants.

Do not expose hidden experimental presets in the
main documentation catalog.

For every model provide:

- Canonical identifier.
- Display name.
- Original scientific publication.
- Available variants.
- Encoder.
- Regressor.
- Decoder, if applicable.
- Auxiliary components.
- Training protocol.
- Pretraining loss.
- Regression loss.
- Fine-tuning policy.
- Prediction type.
- Default hyperparameters.
- Supported datasets and limitations.
- Implementation provenance.
- RULForge adaptations.

Distinguish published methods, baselines and local
experimental variants.

Do not claim exact scientific reproduction without
supporting evidence.

Provide a complete comparison table of all public models.

Every model must include a minimal fit and predict
example using the actual public API.

Link to its individual architecture and loss pages
rather than duplicating their documentation.

## 8. Getting Started

Present two primary user workflows.

### Workflow A: Ready-to-use model

Select a predefined methodology, configure the dataset,
train, predict and evaluate.

Make this the simplest possible introductory example.

### Workflow B: Modular composition

Select an encoder, regressor, training protocol and loss.

Provide a supervised example without a decoder.

Then extend the example with:

- Decoder.
- Reconstruction pretraining.
- Fine-tuning.
- Alternative regression head.
- Metric selection.

Use the implemented experiment("modular", ...) interface.

All examples must use verified API signatures.

Explain how users can discover available components.

## 9. Data Management and Evaluation

Document existing:

- Dataset loading.
- Preprocessing.
- Normalization.
- Window generation.
- Feature extraction.
- Labelled and censored trajectories.
- Sampling.

Document all evaluation metrics, organized into:

- Deterministic prediction metrics.
- Probabilistic prediction metrics.
- Interval and calibration metrics.
- Representation metrics.

Explain metric compatibility and unavailable metrics.

Preserve centralized evaluation and report generation.

## 10. Sphinx configuration

Review the existing Sphinx configuration and theme.

Reuse the current documentation infrastructure.

Use existing extensions where appropriate:

- autodoc.
- autosummary.
- napoleon.
- mathjax.
- intersphinx.
- viewcode.

Preserve NumPy-style docstrings.

Improve:

- Sidebar navigation.
- Table of contents.
- Cross-references.
- Search discoverability.
- Mathematical rendering.
- Code highlighting.
- API reference links.
- Comparison tables.
- Readability on desktop and mobile.

Avoid excessive nesting and duplicated pages.

Do not expose private implementation modules in the
primary user navigation unless necessary.

Keep API reference pages accessible to developers.

## 11. Scientific references

Preserve references to BayesRUL, CeRULEo and all other
scientific sources.

Attribute architectures, mathematical methods and
implementation adaptations accurately.

Distinguish:

- Original scientific publication.
- Upstream implementation.
- RULForge independent implementation.
- RULForge-specific adaptation.

Preserve licensing information.

Document unresolved scientific attribution.

Never invent references.

## 12. Validation

Generate and build the complete HTML documentation.

Treat Sphinx warnings as errors.

Verify:

- All seven modular catalogs are represented.
- Every public component has a documentation entry.
- Every public predefined model is documented.
- Architecture identifiers match the registries.
- Hyperparameters match effective defaults.
- Internal links resolve.
- Mathematical equations render correctly.
- Navigation is coherent.
- Public examples execute successfully.
- Hidden experimental models remain excluded
  from the main catalog.

Run examples using small synthetic data where possible.

Do not execute expensive training benchmarks.

Inspect the generated HTML pages.

Do not consider the task complete until the documentation
build and applicable example tests pass.

## 13. Constraints

This is primarily a documentation task.

Do not redesign the library architecture.

Do not change model behaviour, scientific formulations,
hyperparameters or training protocols.

Do not introduce a parallel registry.

Do not install documentation dependencies inside the
research environment if a separate documentation
environment already exists.

Make source-code changes only when necessary to correct
docstrings or expose already implemented documentation
metadata without modifying behaviour.

## 14. Deliverables

Deliver the updated Sphinx documentation and HTML build.

Generate:

reports/sphinx_review.md
reports/sphinx_build.log
reports/sphinx_catalog_coverage.json

Report:

- Previous and final documentation structure.
- Documented architecture counts.
- Documented losses.
- Documented training protocols.
- Documented fine-tuning strategies.
- Documented predefined model families and variants.
- Example validation results.
- Sphinx warnings and errors.
- Missing references and remaining limitations.
- Exact command to rebuild and serve the documentation.

Actually implement the documentation changes.

Prioritize scientific clarity, intuitive navigation,
discoverability and consistent terminology.
