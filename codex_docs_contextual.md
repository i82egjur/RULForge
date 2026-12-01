# RULForge: Context-Oriented Documentation

## Objective

Improve the information architecture of the current
RULForge v0.1 documentation.

The documentation must be organized around how users
select, configure and use scientific methods rather
than reproducing the physical Python package tree.

Work exclusively in /home/regea/rul_lib-v0.1.

Actually implement the documentation changes.

## 1. Main navigation

Preserve:

    Getting Started
    Models
    Components

Preserve Installation, Quickstart, Notebooks and
Usage Examples.

Keep the main sections expanded by default.

Do not redesign the existing homepage or Lumina theme.

## 2. Redefine Models

Models must contain scientific methods together with
their associated methodological components.

Preserve the current methodological families:

    Direct Regression
    Pseudo-Labelling
    Survival
    Similarity
    Representation Learning

Each family must provide a self-contained entry point
for understanding and using its methods.

Users must not need to navigate to another
methodological family under Components to discover
which architectures, losses or strategies are
compatible with a particular method.

## 3. Direct Regression

Organize the Direct Regression section into:

    Deterministic
    Probabilistic
    Available Architectures
    Specific Components

Preserve the actual probabilistic regression methods.

Move documentation for all complete direct regression
architectures into Available Architectures.

Preserve their architectural taxonomy:

    Convolutional
    Recurrent
    Transformer
    Graph

The DirectRegression page must explicitly show all
available compatible architectures.

For each architecture, provide:

- Public class.
- Registered name, where supported.
- Architectural family.
- Concise description.
- Link to its canonical documentation.
- Relevant compatibility restrictions.

Include executable examples demonstrating architecture
selection by name and by object.

Use the actual current API.

Do not duplicate architecture implementations or
documentation pages.

Probabilistic methods must document their compatible
backbones and architecture-specific requirements.

## 4. Other methodological families

Apply the same contextual organization to:

- Pseudo-Labelling.
- Survival.
- Similarity.
- Representation Learning.

Move method-specific component documentation into
the corresponding Models family.

Examples:

- Survival distributions and survival-specific losses
  belong under Survival.

- Similarity matching and health indicator components
  belong under Similarity.

- Teacher and student components belong under
  Pseudo-Labelling.

- Koopman operators belong alongside their associated
  representation learning methods.

- Generative objectives belong alongside the methods
  that use them.

- Method-specific fine-tuning strategies belong
  alongside the corresponding learning methodology.

Inspect actual consumers before deciding placement.

Components shared by several methods within one
family should have one canonical page at the nearest
common methodological level.

Components exclusive to one method should be
documented directly alongside that method.

Do not duplicate their mathematical explanations.

## 5. Redefine Components

The standalone Components section must exclusively
contain generic, reusable and reasonably independent
components.

Inspect:

    rulforge/components/generic/

Remove the intermediate Generic navigation level.

The main Components categories should directly
include, where implemented:

    Encoders
    Projectors
    Regressors
    Decoders
    Layers
    Losses
    Training
    Inference

Remove the following duplicated methodological
branches from the Components navigation:

    Direct Regression
    Pseudo-Labelling
    Survival
    Similarity
    Representation Learning

Their documentation must remain accessible within
the corresponding Models sections.

Do not remove their source code or public
functionality.

## 6. Generic component taxonomy

Classify generic components into meaningful subtypes.

Encoders:

    Convolutional
    Recurrent
    Attention and Transformer
    Dense
    Probabilistic
    Hybrid
    Energy-based

Projectors:

    Pooling
    Attention
    Selection
    Projection

Regressors:

    Deterministic
    Probabilistic

Decoders:

    Convolutional
    Recurrent
    Attention
    Dense

Losses:

    Regression
    Probabilistic
    Regularization

Classify layers, training policies and inference
strategies according to their actual responsibilities.

These categories are illustrative.

Derive the final taxonomy from the current source
code and existing component inventory.

Do not create empty categories.

Avoid excessive fragmentation.

## 7. Individual method pages

Extend each method page with an explicit section:

    Available Components

Document, where applicable:

- Default encoder or backbone.
- Compatible alternative encoders.
- Available projectors.
- Available regressors.
- Available decoders.
- Compatible losses.
- Fine-tuning strategies.
- Training and inference policies.
- Method-specific components.

Distinguish:

- Default components.
- Registered alternatives.
- Custom user-provided components.
- Mandatory methodological components.

Provide links to canonical component pages.

Never claim compatibility that is not supported
by the actual implementation.

## 8. Canonical documentation

Maintain exactly one authoritative documentation
page per public method or component.

Generic components may be referenced from multiple
method pages without duplicating their documentation.

Preserve existing verified:

- Mathematical formulations.
- Scientific descriptions.
- Architectural diagrams.
- References.
- Constructor signatures.
- Examples.
- Limitations.

Do not repeat the previous scientific documentation
audit.

## 9. Documentation generator

Update the existing generator and navigation
templates to support the new contextual hierarchy.

Decouple documentation placement from physical
Python package placement.

Use the current public API as the source of truth.

Preserve live signature extraction.

Automatically remove obsolete generated pages
and duplicate catalogue entries.

Do not introduce a new documentation framework.

## 10. Restrictions

This is exclusively a documentation task.

Do not:

- Move Python implementations.
- Modify runtime code.
- Change constructors.
- Introduce dependencies.
- Restore legacy APIs.
- Rewrite existing scientific descriptions
  unnecessarily.
- Repeat full documentation or benchmark audits.

Preserve the existing Models and Components labels.

## 11. Validation

Verify:

- Components contains only generic components.
- Method-specific components appear within Models.
- All existing public objects remain documented.
- No canonical documentation pages are duplicated.
- DirectRegression exposes its available architectures.
- Generic component subtypes are correctly organized.
- Internal links and navigation resolve.
- Existing notebooks and examples remain accessible.
- The documentation imports the v0.1 checkout.

Build using:

    /tmp/rulforge-lumina-env/bin/python -m sphinx \
        -j 4 -b html -W --keep-going \
        docs docs/_build/scientific-html

Do not install or upgrade dependencies.

Do not run training benchmarks.

## 12. Deliverable

Generate:

    reports/docs_contextual.md

Include:

- Final documentation hierarchy.
- Generic component classifications.
- Relocated method-specific documentation.
- Public documentation coverage.
- Validation and build results.
- Remaining compatibility limitations.

Actually implement the changes.

Prioritize contextual usability, scientific clarity,
minimal duplication and low token consumption.
