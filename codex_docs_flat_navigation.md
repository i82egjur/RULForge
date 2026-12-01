# RULForge: Flat Navigation and Contextual Component Catalogues

## Objective

Simplify the documentation navigation while preserving
detailed scientific and architectural classifications
inside individual catalogue pages.

Work exclusively in /home/regea/rul_lib-v0.1.

Actually implement the documentation changes.

## 1. Main sidebar

Preserve the following navigation:

Getting Started
    Installation
    Quickstart
    Notebooks
    Usage Examples

Models
    Direct Regression
    Pseudo-Labelling
    Survival
    Similarity
    Representation Learning

Components
    Encoders
    Projectors
    Regressors
    Decoders
    Layers
    Losses
    Training
    Inference

Keep the three main sections expanded by default.

Component categories must be direct navigation links,
not expandable trees containing subtypes or classes.

Do not display individual component classes in the
left sidebar.

Do not display generic and method-specific branches
in the sidebar.

Place detailed classifications inside catalogue pages.

## 2. Component catalogue organization

Organize each component catalogue into two sections:

    Generic Components
    Method-specific Components

Adapt the headings to the component type:

    Generic Encoders
    Method-specific Encoders

    Generic Regressors
    Method-specific Regressors

    Generic Losses
    Method-specific Losses

Apply this principle consistently to all component
categories.

Include only existing public implementations.

Do not create empty sections.

## 3. Encoders

Organize the Encoders page as follows:

Encoders
    Generic Encoders
        Convolutional-based
        Recurrent-based
        Attention and Transformer-based
        Dense-based
        Probabilistic
        Hybrid
        Other justified architectural families

    Method-specific Encoders
        Direct Regression
        Pseudo-Labelling
        Survival
        Similarity
        Representation Learning

Within Representation Learning, introduce additional
methodological subdivisions only when useful:

    Metric Learning
    Reconstruction
    Generative

Inspect the actual implementation and ownership
of each encoder.

Do not classify complete prediction architectures
as encoders.

Do not classify a component as generic merely because
it inherits from a generic base class.

## 4. Other component catalogues

Apply the same organization to:

- Projectors.
- Regressors.
- Decoders.
- Layers.
- Losses.
- Training strategies.
- Inference strategies.

Generic components should be classified according
to their functional or mathematical subtype.

For example:

Projectors:
    Pooling
    Selection
    Attention
    Projection

Regressors:
    Deterministic
    Probabilistic

Decoders:
    Convolutional
    Recurrent
    Attention and Transformer
    Dense

Losses:
    Regression
    Probabilistic
    Reconstruction
    Regularization

These classifications are illustrative.

Use the actual current implementations.

Method-specific components should be grouped according
to their methodological family and actual consumers.

## 5. Catalogue presentation

Each subtype should contain a compact table:

    Name | Description | Documentation

Use concise methodological descriptions.

Each entry must link to its individual canonical page.

Do not reproduce constructor parameters, complete
equations or detailed explanations inside tables.

Use the page's right-hand table of contents to
navigate between component subtypes.

The left sidebar must remain compact.

## 6. Models pages

Each methodological family page must contain its
scientific methods and associated components.

Each individual model page must explain:

- Default architecture.
- Available encoders or backbones.
- Available projectors.
- Available regressors.
- Available decoders.
- Compatible losses.
- Training and fine-tuning strategies.
- Method-specific components.

Only include applicable component types.

Distinguish generic alternatives from components
specifically designed for the method.

Provide links to canonical component documentation.

Do not claim unsupported compatibility.

## 7. Direct Regression

The DirectRegression page must explicitly list
all available complete prediction architectures.

Group them into:

    Convolutional
    Recurrent
    Transformer
    Graph

Preserve the existing 19-architecture inventory
if it still matches the source code.

For each architecture, show:

- Name.
- Registered identifier.
- Methodological description.
- Documentation link.

Include examples of architecture selection by name
and by object.

Complete architectures must appear in this catalogue,
not in the Encoders catalogue unless they also
implement a genuine independent encoder interface.

Probabilistic methods must document their own
compatible backbones and specific components.

## 8. Canonical component documentation

Maintain exactly one authoritative documentation
page per public component.

A component may be linked from:

- Its component-type catalogue.
- Its methodological family.
- Individual compatible model pages.
- Usage examples and notebooks.

These must be links to the same canonical page,
not duplicated documentation.

Preserve existing verified scientific descriptions,
equations, diagrams, signatures and references.

## 9. Individual pages and navigation

Keep individual model and component pages accessible
through catalogue links and search.

They do not need to appear individually in the
left sidebar.

Use the existing Sphinx and Lumina mechanisms
to control navigation depth and visibility.

Preserve breadcrumbs and right-hand page contents.

Ensure that hiding pages from the sidebar does not
remove them from the documentation build or search.

## 10. Documentation generator

Update the existing generator to produce:

- Flat sidebar navigation.
- Component-type catalogues.
- Generic component classifications.
- Method-specific component classifications.
- Contextual component references in model pages.

Use the live source code and public exports.

Preserve automatic signature extraction.

Do not maintain separate handwritten inventories.

Do not introduce a new documentation framework.

Remove obsolete generated catalogue pages and links.

## 11. Restrictions

This is exclusively a documentation task.

Do not:

- Modify runtime implementations.
- Move Python source files.
- Modify constructor signatures.
- Introduce dependencies.
- Restore legacy APIs.
- Rewrite verified scientific descriptions.
- Redesign the homepage or theme.
- Repeat previous comprehensive documentation audits.

Preserve the existing Getting Started resources.

## 12. Validation

Verify:

- Components has no nested sidebar trees.
- Every component category opens its catalogue page.
- Generic and method-specific components are listed.
- All existing public components remain discoverable.
- Each public object has one canonical page.
- DirectRegression lists its available architectures.
- Model pages link to compatible components.
- Internal links and search work correctly.
- Existing notebooks remain accessible.

Verify imports resolve to the v0.1 worktree.

Do not execute training benchmarks.

## 13. Build

Use the existing Lumina documentation environment:

/tmp/rulforge-lumina-env/bin/python -m sphinx \
    -j 4 -b html -W --keep-going \
    docs docs/_build/scientific-html

Do not install or upgrade dependencies.

## 14. Deliverable

Generate:

    reports/docs_flat_navigation.md

Report:

- Final sidebar structure.
- Component catalogue classifications.
- Generic and method-specific component counts.
- Canonical documentation coverage.
- Build results.
- Remaining limitations.

Actually implement the changes.

Prioritize compact navigation, contextual discovery,
scientific clarity and minimal documentation duplication.
