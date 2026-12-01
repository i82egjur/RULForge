# RULForge v0.1: Documentation Simplification

## Objective

Completely simplify the existing RULForge documentation.

The current website reflects the former library
architecture and contains too many overlapping
navigation categories.

Replace this organization with exactly two main
documentation sections:

- Models
- Components

Actually implement the changes.

Work exclusively in:

    /home/regea/rul_lib-v0.1

Do not modify the original rul_lib repository.

## 1. Source of truth

Inspect the current implementations in:

    rulforge/methods/
    rulforge/components/

The actual current source code determines the
documentation hierarchy.

Do not reuse obsolete inventories.

Do not assume that the historical 40 models remain
40 independent scientific methods.

Distinguish:

- Scientific methods.
- Complete architectures.
- Architectural components.
- Configurable variants.
- Training and inference strategies.
- Loss functions.

## 2. Remove the old navigation structure

Remove the following independent top-level sections:

- Getting Started.
- User Guide.
- Architectures.
- Loss Functions.
- Learning and Training.
- Inference and Uncertainty.
- Evaluation.
- API Reference.
- References.

The sidebar must contain exactly two main expandable
entries:

    Models
    Components

Retain a minimal landing page accessible through
the RULForge logo.

Integrate essential usage information into Models.

Integrate scientific references into individual
component and method pages.

Integrate API documentation into individual pages.

Document evaluation usage where relevant without
creating another top-level navigation section.

Do not maintain parallel documentation taxonomies.

## 3. Models

The Models documentation section corresponds to:

    rulforge.methods

Organize scientific methods according to the actual
package structure:

    Models
        Direct Regression
            Deterministic
            Probabilistic
        Pseudo-Labelling
        Survival
        Similarity
        Representation Learning
            Metric Learning
            Reconstruction
            Generative

Adapt the hierarchy to the current implementation.

Only document actual scientific recipes here.

Do not classify individual direct regression
architectures as independent scientific methods
if they are now components of DirectRegression.

For example, CNN, LSTM and graph architectures
belong under Components rather than appearing as
independent regression methodologies.

Document the actual probabilistic regression classes,
including where implemented:

- HeteroscedasticRegression
- MCDropoutRegression
- DeepEnsembleRegression
- LocalReparameterizationRegression
- FlipoutRegression
- RadialVariationalRegression

Do not restore historical BayesRUL or BayesianLSTM
pages as independent public methods.

## 4. Components

The Components documentation section corresponds to:

    rulforge.components

Reflect the real functional hierarchy:

    Components
        Generic
            Encoders
            Projectors
            Regressors
            Decoders
            Layers
            Losses
            Training
            Inference

        Direct Regression
            Architectures
                Convolutional
                Recurrent
                Transformer
                Graph
            Variational
            Ensemble
            Losses

        Pseudo-Labelling
        Survival
        Similarity

        Representation Learning
            Fine-Tuning
            Metric Learning
            Reconstruction
            Generative

Create sections only when corresponding public
components actually exist.

Do not create empty categories.

Keep internal execution infrastructure in core/
outside the public navigation.

Do not expose private auxiliary classes as public
components.

## 5. Direct regression architectures

Place all complete direct regression architectures
under:

    Components
        Direct Regression
            Architectures

Preserve the agreed taxonomy:

Convolutional:
    CNN
    InceptionTime
    MVCNN

Recurrent:
    LSTM
    AttentionLSTM
    CNLSTM

Transformer:
    GCUTransformer

Graph:
    ASTGCNN
    DVGTformer
    FCSTGNN
    GRUCM
    HAGCN
    HierCorrPool
    LOGO
    RGCNU
    STAGNN
    STFA
    STGNN
    STConv

Verify this inventory against the current source.

Do not duplicate these architectures under Models.

## 6. Individual documentation pages

Preserve existing verified scientific documentation.

Each public method or component should have exactly
one canonical documentation page.

Include where applicable:

- Actual class signature.
- Public import path.
- Source code link.
- Scientific overview.
- Architectural diagram.
- Mathematical formulation.
- Training strategy.
- Parameters.
- Input and output.
- Public methods.
- Usage examples.
- Notes and limitations.
- References.
- See also.

Do not rewrite verified scientific descriptions
unnecessarily.

Do not generate empty or irrelevant sections.

For configurable loss classes, document all supported
variants within the same page.

## 7. Simplify catalogue pages

Replace large flat catalogues with hierarchical
navigation.

Each methodological or architectural family should
have its own compact catalogue.

Use tables containing:

    Name | Description | Documentation

Do not maintain multiple alternative classifications.

Remove:

- Models by encoder architecture.
- Alternative model methodology catalogues.
- Duplicate architecture catalogues.
- Independent loss catalogues outside Components.
- Redundant API reference pages.

Preserve useful scientific content by integrating
it into the appropriate canonical page.

## 8. Remove legacy documentation

Inspect all documentation sources, templates,
generators, examples and navigation files.

Remove references to obsolete public paths:

    rulforge.models
    rulforge.architectures
    rulforge.losses
    rulforge.learning
    rulforge.training
    rulforge.inference
    rulforge.trainers

Use the actual current import paths.

Remove documentation for deleted classes,
legacy signatures, builders, factories and
historical compatibility wrappers.

Do not document unsupported development APIs.

Do not restore deleted implementations.

Remove obsolete generated RST and HTML pages.

Ensure obsolete components no longer appear in
the search index.

## 9. Public examples

All model examples must use direct class construction
from the actual current API.

Conceptual example:

    from rulforge.methods import DirectRegression

    model = DirectRegression(model="lstm")
    model.fit(...)
    predictions = model.predict(...)

Document custom component injection using actual
imports from rulforge.components.

Do not invent constructors or parameters.

Do not use build() methods or obsolete factories.

## 10. Simplify documentation generators

Inspect the existing documentation generator.

Remove outdated:

- Hardcoded model inventories.
- Legacy classification mappings.
- Duplicate page generation.
- Historical constructor inspection.
- Obsolete documentation templates.
- Parallel navigation generators.

Generate the documentation hierarchy from the
current public methods and components.

Automatically remove orphaned generated pages.

Maintain one source of truth for:

- Class names.
- Signatures.
- Parameters.
- Public imports.
- Catalogue entries.
- Component classifications.

Do not introduce a new documentation framework.

## 11. Visual design

Preserve the current visual theme.

Keep:

- Left navigation sidebar.
- Central documentation content.
- Right page table of contents.
- Search.
- Syntax highlighting.
- Mathematical rendering.
- Light and dark themes where supported.

Do not redesign the visual appearance.

Simplify the information architecture.

The left sidebar must display only:

    Models       >
    Components   >

Both entries must expand into their corresponding
functional categories.

## 12. Validation

Use the existing k40 environment or an existing
compatible documentation environment.

Do not upgrade or install dependencies.

Verify:

- Exactly two main navigation entries.
- Every public method has a canonical page.
- Every public component has a canonical page.
- No obsolete public import paths remain.
- No duplicate scientific documentation pages.
- Constructor signatures match the source.
- Catalogue entries match actual implementations.
- Internal links resolve.
- Search excludes removed classes.
- Mathematical expressions remain valid.

Verify that rulforge is imported from:

    /home/regea/rul_lib-v0.1

Do not import the original checkout accidentally.

Do not repeat previous scientific audits,
training benchmarks or complete library tests.

## 13. Clean documentation build

Identify the current Sphinx source and output
directories and existing documentation environment.

Build using:

    python -m sphinx

Perform a clean build into:

    docs/_build/scientific-html

Remove stale generated HTML and search indexes.

Do not delete useful documentation source files.

Missing Sphinx must not prevent the documentation
source cleanup.

Do not manage HTTP listeners or tmux from inside
the Codex sandbox.

## 14. Deliverables

Update:

    docs/
    CODE_STRUCTURE.md
    MODEL_CATALOG.md
    README.md

Generate a concise report:

    reports/docs_simplification.md

Include:

- Final documentation hierarchy.
- Actual public model count.
- Actual public component count.
- Removed obsolete pages.
- Removed duplicate catalogues.
- Simplified generators.
- Validation results.
- Documentation build status.
- Exact build directory.

## Acceptance criteria

The documentation must reflect the current v0.1
architecture rather than its historical evolution.

Exactly two top-level sections:

    Models
    Components

No redundant taxonomies.
No obsolete scientific methods.
No legacy public signatures.
No duplicate documentation pages.
No independent top-level API reference.

Do not modify runtime library implementations.
Do not perform Git commits inside the sandbox.

Actually implement the simplification.

Prioritize simplicity, clarity and low token
consumption.
