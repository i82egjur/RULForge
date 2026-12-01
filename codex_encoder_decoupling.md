# RULForge: Encoder Aggregation and Projection Decoupling

## Objective

Inspect all current encoder implementations, inventory
their output aggregation and projection operations,
and subsequently decouple these responsibilities.

Work exclusively against the current source code.
Class names, registries, constructors and presets may
have changed during previous refactorings.

Complete the inventory before modifying the code.
Then proceed with the implementation without requiring
additional confirmation.

## 1. Design principles

Separate three computational responsibilities:

- Encoder: feature extraction.
- Aggregator: selection or reduction of representations.
- Projector: transformation of encoded representations.

Aggregation and projection must be independently
configurable and optional.

Prefer composition over inheritance.

Reuse existing components rather than introducing
parallel implementations or unnecessary abstractions.

Preserve the current class-based public API.

Do not reintroduce public builders, experiment factories
or nested configuration requirements.

## 2. Inventory of current implementations

Inspect every existing encoder.

Follow each encoder from:

- Constructor.
- Component initialization.
- Forward computation.
- Output representation.
- Downstream consumers.
- Model constructors.
- Predefined configurations.

Do not rely exclusively on class names, documentation
or previous architectural catalogs.

Identify all aggregation and selection operations,
including operations implemented directly through
tensor indexing, slicing or reductions.

Investigate, where present:

- Last timestep selection.
- Last valid timestep selection.
- Recurrent hidden-state extraction.
- Bidirectional state concatenation.
- Mean and sum pooling.
- Max pooling.
- Masked pooling.
- Adaptive pooling.
- Attention pooling.
- Multi-head attention pooling.
- Graph pooling.
- Flattening and reshaping.
- Feature or state selection.

Identify all output projections, including:

- Linear transformations.
- Affine transformations.
- MLP transformations.
- Contrastive projection heads.
- Sequence-wise projections.
- Gaussian latent parameterization.
- Variational latent parameterization.
- Diffusion coefficient parameterization.
- Feature dimensionality reduction.

These are inspection candidates, not requirements
to implement new components.

Distinguish genuine aggregation from tensor reshaping
and other representation transformations.

### Inventory deliverable

Before modifying source code, generate:

reports/encoder_decoupling/INVENTORY.md

Include one row per distinct computational behaviour.

Use the following columns:

| Encoders and source locations |
| Original output and dimensions |
| Aggregation or selection |
| Projection and output dimensions |
| Downstream consumers |
| Existing reusable component |

For aggregation, explicitly document:

- Selected dimension.
- Tensor shapes.
- Padding treatment.
- Masks.
- Sequence lengths.
- Bidirectional state handling.
- Ordering of operations.

For projection, explicitly document:

- Mathematical transformation.
- Trainable parameters.
- Input and output dimensions.
- Produced representation parameters.
- Whether it operates globally or per timestep.
- Activation and normalization operations.

If an encoder directly returns a sequence, vector,
hidden state or structured representation, record
that behaviour explicitly.

Classify each operation as:

- Already shared.
- Duplicated across implementations.
- Embedded inside an encoder.
- Architecturally inseparable from feature extraction.
- Belonging to a downstream predictor.
- Pure shape manipulation.

Include source file and line references.

Complete this inventory before modifying the library.

## 3. Target architecture

Follow the existing package organization.

A possible organization is:

architectures/
    encoders/
    aggregators/
    projectors/
    regressors/
    decoders/
    components/

Inspect the existing components directory before
creating new packages.

If suitable aggregation or projection modules
already exist, extend or reorganize them.

Do not maintain multiple competing implementations
of the same operation.

Do not create empty categories or placeholder classes.

## 4. Aggregation decoupling

Extract aggregation operations that consume an
already encoded representation.

Examples of potentially reusable aggregators:

- LastStateAggregator.
- LastValidStepAggregator.
- MeanPooling.
- MaxPooling.
- AttentionPooling.
- GraphPooling.

Create only components justified by the inventory.

Reuse existing equivalent implementations.

Preserve:

- Mask semantics.
- Padding behaviour.
- Sequence lengths.
- Bidirectional state handling.
- Hidden and cell state accessibility.
- Tensor dimensions.
- Trainable attention parameters.

Do not replace recurrent hidden-state extraction
with last-timestep selection unless they are
demonstrably equivalent.

In particular, bidirectional recurrent outputs
may require different state selection semantics.

### Attention

Distinguish two responsibilities:

1. Attention involved in feature extraction.

   Keep this attention inside the encoder.

2. Attention applied to an encoded sequence
   to obtain a summarized representation.

   Extract this operation as a reusable aggregator
   when mathematically appropriate.

Do not extract internal Transformer self-attention
merely because it uses attention.

## 5. Projection decoupling

Extract transformations applied to the encoded
representation after feature extraction.

A projection may operate on:

- A vector representation.
- Every timestep of a sequence.
- A selected recurrent state.
- A structured latent representation.

Preserve the original order of operations.

Do not impose aggregation before projection if the
original implementation applies projection first.

### Linear and MLP projections

Reuse existing linear and dense network utilities.

Parameterize differences involving:

- Input dimensions.
- Output dimensions.
- Hidden dimensions.
- Activation functions.
- Dropout.
- Normalization.
- Bias.
- Initialization.

Avoid method-specific projection classes when an
existing configurable implementation is sufficient.

### Probabilistic projections

Distinguish:

- Gaussian latent distributions.
- Variational latent distributions.
- Diffusion coefficients.
- Predictive RUL distributions.

A head that parameterizes a latent distribution may
be implemented as a projector.

A head that parameterizes the predictive distribution
of RUL belongs to the regressor or predictor.

Do not treat latent uncertainty as predictive
uncertainty automatically.

Preserve existing:

- Mean parameterization.
- Variance and log-variance semantics.
- Standard deviation transformations.
- Diffusion coefficient semantics.
- Positivity constraints.
- Clamping.
- Reparameterization.
- Gradient behaviour.
- Stochastic sampling.

Do not move sampling operations without verifying
their effect on training and inference.

## 6. Representation accessibility

The composed model must retain access to the original
encoded representation when required.

Preserve access to:

- Complete encoded sequences.
- Hidden states.
- Cell states.
- Graph representations.
- Masks and sequence lengths.
- Distribution parameters.

A decoder or auxiliary consumer must not be forced
to consume the aggregated representation.

Preserve existing multi-branch computation.

For example:

    encoded = encoder(x)

    aggregated = aggregator(encoded)

    projected = projector(aggregated)

    prediction = regressor(projected)

    reconstruction = decoder(encoded)

This is illustrative only.

The actual implementation must preserve the existing
execution order, representation contracts and branches.

Do not force all models into a single sequential
pipeline when their computational graphs differ.

## 7. Model integration

Integrate the extracted components into the actual
model constructors and existing configuration system.

Users should be able to select independently:

- Encoder.
- Aggregator.
- Projector.
- Regressor.
- Decoder, when required.

Aggregation and projection must both be optional.

Prefer ordinary class construction, consistent with
the current public API.

An illustrative interface is:

    model = SomeModel(
        encoder=LSTMEncoder(...),
        aggregator=AttentionPooling(...),
        projector=LinearProjection(...),
        regressor=MLPRegressor(...),
    )

The actual example must use implemented classes
and valid constructor signatures.

Do not introduce a public ModelBuilder or Experiment
abstraction.

Preserve all existing predefined model defaults.

Ensure that changing an aggregator does not require
reimplementing or subclassing its encoder.

Ensure that changing a projector does not require
reimplementing or subclassing its encoder.

Validate component compatibility before execution
using the existing representation contracts.

## 8. Consolidate encoder variants

After completing the inventory, identify encoders
that differ only in:

- Output selection.
- Pooling.
- Attention-based aggregation.
- Final linear projection.
- Final MLP projection.
- Latent distribution parameterization.

Unify their feature extraction implementations when
the preceding computations are equivalent.

Represent the differences using configurable
aggregation and projection components.

Do not merge encoders based exclusively on similar
class names or source code.

Preserve genuinely distinct recurrent, convolutional,
graph and probabilistic computations.

Remove redundant implementations only after their
consumers have been migrated.

Preserve existing scientific presets.

## 9. Compatibility and cleanup

Update all affected:

- Model constructors.
- Public exports.
- Registries, if still used.
- Predefined configurations.
- Imports.
- Existing examples.
- Relevant tests.
- Sphinx documentation.

Preserve existing public model identifiers.

Preserve checkpoint compatibility where practical.

If moving trainable aggregation or projection layers
changes state-dictionary keys, reuse the existing
checkpoint migration mechanism where available.

Do not create a large compatibility framework.

Document any unavoidable compatibility limitations.

Do not modify unrelated architectures, losses,
datasets or training protocols.

Do not reintroduce previously removed experimental
or unpublished methods.

## 10. Lightweight numerical validation

Before modifying each affected computational pattern,
capture a small reproducible reference case.

Compare the original and refactored implementations
using:

- Identical inputs.
- Identical trainable weights.
- Identical random seeds.
- Identical train/eval modes.

Verify output dimensions and numerical equivalence.

Cover representative cases identified in the inventory,
particularly:

- Padded windows.
- Variable sequence lengths.
- Masked aggregation.
- Bidirectional recurrent states.
- Vector and sequence outputs.
- Sequence-wise projections.
- Gaussian and variational latent outputs.
- Stochastic projections.
- Decoders consuming complete sequences.
- Models with multiple representation consumers.
- Models without aggregation.
- Models without projection.

Where stochastic operations are involved, control
randomness appropriately.

For actual computational consolidation, perform a
minimal gradient check where needed to detect
unintended changes in trainability.

Reuse existing tests whenever possible.

Do not:

- Run full training benchmarks.
- Run the complete test suite repeatedly.
- Perform hyperparameter optimization.
- Create an extensive regression testing framework.
- Generate unnecessary validation artifacts.

Only run tests relevant to the affected behaviour.

## 11. Documentation

Update Sphinx to explain the separation between:

- Encoders.
- Aggregators.
- Projectors.
- Regressors.
- Decoders.

Document the actual reusable components and their
input/output contracts.

Provide at least one executable example in which
the encoder remains unchanged while:

1. Only its aggregation is replaced.
2. Only its projection is replaced.

Use ordinary imports and class constructors.

Include a minimal fit() and predict() example where
appropriate.

Use collapsible sections for detailed parameters
and mathematical descriptions.

Avoid large tables in the public documentation.

The inventory report may use tables.

Regenerate MODEL_CATALOG.md if an existing generator
is available.

Build Sphinx once after completing the changes.

## 12. Deliverables

Generate:

reports/encoder_decoupling/INVENTORY.md
reports/encoder_decoupling/FINAL_REPORT.md

The inventory must be completed before implementation.

The final report must contain:

- Extracted aggregation components.
- Extracted projection components.
- Reused existing components.
- Consolidated encoder implementations.
- Removed redundant code.
- Operations intentionally retained inside encoders.
- Justification for non-extracted operations.
- Updated model constructors.
- Representation compatibility.
- Numerical validation results.
- Remaining limitations.
- A real executable composition example.

Report the number of encoder implementations before
and after the refactoring.

Also report the final number of distinct aggregation
and projection implementations.

Keep the reports concise.

## 13. Execution order

1. Inspect the current source code.
2. Complete the inventory.
3. Establish minimal numerical reference cases.
4. Extract reusable aggregators.
5. Extract reusable projectors.
6. Integrate them into existing models.
7. Consolidate equivalent encoder variants.
8. Remove redundant implementations.
9. Perform targeted validation.
10. Update documentation.
11. Generate the final report.

Actually implement the changes.

Do not stop after completing the inventory.

Prioritize scientific equivalence, simplicity,
composability and minimal code duplication.
