# RULForge: Unified and Composable Projector

## Objective

Unify the existing aggregation and projection components
under a single public architectural component: projector.

Users must be able to select one or multiple sequential
transformations between the encoder and downstream
consumers.

Inspect the current implementation before making changes.
Previous refactoring agents may have modified classes,
registries, constructors and module locations.

Actually implement the changes.

## 1. Architectural principles

The primary architectural components must be:

- Encoder: feature extraction.
- Projector: representation transformation.
- Regressor: RUL prediction.
- Decoder: reconstruction or sequence decoding.

From the public API perspective, aggregation and
projection belong to the same component category.

Internally, preserve the mathematical distinction
between aggregation, selection and transformation.

Do not maintain aggregator as an independent public
constructor parameter or component catalog.

Preserve attention mechanisms that participate in
feature extraction inside their respective encoders.

## 2. Inspect existing implementations

Identify all current:

- Aggregators.
- Projectors.
- Pooling operations.
- Representation selection operations.
- Latent distribution heads.
- Projection registries.
- Architecture constructors.
- Configuration mechanisms.
- Predefined model defaults.

Read previous encoder decoupling and projector reports
if available.

Reuse existing implementations.

Do not repeat the previous architectural audit
unnecessarily.

## 3. Public projector module

Create or consolidate a public module at:

    rulforge.architectures.projector

This module must expose all available representation
transformation components.

Include existing operations such as:

- Last timestep selection.
- Last valid timestep selection.
- Recurrent state selection.
- Mean pooling.
- Max pooling.
- Attention pooling.
- Graph pooling.
- Flattening.
- Linear projection.
- Dense or MLP projection.
- Gaussian latent projection.
- Variational latent projection.
- Diffusion projection.
- Identity.

These are illustrative categories.

Only expose operations that actually exist in the
current library.

Move existing aggregators into the projector namespace.

Preserve previous import paths through minimal
compatibility exports where necessary.

Do not duplicate implementations or registries.

## 4. Public projector parameter

Support the following forms in public architecture
constructors.

### A. Original transformation pipeline

    projector="original"

This must be the default.

Resolve the complete original transformation pipeline
for each architecture or predefined model.

For example, an original pipeline may contain:

    attention pooling -> dense projection

Or:

    last state selection -> Gaussian projection

Or no transformation at all.

Preserve the original operations, order, parameters
and effective defaults.

### B. Single registered transformation

    projector="attention"

Resolve the requested operation using the existing
component registry.

Support component hyperparameters following the
current configuration conventions.

### C. Single external transformation

    projector=MyProjector(...)

Accept any compatible torch.nn.Module instance.

Do not require registration or inheritance from a
RULForge-specific base class.

Preserve its identity, parameters and initial weights.

### D. Multiple registered transformations

    projector=["attention", "dense"]

Construct and execute transformations in the exact
order provided.

Each operation consumes the output of the previous one.

### E. Multiple parameterized transformations

Support a sequence of independently configured modules:

    projector=[
        AttentionPooling(input_dim=64),
        DenseProjection(input_dim=64, output_dim=32),
    ]

Use the actual existing implementation names and
constructor parameters.

### F. Mixed transformation pipeline

Support lists combining registered names and external
module instances:

    projector=[
        "mean_pooling",
        MyCustomProjector(...),
    ]

### G. No transformation

    projector=None

Bypass all projection and aggregation operations.

Return the original encoded representation to the
appropriate downstream consumer.

An empty list may be treated as an empty pipeline.

Document this behaviour consistently.

## 5. Declarative configuration

Support individual and sequential transformations
through the existing declarative configuration system.

An illustrative configuration is:

    "projector": [
        {
            "name": "attention",
            "params": {"input_dim": 64}
        },
        {
            "name": "dense",
            "params": {"output_dim": 32}
        }
    ]

Adapt this example to the actual configuration format.

Each transformation must support independent parameters.

Do not introduce a new configuration system.

External Python module instances are supported through
Python constructors, not through arbitrary class
serialization in declarative configurations.

## 6. Sequential composition

Reuse an existing composition mechanism if available.

Otherwise, implement a minimal ProjectorPipeline
using torch.nn.Module.

Use nn.Sequential where all component contracts are
compatible with standard sequential execution.

Use nn.ModuleList when operations require masks,
sequence lengths, recurrent states or structured
representations.

All trainable transformations must be registered
as child modules.

Ensure that their parameters participate in:

- model.parameters()
- model.state_dict()
- Optimizer construction.
- Gradient propagation.
- Device and dtype transfers.
- train() and eval() propagation.

Do not clone, reconstruct or reinitialize externally
provided module instances.

Do not implement an unnecessarily complex execution
framework.

## 7. Representation compatibility

A projector may consume or produce:

- Vectors.
- Sequences.
- Recurrent states.
- Graph representations.
- Gaussian latent parameters.
- Diffusion parameters.
- Other existing structured representations.

Do not require every transformation to consume
or return a vector.

For example, both pipelines may be valid:

    sequence -> attention pooling -> dense -> vector

    sequence -> dense -> mean pooling -> vector

Preserve the exact order specified by the user.

Preserve mask, padding, length and recurrent-state
semantics throughout the pipeline.

Do not silently discard metadata required by a
subsequent operation.

Reuse existing representation contracts.

When compatibility fails, identify:

- The failing pipeline stage.
- The producing component.
- Its output dimensions and representation type.
- The receiving component.
- Its expected input contract.

Unknown names must produce an error listing the
available registered transformations.

Do not automatically insert adapters or alter
user-provided modules to resolve incompatibilities.

## 8. External projector contract

Document the minimum contract for an external
torch.nn.Module.

Explain:

- Expected input representation.
- Forward method requirements.
- Output representation.
- Input and output dimensions.
- Optional output metadata.
- Mask and sequence-length handling when required.

Reuse existing output specification conventions.

If metadata cannot be inferred safely, require only
the information needed by downstream components.

Do not execute arbitrary external forward methods
during construction solely to infer dimensions.

## 9. Preserve predefined models

For every existing preset, combine its original
aggregation and projection operations into the
default projector pipeline.

Preserve:

- Original mathematical operations.
- Execution order.
- Effective hyperparameters.
- Parameter initialization.
- Masks and sequence lengths.
- Bidirectional state handling.
- Probabilistic representations.
- Training behaviour.
- Predictive behaviour.

A preset that previously had no aggregation or
projection must remain unchanged.

Preserve access to original encoded representations
for decoders and auxiliary consumers.

Do not force every decoder to consume the final
projector output.

Preserve historical checkpoint compatibility where
practical using existing mechanisms.

## 10. Remove redundant aggregation abstraction

Remove aggregator as an independent public
architectural component.

Update:

- Public constructors.
- Architecture configurations.
- Registries.
- Model composition.
- Imports and exports.
- Examples.
- Documentation.

Consolidate the aggregator and projector catalogs
into one authoritative projector catalog.

Retain minimal historical compatibility only when
necessary.

Do not maintain two equivalent public APIs.

Do not move predictive RUL distribution heads into
projector: they belong to the regressor.

## 11. Public API

The intended interface is:

    model = CustomArchitecture(
        encoder=encoder,
        projector=[
            "attention",
            DenseProjection(...)
        ],
        regressor=regressor,
        decoder=decoder,
    )

The example is illustrative.

Use the actual current public architecture constructor.

Do not reintroduce public ModelBuilder classes,
experiment factories or unnecessary wrappers.

Preserve the ordinary class-based fit() and predict()
workflow.

## 12. Lightweight validation

Only perform targeted acceptance tests.

### Original behaviour

Using identical weights and inputs, verify that:

- Omitting projector preserves existing outputs.
- projector="original" preserves existing outputs.
- Presets without transformations remain unchanged.

### Sequential composition

Verify that a pipeline containing two registered
operations executes them in the specified order.

Compare its output against manually applying the
same operations consecutively.

Verify independently configured hyperparameters.

### External module

Define a small external nn.Module inside the test.

Inject it into a projector pipeline.

Verify:

- Exact instance identity.
- Registration in model.parameters().
- Registration in model.state_dict().
- Gradient propagation.

### No projection

Verify that projector=None bypasses the entire
transformation pipeline.

### Compatibility

Verify informative errors for:

- Unknown transformation names.
- Incompatible consecutive dimensions.
- Incompatible representation types.

Include a representative masked or probabilistic
pipeline if affected by the changes.

Do not run:

- The complete test suite.
- Full training benchmarks.
- Exhaustive checkpoint audits.
- Hyperparameter optimization.
- Large regression testing infrastructures.

Keep tests small and directly related to the changes.

## 13. Sphinx documentation

Replace separate Aggregators and Projectors sections
with a single Projectors section.

Organize the available transformations internally into:

- Selection and pooling.
- Attention-based transformations.
- Dense transformations.
- Probabilistic latent transformations.
- Other existing operations.

Document the public constructor, selectable names
and transformation composition.

Use expandable sections for detailed parameters.

Avoid oversized tables.

Provide executable examples using the same
architecture with:

1. Original projector.
2. Single registered operation.
3. Multiple registered operations.
4. Multiple parameterized operations.
5. Mixed registered and external operations.
6. No projector.

Use actual imports and constructor signatures.

Build Sphinx once after completing the implementation.

Regenerate MODEL_CATALOG.md if the generator exists.

## 14. Deliverables

Implement the complete refactoring.

Generate a concise report:

    reports/unified_projector.md

Include:

- Final public import path.
- Available transformation names.
- Updated constructor signature.
- Declarative configuration syntax.
- Reused components.
- Removed aggregation abstractions.
- Original pipeline resolution.
- Executable composition examples.
- Targeted validation results.
- Remaining compatibility limitations.

Do not redesign unrelated components.

Do not modify scientific formulations.

Do not introduce new dependencies.

Prioritize simplicity, composability and minimal
code duplication.

Stop once the acceptance criteria pass.
