# RULForge: Modular Representation Learning Models

## Objective

Review all representation learning methodologies
currently implemented in RULForge.

Make their internal neural architectures configurable
through their public class constructors.

Separate the scientific learning methodology from
the neural architecture used to implement it.

Actually implement the changes.

Use the current source code as the source of truth.
Do not assume historical class names or signatures
remain valid.

## 1. Identify affected methods

Inspect all existing representation learning models,
including, where available:

- CVAE.
- RVAE.
- RVE.
- VAE.
- SAM-SVAE.
- CBHRL.
- USL.
- SSL.
- Siamese learning.
- Autoencoder-based methods.
- Contrastive learning.
- Temporal representation learning.
- Koopman-based methods.
- KIDM.
- TFK-VAE.
- Adversarial representation learning.
- Other existing representation learning methodologies.

This list is not exhaustive.

Do not reintroduce previously removed methods or
unpublished experimental proposals.

Identify every model whose learning methodology
could be separated from its internal architecture.

## 2. Initial architecture inventory

Before modifying the code, inspect every affected
model and identify:

- Encoder.
- Projector.
- Regressor.
- Decoder.
- Auxiliary components.
- Representation contracts.
- Pretraining objective.
- Regression objective.
- Training strategy.
- Fine-tuning strategy.
- Architecture-specific assumptions.

Determine which components are:

- Hardcoded inside the model.
- Already configurable.
- Constructed indirectly.
- Reusable.
- Methodologically essential.
- Optional.

Identify the exact original architecture and its
effective hyperparameters.

Generate:

    reports/representation_modularity/INVENTORY.md

Complete the inventory before modifying the code.

## 3. Public constructor interface

Expose the relevant architectural components
directly through each model constructor:

    encoder
    projector
    regressor
    decoder

For example:

    model = CVAE(
        encoder=encoder,
        projector=projector,
        regressor=regressor,
        decoder=decoder,
    )

Only expose components that are meaningful for
the corresponding methodology.

Do not add a decoder parameter to methods that
do not use decoding.

Do not add unused constructor parameters merely
to impose a uniform signature.

Use explicit constructor signatures.

Do not introduce legacy signatures, argument
translation mechanisms or unnecessary **kwargs.

## 4. Preserve original architectures

Omitting an architectural component must preserve
the original implementation and effective defaults.

For example:

    model = CVAE()

must reproduce the current default CVAE architecture
and learning procedure.

Users must be able to replace a single component
without reconstructing the remaining architecture.

For example:

    model = CVAE(encoder=custom_encoder)

must preserve the original projector, regressor
and decoder whenever compatible.

Use the existing default resolution conventions.

Avoid maintaining multiple sources of defaults.

Distinguish explicitly between:

- Selecting the original component.
- Injecting a custom component.
- Disabling an optional component.

Do not use None ambiguously for these operations.

## 5. Encoder configurability

Allow each representation learning model to accept
compatible encoder instances.

Reuse existing encoder implementations.

Potential compatible architectures include:

- LSTM.
- GRU.
- CNN.
- TCN.
- Transformer.
- MLP.
- Graph neural networks.

Compatibility must depend on the actual representation
contract rather than the encoder class name.

Do not require every encoder to be recurrent.

Do not force all encoders to return vectors.

Preserve access to:

- Encoded sequences.
- Latent vectors.
- Hidden states.
- Cell states.
- Masks.
- Sequence lengths.
- Structured representations.

When a methodology requires specific architectural
properties, validate those requirements explicitly.

Do not claim universal encoder compatibility.

## 6. Projector configurability

Preserve the unified projector interface.

Support the currently implemented forms:

    projector="original"
    projector="dense"
    projector=["attention", "dense"]
    projector=CustomProjector(...)
    projector=None

The projector may perform:

- Representation selection.
- Pooling.
- Attention-based aggregation.
- Linear or nonlinear transformations.
- Latent distribution parameterization.
- Sequence-wise projection.

Preserve original transformation ordering.

Do not reintroduce aggregator as a separate public
architectural component.

Distinguish latent projections from predictive
RUL distribution heads.

Allow a deterministic encoder followed by a
probabilistic latent projector when compatible
with the learning methodology.

For variational methods, changing the encoder
must not accidentally remove the required
variational latent distribution.

## 7. Regressor configurability

Allow the user to replace the original regression
head with a compatible regressor.

Preserve the original regressor by default.

Potential compatible regressors include:

- Linear regression heads.
- MLP regression heads.
- Recurrent regression heads.
- Gaussian regression heads.
- Other implemented probabilistic predictors.

Validate compatibility with:

- Latent representation dimensions.
- Regression loss.
- Prediction semantics.
- Training procedure.
- Uncertainty estimation.

Do not assume that replacing a deterministic
regressor with a probabilistic one is valid
without a compatible training objective.

Preserve the existing mechanism for selecting
regression objectives where available.

## 8. Decoder configurability

For models using reconstruction or decoding,
allow injection of a compatible decoder.

Preserve the original decoder by default.

Validate:

- Latent input dimensions.
- Sequence dimensions.
- Recurrent-state requirements.
- Conditioning variables.
- Reconstruction output dimensions.
- Reconstruction target semantics.

Do not force every decoder to consume the final
projector output.

Preserve access to the original encoded representation
when required by the scientific method.

A decoder may be disabled only if the methodology
does not require it for its learning objective
or predictive architecture.

## 9. External component injection

Accept compatible torch.nn.Module instances defined
outside RULForge.

Do not require users to:

- Register their classes.
- Modify RULForge source code.
- Inherit from a RULForge-specific base class.

Reuse the exact instances supplied by the user.

Do not clone, reconstruct or reinitialize their weights.

Ensure that injected components:

- Are registered as child modules.
- Appear in model.parameters().
- Appear in state_dict().
- Receive gradients when trainable.
- Participate in optimizer construction.
- Support device and dtype transfers.
- Follow train() and eval() modes.

Preserve the intended freezing policy during
pretraining and fine-tuning.

## 10. Scientific methodology preservation

Changing an architecture must not silently change
the underlying representation learning methodology.

For example:

CVAE:
    Preserve conditioning, variational inference
    and the implemented reconstruction and KL objectives.

Contrastive methods:
    Preserve pair construction, representation
    relationships and contrastive objectives.

Autoencoder methods:
    Preserve the reconstruction objective and its
    required representation contracts.

Temporal methods:
    Preserve temporal ordering, dynamics and
    temporal learning objectives.

Koopman methods:
    Preserve the required latent dynamics and
    Koopman operator semantics.

These examples are conceptual.

Inspect the actual implementations before defining
method-specific requirements.

Do not replace mathematically distinct learning
objectives with generic alternatives.

## 11. Component compatibility

Reuse existing representation contracts.

Validate compatibility between:

- Encoder and projector.
- Projector and regressor.
- Encoder or latent representation and decoder.
- Model components and learning objective.
- Prediction outputs and regression loss.

Check dimensions and representation semantics
before training whenever possible.

Provide informative errors identifying:

- The producing component.
- Its output representation.
- The receiving component.
- Its required input representation.

Do not silently insert adapters or alter the
user-provided architecture.

Do not execute arbitrary external modules during
construction solely to infer dimensions.

Reuse the existing metadata conventions.

## 12. Simplify internal model implementation

Remove hardcoded architectural definitions from
representation learning models when those components
already exist elsewhere.

Do not duplicate neural architectures inside models.

Each model class should primarily define:

- Scientific learning methodology.
- Original component defaults.
- Component compatibility requirements.
- Training strategy.
- Inference behaviour.

Reuse existing training loops and learning protocols.

Prefer composition over inheritance.

Maintain one class per Python file.

Do not introduce:

- ModelBuilder.
- Experiment factories.
- Generic configured models.
- Global registries.
- Redundant selectors.
- Legacy construction pathways.

Model construction must occur directly through
the public class constructor.

## 13. Documentation

Update the individual documentation page of every
affected representation learning method.

Clearly specify:

- Default encoder.
- Default projector.
- Default regressor.
- Default decoder.
- Effective architectural hyperparameters.
- Required representation contracts.
- Replaceable architectural components.
- Methodologically essential components.
- Training-only and inference components.

Distinguish the original scientific architecture
from user-defined architectural variants.

For every affected model, provide:

Example A:
    Original architecture.

Example B:
    Replacement of one compatible component.

For representative methods, also provide:

Example C:
    Fully customized compatible architecture.

All examples must use actual public class imports
and executable constructor signatures.

Do not use builders or experiment factories.

Preserve the current scientific documentation style
and expandable parameter sections.

Regenerate MODEL_CATALOG.md if its generator exists.

## 14. Lightweight validation

Use the existing environment:

    Repository: /home/regea/rul_lib
    Conda environment: k40
    Python: 3.7.12
    PyTorch: 1.0.1

Do not update dependencies.

Perform targeted checks only.

For affected models, verify:

- Default construction remains functional.
- Original architecture defaults are preserved.
- Compatible custom encoders can be injected.
- Compatible custom regressors can be injected.
- Compatible custom decoders can be injected
  where applicable.
- Custom projector pipelines remain supported.
- Incompatible components produce clear errors.

For representative methodological families:

- Compare default outputs before and after using
  identical weights and inputs.
- Verify external component identity.
- Verify parameter registration.
- Verify gradient propagation.
- Execute minimal fit() and predict() workflows.

Use small synthetic tensors.

Use FD001 only if real data is required.

Do not run:

- Full training benchmarks.
- Complete test suites.
- Hyperparameter optimization.
- Extensive historical checkpoint audits.
- Repeated documentation builds.

Build Sphinx once after completing the changes.

## 15. Deliverables

Generate:

    reports/representation_modularity/INVENTORY.md
    reports/representation_modularity/FINAL_REPORT.md

The final report must include:

- Affected representation learning methods.
- Original architectural components.
- Final constructor signatures.
- Configurable architectural components.
- Required and optional components.
- Representation compatibility restrictions.
- Removed hardcoded architectures.
- Reused implementations.
- Lines of code before and after.
- Executable customization examples.
- Basic validation results.
- Remaining methodological restrictions.

Actually implement the refactoring.

Do not stop after producing the inventory.

Prioritize scientific correctness, architectural
flexibility, simplicity and minimal code duplication.

A representation learning methodology should not
require a new implementation merely because the
user selects a different compatible encoder.
