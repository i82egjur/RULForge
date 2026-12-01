# RULForge: Architecture-Oriented Package Organization

## Objective

Reorganize the current RULForge source tree after the
one-class-per-file refactoring.

The primary objective is to group auxiliary components
according to the architecture or functional subsystem
that owns and consumes them.

Actually implement the restructuring.

## 1. Inspect the current code

Inspect all Python files inside rulforge/.

For every auxiliary class, identify:

- Its computational responsibility.
- Its direct consumers.
- The architecture or subsystem that owns it.
- Whether it is shared between implementations.
- Whether it has an existing equivalent implementation.

Use actual imports, instantiations and forward calls
to determine ownership.

Do not classify components exclusively by filenames.

## 2. Architecture-specific packages

Organize complex architectures as self-contained
Python packages.

For example:

    encoders/
        convolutional/
            inception/
                __init__.py
                inception.py
                components/
                    inception_block.py
                    bottleneck.py

        graph/
            astgcnn/
                __init__.py
                astgcnn.py
                components/
                    spatial_attention.py
                    temporal_attention.py

These are illustrative examples.

Determine the actual structure from the current code.

When an architecture has multiple auxiliary classes,
create a dedicated package containing its main class
and its auxiliary implementations.

Simple architectures without auxiliary components
should remain individual Python files.

Do not create unnecessary directories.

## 3. Component ownership hierarchy

Apply the following ownership rules in order:

A. Architecture-specific component

If a component is exclusively used by one architecture,
place it inside that architecture's package.

B. Architecture-family component

If a component is shared by several architectures
within the same computational family, place it in
that family's components package.

For example:

    encoders/recurrent/components/
    encoders/convolutional/components/
    encoders/graph/components/

C. Architecture-category component

If a component is shared across different encoder
families, place it in:

    encoders/components/

Apply the same principle to:

    regressors/components/
    decoders/components/
    projector/components/

D. Cross-category component

Only when a component is genuinely shared between
encoders, regressors, decoders or projectors should
it reside in:

    architectures/components/

Use the narrowest functional ownership scope possible.

Do not centralize architecture-specific components
in a global components package.

## 4. Apply the principle throughout the library

Apply architecture-oriented organization to:

- Encoders.
- Regressors.
- Decoders.
- Projectors.
- Survival architectures.
- Complete models.
- Learning protocols.
- Training strategies.
- Inference strategies.
- Evaluation components.

For complex complete models, keep method-specific
auxiliary classes close to the model when they cannot
be reused by other methodologies.

Do not duplicate architectural implementations
inside model packages.

## 5. One class per file

Preserve the previous structural rule:

    One class per Python file.

Keep standalone functions associated with their
responsible classes whenever appropriate.

Use descriptive snake_case filenames.

Do not merge auxiliary classes into monolithic files.

Do not create artificial utility classes or
unnecessary wrappers.

## 6. Abstract interfaces

When related implementations genuinely share
a functional contract, reuse or introduce an
abstract base class in base.py.

Do not create an abstract class simply because
a new package has been introduced.

Prefer composition and shallow inheritance.

## 7. Shared component organization

Do not duplicate components to make architectures
appear self-contained.

A shared component must have one canonical
implementation at the lowest common ownership level.

Avoid dependencies between unrelated architecture
packages.

For example, an encoder should not import an auxiliary
component from another unrelated encoder's private
implementation package.

Promote genuinely shared components to their
appropriate common parent package.

Prevent circular dependencies.

## 8. Preserve unified projectors

Maintain the unified public projector package.

Preserve support for:

    projector="original"
    projector="dense"
    projector=["attention", "dense"]
    projector=CustomProjector(...)
    projector=None

Do not reintroduce an independent aggregator API.

Preserve external torch.nn.Module compatibility.

## 9. Preserve existing functionality

Do not modify:

- Mathematical formulations.
- Neural network topology.
- Training procedures.
- Hyperparameters.
- Prediction semantics.
- Representation contracts.
- Survival and censoring behaviour.

Preserve public class imports, model identifiers,
presets and checkpoint compatibility where possible.

Use minimal re-exports when required.

Do not introduce new dependencies.

## 10. Cleanup

Remove:

- Obsolete auxiliary modules.
- Empty directories.
- Redundant imports.
- Duplicate implementations.
- Unnecessary forwarding classes.
- Generic miscellaneous packages.

Keep global architectures/components/ as small
as possible.

Its contents must be justified by actual reuse
across architectural categories.

Do not reintroduce unpublished methods previously
removed from RULForge.

## 11. Lightweight validation

Use the existing k40 Conda environment.

Perform only:

- Syntax checks.
- Import checks.
- Public export checks.
- Registry resolution checks.
- Representative model construction.
- Minimal forward passes where necessary.
- One final Sphinx build.

Check historical serialization when affected.

Do not run full test suites, training benchmarks
or exhaustive numerical comparisons.

This is primarily a package organization task.

## 12. Documentation

Update affected Sphinx references and imports.

Preserve the existing public documentation structure.

Do not expose internal auxiliary components unless
they are intended for direct public use.

Regenerate MODEL_CATALOG.md if its generator exists.

## 13. Deliverable

Generate:

    reports/module_organization.md

Include:

- Final package hierarchy.
- Auxiliary components and their owners.
- Components shared within architecture families.
- Components shared across architectural categories.
- Relocated files.
- Removed redundant modules.
- Remaining global components and justification.
- File and package counts before and after.
- Basic validation results.

Actually implement the restructuring.

Prioritize functional ownership, locality,
maintainability and minimal code duplication.

Stop once the structural changes and lightweight
validation are complete.
