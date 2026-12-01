# RULForge: Class and Module Organization

## Objective

Review the entire current RULForge source tree and
reorganize it into cohesive, object-oriented packages.

Apply the following principles:

- One class per Python file.
- One package per coherent functional responsibility.
- Every function must have an explicit class owner.
- Abstract interfaces for genuinely related implementations.
- Composition over inheritance.
- Configuration over duplicated implementations.

Actually implement the restructuring.

## 1. Inventory

Inspect every Python file inside rulforge/.

Identify:

- Files containing multiple class definitions.
- Standalone functions outside classes.
- Functions without a clear functional owner.
- Classes sharing a common responsibility.
- Existing abstract base classes.
- Missing or inconsistent interfaces.
- Monolithic modules.
- Redundant implementations.
- Circular dependencies.
- Unnecessary wrappers and forwarding functions.

Use the current source code as the source of truth.

Complete the inventory before modifying the code.

Do not repeat previous refactoring work.

## 2. One class per file

Each concrete or abstract class must have its own
Python file.

Use descriptive snake_case filenames.

Examples:

    LSTMEncoder -> lstm.py
    GRUEncoder -> gru.py
    GaussianRegressor -> gaussian.py
    DeepEnsemble -> deep_ensemble.py

Use the functional package context to avoid redundant
filename prefixes.

Examples:

    encoders/recurrent/lstm.py
    regressors/probabilistic/gaussian.py
    projector/gaussian.py

Do not group unrelated classes into a single file.

Do not organize implementations by publication,
author or upstream repository.

## 3. Standalone function ownership

Review every standalone function defined outside
a class within the rulforge package.

Every function must have an explicit functional owner.

Determine which class is responsible for the operation
by inspecting its implementation and consumers.

Move functions into the corresponding existing class
whenever appropriate.

Use:

- Instance methods for operations depending on
  instance configuration or internal state.

- Static methods for operations belonging to a class
  but not depending on instance state.

- Class methods for alternative constructors or
  class-level behaviour.

- Abstract methods for operations that must be
  implemented by multiple related subclasses.

- Private methods for internal implementation details.

Examples:

    compute_gaussian_nll()
        -> GaussianNLL.forward()

    initialize_weights()
        -> Relevant architecture._initialize_weights()

    compute_survival()
        -> Relevant survival distribution or head

    aggregate_predictions()
        -> Relevant inference strategy

    validate_configuration()
        -> Responsible model or component class

    load_checkpoint()
        -> Existing checkpoint manager or model class

These examples are illustrative.

Inspect the actual responsibilities before moving
any function.

Do not leave implementation-specific functions
scattered across unrelated modules.

## 4. Shared functions

When multiple classes use the same operation:

1. Identify its natural functional owner.
2. Reuse the existing responsible class.
3. Consider a shared base class when the operation
   belongs to a genuine common contract.
4. Consider composition when inheritance would
   introduce unnecessary coupling.

Do not duplicate a function across multiple classes.

Do not introduce generic utility classes such as:

    Utils
    Helpers
    CommonFunctions
    MathUtils

Do not create a class for every individual function.

Pure mathematical primitives that are genuinely shared
across unrelated classes may remain module-level
functions only when assigning them to a class would
introduce artificial coupling.

Document and justify every such exception.

Apply the same exception policy to public functional
APIs and framework-required callbacks.

Preserve historical public functions through minimal
delegation or re-exports when necessary.

## 5. Packages and interfaces

When multiple classes share a common functional
responsibility, organize them into a cohesive package.

Introduce or reuse an abstract base class when
the implementations genuinely share a contract.

Example:

    projector/
        __init__.py
        base.py
        pipeline.py
        attention.py
        dense.py
        gaussian.py

The base.py file should contain the abstract
interface for that functional family.

Use abc.ABC and abstractmethod when appropriate.

Do not introduce artificial abstract classes
without a meaningful common contract.

Prefer shallow inheritance and composition.

## 6. Review functional interfaces

Inspect the existing interfaces for:

- BaseEncoder.
- BaseProjector.
- BaseRegressor.
- BaseDecoder.
- BaseRULModel.
- BaseLoss.
- Learning protocols.
- Training strategies.
- Inference strategies.
- Survival distributions.
- Evaluation metrics.
- Data transformations.

Reuse existing interfaces wherever possible.

Only introduce missing interfaces where they provide
genuine polymorphism, shared behaviour or compatibility
validation.

For configurable mathematical objectives, consider a
common loss interface when consistent with the current
implementation.

Do not force least-squares estimators or other
non-gradient methods into incompatible interfaces.

Do not replace simple mathematical operations with
unnecessary stateful objects.

## 7. Projector organization

Preserve the unified projector design.

Aggregation, pooling, representation selection
and latent transformations belong to the same
public projector package.

Each concrete transformation must have its own file.

Preserve support for:

    projector="original"
    projector="dense"
    projector=CustomProjector(...)
    projector=["attention", "dense"]
    projector=["mean_pooling", CustomProjector(...)]
    projector=None

Preserve the ordering of composed operations.

The abstract BaseProjector interface may be used
by native RULForge implementations.

External torch.nn.Module instances must remain
supported without requiring inheritance from
BaseProjector.

Do not reintroduce aggregator as an independent
public abstraction.

## 8. Consolidation

Before splitting classes into separate files,
inspect whether they are genuinely distinct.

If two classes differ only in hyperparameters,
reuse a single configurable implementation.

Examples:

- Ordinary and bidirectional GRU.
- Ordinary and bidirectional LSTM.
- MLP variants with different hidden dimensions.
- Projection heads with different output dimensions.
- Equivalent loss classes with configurable weights.

Consolidate only when computations are equivalent.

Do not preserve redundant implementations merely
to satisfy the one-class-per-file rule.

Do not generate unnecessary wrapper classes.

## 9. Package responsibilities

Apply the organization consistently across:

- core/
- architectures/
- models/
- learning/
- losses/
- training/
- inference/
- evaluation/
- data/

Include any additional functional packages present
in the current source tree.

Keep __init__.py files focused on public exports.

Keep registry files focused on registration and
component resolution.

Move implementation-specific functions into their
responsible classes.

Avoid generic files such as:

- common.py
- misc.py
- helpers.py
- utils.py

when a more descriptive functional location exists.

Do not create empty packages or excessive nesting.

## 10. Public API

Preserve ordinary class imports and constructors.

Example:

    from rulforge.architectures.encoders import LSTMEncoder
    from rulforge.architectures.projector import DenseProjection
    from rulforge.models import LSTM

    model = LSTM(...)
    model.fit(...)
    model.predict(...)

Use actual current class names.

Preserve existing public import paths through
minimal re-exports where necessary.

Do not duplicate implementation classes for
backward compatibility.

Do not reintroduce builders or experiment factories
into the public API.

## 11. Scientific and functional preservation

Do not modify:

- Mathematical formulations.
- Neural network topology.
- Default hyperparameters.
- Training procedures.
- Prediction semantics.
- Representation contracts.
- Censoring semantics.
- Uncertainty estimation.

Preserve existing predefined methods.

Preserve scientific references and licensing notices.

Do not reintroduce removed unpublished methods.

Preserve checkpoint compatibility using existing
mechanisms where possible.

## 12. Remove unnecessary code

After reorganizing each package, remove:

- Superseded classes.
- Redundant standalone functions.
- Unnecessary wrappers.
- Unused imports.
- Duplicated mathematical operations.
- Obsolete modules.
- Dead code.

Do not retain two implementations of an operation
merely to preserve historical import paths.

Measure actual code reduction.

Do not increase complexity merely to satisfy
an organizational rule.

## 13. Lightweight validation

Keep validation minimal and proportional.

Perform:

- Python syntax and import checks.
- Public export checks.
- Registry resolution checks.
- Representative model construction on CPU.
- Small forward-pass checks for consolidated classes.
- Targeted checks for functions moved into classes.
- Sphinx build.

Use the existing k40 Conda environment.

Do not upgrade dependencies.

For pure file relocations, import checks are sufficient
unless serialization or checkpoint paths are affected.

Use numerical checks only where computational
implementations have actually changed.

Do not run:

- Full test suites.
- Training benchmarks.
- Hyperparameter optimization.
- Extensive numerical regression tests.
- Repeated documentation builds.

## 14. Structural verification

Use Python AST inspection to verify the final
organization of the source tree.

Report:

- Files containing more than one class.
- Remaining standalone functions.
- Functional owner of relocated functions.
- Abstract interfaces and concrete implementations.
- Remaining structural exceptions and justification.

Do not create a permanent linting framework
unless one already exists.

The verification must inspect actual class and
function definitions rather than textual matches.

## 15. Documentation

Update Sphinx references and public imports.

Preserve the functional documentation organization
and expandable sections.

Regenerate MODEL_CATALOG.md using the existing
generator if available.

Do not create a documentation page for every internal
file or private method merely because it exists.

## 16. Deliverable

Generate a concise report:

    reports/class_organization.md

Include:

- Files containing multiple classes before and after.
- Standalone function counts before and after.
- Classes relocated.
- Functions relocated and their class owners.
- Packages introduced or reorganized.
- Abstract interfaces introduced or reused.
- Redundant classes and functions consolidated.
- Python lines of code before and after.
- Public import compatibility.
- Basic validation results.
- Final package structure.
- Remaining exceptions and their justification.

Actually implement the restructuring.

Prioritize simplicity, cohesion and maintainability.

Avoid unnecessary abstraction and token consumption.

Stop once the structural requirements and targeted
validation checks are satisfied.
