# RULForge: Split CeRULEo Implementations

## Objective

Locate ceruleo.py and reorganize all classes defined
within this module into independent Python files.

Follow the same organizational criteria applied to
the previous bayesrul.py refactoring.

Organize implementations according to their functional
responsibility, not their upstream repository.

Actually implement the changes.

## Requirements

1. Inspect every class and function in ceruleo.py.

2. Create one independent Python file per class,
   using descriptive snake_case filenames.

3. Place each implementation in the corresponding
   existing functional module:

   - Encoders in architectures/encoders/.
   - Regressors in architectures/regressors/.
   - Decoders in architectures/decoders/.
   - Auxiliary neural blocks in their appropriate modules.
   - Training procedures in trainers/.
   - Mathematical objectives in losses/.

4. Use architecture-based names instead of
   publication-specific or repository-specific names.

5. Do not create a ceruleo/ subpackage.

6. Inspect existing architectural implementations
   before creating new files.

   Reuse existing classes when functionally equivalent.
   Do not duplicate LSTM, CNN, MLP, Inception,
   attention or projection implementations.

7. Express differences through existing configurable
   parameters whenever computationally equivalent.

8. Extract shared helper functions without duplicating
   their implementations across files.

9. Preserve specialized architectural behaviour,
   including recurrent dropout, convolutional padding,
   multiscale operations and multitask outputs.

10. Update all affected:

    - Imports.
    - Architecture registries.
    - Model builders.
    - Predefined configurations.
    - Public exports.
    - Tests.
    - Sphinx documentation.

11. Remove the original ceruleo.py module after migrating
    all consumers.

    Preserve historical checkpoint and import resolution
    through existing compatibility mechanisms if required.

12. Preserve all eight predefined CeRULEo methodologies:

    - CNLSTM.
    - InceptionTime.
    - MSWRLRCN.
    - MVCNN.
    - MultiScaleConvolutional.
    - MultiTaskRUL.
    - XCM.
    - XiangQiangJianQiao.

13. Preserve the original MIT license, copyright notices,
    scientific references and implementation attribution.

## Constraints

This is a targeted structural refactoring.

Do not change:

- Neural network topology.
- Mathematical formulations.
- Parameter initialization.
- Default hyperparameters.
- Training behaviour.
- Tensor transformations.
- Prediction semantics.
- State dictionary compatibility.
- Public experiment interfaces.

Do not introduce new dependencies, unnecessary wrappers
or additional abstraction layers.

Do not reorganize unrelated modules.

## Validation

- Verify all affected imports.
- Verify registry resolution.
- Verify predefined model instantiation.
- Compare parameter counts and forward outputs.
- Verify historical checkpoint compatibility.
- Execute existing targeted regression tests.
- Build Sphinx with warnings treated as errors.

Do not execute full training benchmarks.

## Deliverable

Generate reports/ceruleo_split.md containing:

- Original classes and their new file locations.
- Reused existing architectures.
- Removed redundant implementations.
- Updated imports and registries.
- Preserved model configurations.
- Validation results.
- Remaining limitations.

Actually implement the changes and remove the original
monolithic module.

Prioritize readability, scientific fidelity and consistency
with the previous BayesRUL refactoring.
