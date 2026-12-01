# RULForge: Split BayesRUL Implementations

## Objective

Locate bayesrul.py and reorganize all classes defined
within this module into independent Python files.

Organize implementations according to their functional
responsibility, not their upstream repository or
scientific publication.

Actually implement the changes.

## Requirements

1. Inspect every class and function in bayesrul.py.

2. Create one separate Python file for each class,
   using descriptive snake_case filenames.

   Examples, where applicable:
   - gaussian.py
   - deep_ensemble.py
   - mc_dropout.py
   - flipout.py
   - local_reparameterization.py
   - radial.py

3. Place each class in its corresponding existing
   functional module:

   - Encoders in architectures/encoders/.
   - Regressors in architectures/regressors/.
   - Decoders in architectures/decoders/.
   - Auxiliary neural layers in the appropriate
     architecture module.
   - Uncertainty estimation mechanisms in the existing
     uncertainty-related module.
   - Training procedures in trainers/.
   - Mathematical objectives in losses/.

4. Do not create a bayesrul/ subpackage.

5. Do not use upstream repository names as prefixes
   for architecture filenames.

6. Reuse existing shared utilities and mathematical
   functions. Do not duplicate helpers across files.

7. If a class is already functionally equivalent to
   another existing implementation, reuse the existing
   class instead of creating another duplicate.

8. Update all imports, registries, model builders,
   configurations, tests and public exports.

9. Remove the original bayesrul.py file after all
   consumers have been migrated.

   Preserve historical import and checkpoint resolution
   through the existing compatibility mechanisms when
   required.

10. Preserve all predefined BayesRUL methodologies,
    configuration identifiers and scientific references.

11. Update Sphinx autodoc references and architecture
    catalog entries.

## Constraints

This is a targeted structural refactoring.

Do not change:
- Mathematical formulations.
- Neural network topology.
- Parameter initialization.
- Hyperparameters.
- Training behaviour.
- Predictive distributions.
- State dictionary semantics.
- Public experiment behaviour.

Do not introduce dependencies, unnecessary wrappers
or additional abstraction layers.

Do not reorganize unrelated modules.

## Validation

- Verify all affected imports.
- Verify registry resolution.
- Verify affected predefined model construction.
- Execute existing targeted tests.
- Verify checkpoint compatibility.
- Build Sphinx with warnings treated as errors.

Do not execute full training benchmarks.

## Deliverable

Generate reports/bayesrul_split.md containing:

- Original classes and their new file locations.
- Removed duplicate implementations.
- Updated imports and registries.
- Compatibility and validation results.
- Remaining limitations.

Actually implement the changes and remove the original
monolithic module.
