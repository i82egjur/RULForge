# RULForge: CVAE Removal and RVE Renaming

## Objective

Perform two targeted changes:

- Remove cvae_corrected.
- Rename rvae_nahuel to rve.

Actually implement the changes. Keep the task simple
and avoid excessive analysis, testing or documentation.

## 1. Remove CVAE Corrected

- Remove cvae_corrected from the public model catalog.
- Remove its predefined configuration.
- Remove exclusive implementations that are no longer used.
- Remove obsolete imports, exports and registry entries.
- Remove references from Sphinx documentation and examples.

Preserve the canonical cvae implementation, including
the corrections already incorporated into it.

Do not remove shared components used by other methods.
Do not modify the current CVAE behaviour.

## 2. Rename RVAE Nahuel to RVE

Rename rvae_nahuel to rve throughout the library.

Update all applicable:

- Python classes and filenames.
- Configuration files.
- Registry identifiers.
- Model builders.
- Public exports and imports.
- Documentation and examples.
- Existing tests.
- Benchmark scripts.
- Model catalogs.

Use RVE as the public display name and rve as the
canonical identifier.

Preserve the original scientific references.

Do not invent an expansion of the RVE acronym.

Do not modify the architecture, losses, hyperparameters,
training procedures or predictive behaviour.

## 3. Backward compatibility

Preserve historical identifiers only through existing
compatibility mechanisms where necessary.

Do not expose cvae_corrected or rvae_nahuel in the
public model catalog.

Do not introduce new compatibility layers.

Do not modify historical checkpoints or experimental
results.

## 4. Documentation

Update the relevant sections of:

- Sphinx documentation.
- MODEL_CATALOG.md.
- README.md.
- Public model tables.
- Usage examples.

Ensure RVE appears alongside RVAE as an independent
predefined method.

## 5. Lightweight validation

This is a simple removal and renaming task.

Only perform the following checks:

- Verify that imports resolve correctly.
- Verify that cvae_corrected is absent from the public catalog.
- Verify that rvae_nahuel is absent from the public catalog.
- Verify that rve is correctly registered.
- Instantiate CVAE, RVAE and RVE on CPU.
- Verify that Sphinx builds successfully.

Do not:

- Run the complete test suite.
- Create new regression tests.
- Run training experiments.
- Compare gradients or optimizer updates.
- Perform extensive checkpoint validation.
- Generate additional validation artifacts.
- Conduct additional scientific research.
- Refactor unrelated components.

If a check fails, fix the relevant issue without
expanding the scope of the task.

## 6. Deliverable

Generate a short report at:

reports/vae_cleanup.md

Include only:

- Removed and renamed files.
- Updated identifiers.
- Basic validation results.
- Any remaining issues.

Prioritize simplicity, speed and minimal token usage.

Actually implement the requested changes.
Stop once the lightweight validation passes.
