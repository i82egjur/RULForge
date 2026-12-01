# RULForge: Documentation Synchronization

## Objective

Synchronize the entire documentation with the
current public API of RULForge.

Remove all references to models, architectures,
losses and methods that no longer exist.

Actually implement the changes.

## 1. Audit the current public API

Inspect the actual source code and public exports.

Identify all currently available:

- Models.
- Encoders.
- Projectors.
- Regressors.
- Decoders.
- Loss functions.
- Training strategies.
- Evaluation metrics.

The current source code is the only source of truth.

Do not use historical catalogs as the authoritative
inventory.

## 2. Remove obsolete documentation

Inspect all documentation sources, generated pages,
catalogs, navigation trees and cross-references.

Remove references to:

- Deleted models.
- Consolidated model variants.
- Removed architecture classes.
- Historical loss implementations.
- Legacy constructor signatures.
- Obsolete parameter aliases.
- Builders and factories.
- Deprecated import paths.
- Removed unpublished methodologies.

Delete documentation pages for components that no
longer exist.

Do not restore deleted implementations to satisfy
documentation references.

## 3. Synchronize current documentation

Update every documented component using its actual:

- Public class name.
- Import path.
- Constructor signature.
- Default parameters.
- Public methods.
- Architectural components.
- Scientific formulation.

Preserve the existing scientific explanations
when they remain accurate.

Update all affected examples to use direct class
instantiation.

Document consolidated variants within their
canonical implementation page.

## 4. Fix the documentation generator

Inspect the existing documentation generation logic.

Ensure that catalogs and API pages are generated
from the current public API.

Remove hardcoded historical inventories.

Ensure that regenerating documentation also removes
orphaned generated pages.

Do not delete manually maintained scientific content
that remains valid.

Maintain one canonical page per public component.

## 5. Validate coverage

Verify that:

- Every documented model actually exists.
- Every public model has a documentation page.
- Every documented import is valid.
- Every documented constructor signature is current.
- Every documented loss exists.
- All internal links resolve.
- No obsolete model appears in search or navigation.
- No deleted component remains in generated catalogs.

Regenerate MODEL_CATALOG.md if applicable.

## 6. Build and deploy

Use the existing k40 environment.

Do not upgrade dependencies.

Remove stale generated HTML and Sphinx caches.

Build the documentation from scratch using:

    python -m sphinx

Determine the actual documentation source and
output directories from the existing configuration.

Build once, correcting any avoidable warnings.

Serve the resulting documentation at:

    http://127.0.0.1:8765

Reuse the existing rulforge-docs tmux session or
restart it after successful compilation.

Verify the HTTP response.

## 7. Restrictions

This is exclusively a documentation maintenance task.

Do not modify scientific implementations.
Do not restore deprecated classes.
Do not introduce runtime dependencies.
Do not execute training benchmarks.

## 8. Final report

Generate:

    reports/docs_sync.md

Include:

- Obsolete pages removed.
- Obsolete references removed.
- Current public model inventory.
- Documentation coverage.
- Generator corrections.
- Build results.
- Remaining unresolved references.

Actually implement all corrections.

The documentation must remain synchronized with
the current source code after future regenerations.
