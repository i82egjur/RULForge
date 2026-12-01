# RULForge v0.1: Direct Regression Architecture Taxonomy

## Objective

Reorganize the existing direct regression architectures
according to their principal architectural mechanism.

Apply the same taxonomy to the source code, catalogue
and scientific documentation.

Actually implement the changes.

Work exclusively in:

    /home/regea/rul_lib-v0.1

Do not modify the original rul_lib repository.

## 1. Target taxonomy

Organize the complete direct regression architectures
under:

    rulforge/components/direct_regression/architectures/

Use the following four families:

### Convolutional-based

    convolutional/
        cnn.py
        inception_time.py
        mvcnn.py

Architectures:
- CNN
- InceptionTime
- MVCNN

### Recurrent-based

    recurrent/
        lstm.py
        attention_lstm.py
        cnlstm.py

Architectures:
- LSTM
- AttentionLSTM
- CNLSTM

### Transformer-based

    transformer/
        gcu_transformer.py

Architectures:
- GCUTransformer

### Graph-based

    graph/
        astgcnn.py
        dvgtformer.py
        fcstgnn.py
        grucm.py
        hagcn.py
        hier_corr_pool.py
        logo.py
        rgcnu.py
        stagnn.py
        stfa.py
        stgnn.py
        st_conv.py

Architectures:
- ASTGCNN
- DVGTformer
- FCSTGNN
- GRUCM
- HAGCN
- HierCorrPool
- LOGO
- RGCNU
- STAGNN
- STFA
- STGNN
- STConv

Expected inventory: 19 complete architectures.

Verify this inventory against the current source.
If additional architectures exist, classify them
according to their actual implementation.

## 2. Classification principles

Assign each complete architecture to exactly one
primary architectural family.

Classify CNLSTM as recurrent-based.

Classify AttentionLSTM as recurrent-based.

Classify DVGTformer, GRUCM and STFA as graph-based.

Describe their hybrid characteristics in the
documentation without duplicating implementations.

Do not create a separate hybrid architecture category.

Distinguish complete direct regression architectures
from generic encoders, projectors and regressors.

Do not duplicate generic components inside
complete architectures.

## 3. Physical code organization

Inspect the existing implementations before moving
files.

Move actual production implementations into their
corresponding architectural family.

Do not create facade modules that continue importing
implementations from obsolete directories.

Maintain one class per Python file.

Organize auxiliary components according to their
actual scope of reuse:

- Architecture-specific components belong beside
  their architecture.

- Components shared within an architectural family
  belong to that family's components/ directory.

- Components shared across direct regression families
  belong to the nearest common package.

- Transversal neural components belong to
  components/generic/.

Create auxiliary packages only when justified.

Remove superseded files and empty packages.

Do not duplicate implementations.

## 4. Preserve direct regression API

Preserve the current direct class construction API.

For example, where supported:

    from rulforge.methods.direct_regression import DirectRegression
    from rulforge.components.direct_regression.architectures.recurrent import LSTM

    model = DirectRegression(model=LSTM(...))

Also preserve named architecture selection:

    model = DirectRegression(model="lstm")

These examples are conceptual.

Use the actual current constructor signatures
and supported architecture names.

Preserve:

- Direct component injection.
- Named architecture selection.
- Original architectural defaults.
- Input preparation.
- Output semantics.
- Architecture-specific training objectives.
- Probabilistic regression compatibility.

Do not introduce builders, factories or new registries.

Reuse the existing component resolution mechanism.

Do not retain obsolete import paths solely for
historical compatibility.

## 5. Update all consumers

Update:

- Internal imports.
- Public exports.
- Architecture catalogue.
- Component registration.
- Configuration files.
- Method constructors.
- Existing tests.
- Examples.
- Benchmark scripts.
- Documentation generators.

Ensure that the same architecture is not registered
multiple times under different architectural families.

Do not alter existing scientific presets.

## 6. Documentation

Update the Direct Regression architecture catalogue.

Replace the current flat list with four sections:

    Convolutional-based architectures
    Recurrent-based architectures
    Transformer-based architectures
    Graph-based architectures

Each section must contain a compact table:

    Architecture | Methodological description | Documentation

Preserve existing individual architecture pages
and their scientific descriptions.

Each architecture must have exactly one canonical
documentation page.

Update the navigation sidebar to reflect the four
architectural families.

Preserve existing documentation URLs where practical.

Automatically generate the taxonomy from the current
source or existing catalogue metadata.

Do not maintain duplicate handwritten inventories.

Update:

    CODE_STRUCTURE.md
    MODEL_CATALOG.md
    README.md
    docs/

Distinguish direct regression architectures from
probabilistic regression methodologies.

Do not classify MC Dropout, Deep Ensembles or
heteroscedastic regression as architectural families.

## 7. Lightweight validation

Use the existing environment:

    Conda: k40
    Python: 3.7.12
    PyTorch: 1.0.1

Verify that rulforge is imported from rul_lib-v0.1.

Do not install or upgrade dependencies.

Perform:

- Import checks for all architectures.
- Direct class construction.
- Named architecture resolution.
- Verification of unchanged constructor defaults.
- Representative forward passes for each family.
- Catalogue coverage checks.
- Internal documentation link checks.

Pay particular attention to LOGO and HAGCN because
their training procedures may contain additional
architecture-specific requirements.

Do not repeat full training benchmarks.
Do not execute the entire test suite.
Do not perform a new baseline audit.

This is primarily a structural refactoring.

## 8. Documentation build

Compile the updated documentation using:

    python -m sphinx

Identify the actual Sphinx source and output paths.

The previous scientific HTML output was:

    docs/_build/scientific-html

Use an existing compatible documentation environment
if Sphinx is unavailable in k40.

Remove stale generated documentation where necessary.

Missing Sphinx must not block source-code changes.

Do not manage tmux or HTTP listeners from inside
the Codex sandbox.

## 9. Deliverable

Generate:

    reports/direct_regression_taxonomy.md

Include:

- Final architecture inventory.
- Architecture counts per family.
- Original and final source locations.
- Removed duplicate implementations.
- Updated import paths.
- Final directory tree.
- Validation results.
- Documentation build status.
- Remaining limitations.

Do not commit inside the Codex sandbox.

Do not allow Git metadata permissions to block
implementation.

Actually implement the reorganization.

Prioritize simplicity, scientific consistency
and minimal code duplication.
