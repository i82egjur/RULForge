# RULForge documentation navigation

## Sidebar

- **Getting Started**
  - Installation
  - Quickstart
  - Notebooks
  - Usage Examples
- **Models**
  - Direct Regression
  - Pseudo-Labelling
  - Survival
  - Similarity
  - Representation Learning
- **Components**
  - Encoders
  - Projectors
  - Regressors
  - Decoders
  - Layers
  - Losses
  - Training
  - Inference

Lumina renders two levels in both sidebars and opens the three top-level sections on load through the existing sidebar script. Hidden Sphinx toctrees retain the relationships used for breadcrumbs, indexing, and page navigation. Component categories are direct links. Their right-hand tables of contents link to the classifications within each catalogue.

## Component classifications

| Catalogue | Generic subtypes | Method-specific families and subgroups | Generic | Method-specific |
| --- | --- | --- | ---: | ---: |
| [Encoders](../docs/components/encoders/index.rst) | Convolutional, recurrent, attention and Transformer, probabilistic, hybrid, interfaces | Direct Regression, Similarity, Representation Learning (Generative) | 12 | 7 |
| [Projectors](../docs/components/projectors/index.rst) | Pooling, selection, attention, projection, composition, interfaces | Representation Learning (Metric Learning) | 12 | 2 |
| [Regressors](../docs/components/regressors/index.rst) | Deterministic, probabilistic, interfaces | Direct Regression, Survival, Representation Learning (Metric Learning, Generative) | 8 | 7 |
| [Decoders](../docs/components/decoders/index.rst) | Convolutional, recurrent, dense, interfaces | Direct Regression, Similarity, Representation Learning (Metric Learning, Generative) | 5 | 4 |
| [Layers](../docs/components/layers/index.rst) | Convolutional, attention, network contracts | Direct Regression, Pseudo-Labelling, Similarity, Representation Learning (Metric Learning, Reconstruction, Generative) | 5 | 13 |
| [Losses](../docs/components/losses/index.rst) | Regression, probabilistic, classification, regularization, interfaces | Direct Regression, Survival, Similarity, Representation Learning (Metric Learning, Generative) | 9 | 17 |
| [Training](../docs/components/training/index.rst) | Optimization, parameter selection, stopping | Representation Learning (Metric Learning, Generative) | 6 | 3 |
| [Inference](../docs/components/inference/index.rst) | Prediction modes, distribution summaries | Direct Regression, Survival, Similarity | 3 | 4 |

There are **59 generic and 57 method-specific components** across **116 canonical component pages**. The catalogues contain 117 entries because `GaussianNet` serves both as a regressor and as a decoder. Both entries link to the same API page. The shared parameter-selection policies are generic. The contrastive and Koopman projectors are method-specific because of the objectives they serve. Pseudo-Labelling and Survival use shared encoders, so the Encoders catalogue has no separate method-specific headings for those families.

## Model pages and canonical coverage

- The five family pages link to **26 public methods** and their associated components. Individual method pages link to canonical APIs for the cited alternatives and registered defaults. Their scientific notes document the applicable input, output, loss, and training contracts.
- [DirectRegression](../docs/models/direct_regression/deterministic/DirectRegression.rst) lists **19 complete architectures** from the live registry. The catalogue contains 3 convolutional, 3 recurrent, 1 Transformer, and 12 graph architectures. Each entry has a registered identifier and a link to its architecture page. The selection example covers a registered name and an initialized model object. The probabilistic estimators have their own backbone, head, objective, and inference notes.
- Sphinx built **161 canonical API pages** across components, estimators, and architectures. The existing individual URLs were preserved, and 29 obsolete index pages were removed. The registered PyTorch projector `Linear` and binary-logit loss `BCEWithLogitsLoss` have their own canonical pages. Existing scientific fragments, equations, diagrams, references, and autodoc signatures remain in use.

## Build and verification

```bash
/tmp/rulforge-lumina-env/bin/python -m sphinx \
    -j 4 -b html -W --keep-going \
    docs docs/_build/scientific-html
```

- Sphinx 8.2.3 and Lumina 2.19.1 completed the strict build with zero warnings. RULForge imported from `/home/regea/rul_lib-v0.1/rulforge/__init__.py`.
- The HTML validator checked **189 pages** for desktop and mobile sidebar structure and local links, including fragments and the published notebook download. The notebook download matched the source file byte for byte.
- The catalogue validator checked **187 searchable documents**, canonical targets in the Sphinx search index and object inventory, catalogue links, right-hand contents, breadcrumbs, live signatures, **330 math nodes**, and syntax for **160 Python examples**. The two DirectRegression selection forms were instantiated on CPU without fitting.

## Remaining limitations

- Validation covered the generated HTML, search data, and notebook download. Browser interactions remain unverified.
- Component entries cover public implementations and registered selections. Training protocol metadata and evaluation metrics retain their existing treatment in the method and evaluation documentation.
- Contextual links combine configured selections with the compatibility notes in the scientific pages. Custom PyTorch compositions depend on the input, output, and shape contracts documented for each method.
