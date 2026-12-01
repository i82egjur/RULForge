# RULForge v0.1 documentation simplification

The Sphinx landing page opens from the RULForge logo. The Lumina sidebar
has two expandable entries.

```text
Models
  Direct Regression
    Deterministic
    Probabilistic
  Pseudo-Labelling
  Survival
  Similarity
  Representation Learning
    Metric Learning
    Reconstruction
    Generative
Components
  Generic
    Encoders
    Projectors
    Regressors
    Decoders
    Layers
    Training
    Inference
    Losses
  Direct Regression
    Architectures
      Convolutional
      Recurrent
      Transformer
      Graph
    Variational
    Ensemble
    Losses
  Pseudo-Labelling
  Survival
  Similarity
  Representation Learning
    Fine-Tuning
    Metric Learning
    Reconstruction
    Generative
```

- **26 public models** from `rulforge.methods.__all__`. The probabilistic
  family includes RVE and the six conditional Gaussian recipes. Recurrent
  Flipout is covered on the `FlipoutRegression` page.
- **133 public components** from package exports, live registries and
  reusable extension points. This counts distinct RULForge API objects,
  including loss functions, policies and base contracts. The 19 complete
  networks are included in this count. The architecture inventory matches
  the source across 3 convolutional, 3 recurrent, 1 Transformer and 12 graph
  networks. PyTorch aliases link to their upstream API.

## Removed and consolidated

Removed 202 tracked legacy RST paths relative to the repository baseline.
This includes the former getting-started, guide, architectures, loss,
training, inference, evaluation, API and reference trees. The flat model list,
models-by-architecture view, methodology list and duplicate architecture
catalogues were replaced by compact family tables. Removed historical
standalone Bayesian regression pages and regenerated the HTML and search
index from an empty output directory.

Verified diagrams, equations, scientific descriptions and references were
moved into their canonical pages. Models includes input preparation, direct
construction, component injection and evaluation. Configurable loss
variants share their implementation page.

One generator reads live exports and registrations, writes the family
navigation and canonical entries, and prunes orphaned generated RST. Sphinx
autodoc reads live signatures. The HTML build prunes retired pages and source
copies on incremental builds and refreshes the sidebar when pages are
added or removed.

## Validation and build

- The clean Sphinx 8.2.3 build used the existing Lumina documentation
  environment. The build had zero warnings with warnings treated as errors.
  The environment imported `/home/regea/rul_lib-v0.1/rulforge/__init__.py`.
- Verified that the two sidebar roots are Models and Components, that each
  public object has a single canonical page, and that all 159 rendered
  signatures match the live API. Checked internal links and anchors across
  200 HTML pages.
- The search index contains 198 documentation pages. Checked that retired
  pages and legacy class names are absent and that active sources contain no
  obsolete public import paths.
- Sphinx parsed 299 math nodes, which were checked for nonempty, balanced
  expressions. Compiled all 160 Python examples and checked their direct
  calls against the live API. The DirectRegression demo, including component
  injection and evaluation, passed as a small CPU smoke test.

Build command from the checkout root:

```bash
/tmp/rulforge-lumina-env/bin/python -m sphinx -j 4 -b html -W --keep-going docs docs/_build/scientific-html
```

Build directory `/home/regea/rul_lib-v0.1/docs/_build/scientific-html`.
