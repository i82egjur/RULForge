# RULForge v0.1 contextual documentation

## Final hierarchy

- [Getting Started](../docs/getting-started/index.rst) contains Installation, Quickstart, Notebooks and Usage Examples.
- [Models](../docs/models/index.rst) contains five methodological families.
  - **Direct Regression** contains Deterministic, Probabilistic, Available Architectures and Specific Components. Deterministic contains `DirectRegression`. Probabilistic contains Deep Ensemble, Heteroscedastic, MC Dropout, Flipout, Local Reparameterization, Radial Variational and RVE. Available Architectures lists 19 networks across Convolutional, Recurrent, Transformer and Graph.
  - **Pseudo-Labelling** contains `StatisticalPseudoLabels` and its teacher–student network.
  - **Survival** contains `CoxPH`, `DeepHit`, `DiscreteWeibullRUL`, `WeibullRUL` and shared Specific Components.
  - **Similarity** contains `Similarity`, its autoencoders, health-indicator components, objective and trajectory matcher.
  - **Representation Learning** contains Metric Learning (`CBHRL`, `KIDM`, `KoopmanVAE`, `Siamese`, `SSL`, `USL`), Reconstruction (`AE`), Generative (`CVAE`, `RBM`, `RVAE`, `SAMSVAE`, `SRGAN`) and shared Fine-Tuning.
- [Components](../docs/components/index.rst) opens directly onto Encoders, Projectors, Regressors, Decoders, Layers, Losses, Training and Inference.

The homepage links point to the revised tree. Lumina still opens the three main sections by default.

## Generic component classifications

| Category | Subtypes and responsibilities |
| --- | --- |
| Encoders | Convolutional, Recurrent, Attention and Transformer, Probabilistic, Hybrid. The base encoder contract sits at the category root. |
| Projectors | Pooling, Attention, Selection, Projection. The pipeline and base contract sit at the category root. |
| Regressors | Deterministic and Probabilistic. The latter covers Gaussian outputs and affine Gaussian moment propagation. |
| Decoders | Convolutional, Recurrent, Attention, Dense. |
| Layers | Network Contracts and Convolution and Attention. |
| Losses | Regression, Probabilistic, Regularization. |
| Training | Optimizer, scheduler and gradient-update policy via `Standard`. Validation-based stopping via `RollingValidationStop`. |
| Inference | Execution mode for MC dropout. Distribution summaries for Gaussian moments and prediction intervals. |

The dense variational and energy-based encoders that have pages in this checkout are documented with CVAE and RBM, respectively.

## Relocated method-specific documentation

| Family | Canonical placement |
| --- | --- |
| Direct Regression | Complete architectures live under their four architecture families. Graph smoothness and pooling KL sit under LOGO and HAGCN. Shared conditional Gaussian and weight-posterior components sit in Specific Components. Ensemble aggregation, recurrent Flipout and masked RVE components sit under their owning methods. |
| Pseudo-Labelling | The configurable teacher and student network sits under StatisticalPseudoLabels. |
| Survival | The residual distribution, survival heads, discrete likelihood and Weibull likelihood sit together under Specific Components. Cox likelihood sits under CoxPH. The continuous and discrete Weibull methods link to the same likelihood page. |
| Similarity | Both autoencoder selections, masked encoder and decoder, health extraction, reconstruction objective and trajectory matching sit under Similarity. |
| Representation Learning | Conditioned dynamics and affine latent readout sit under KIDM. The Koopman operator and consistency objective sit under KoopmanVAE. SupCR and its readout schedule sit under CBHRL. Other objectives sit with Siamese, USL, CVAE, RBM, SAMSVAE or SRGAN. The paired CNN pretrainer sits under AE. Shared parameter-selection and transfer policies sit under Fine-Tuning. The temporal displacement objective and diffusion readout sit in Metric Learning’s Specific Components as standalone extensions. |

CVAE hosts the canonical variational MSE page. RVE links to the same objective. Each estimator has an **Available Components** section that describes defaults, registered alternatives, user-supplied contracts and required method-specific parts where applicable.

## Public coverage and validation

- All **159 canonical API objects** from the previous documentation inventory are present. This includes all 26 public estimators and 133 component objects. Of those components, 55 appear in Components and 78 appear in Models, including the 19 complete architectures.
- The generator uses the checkout’s method exports, component catalogue and complete architecture registry for inventory. An explicit placement map controls the documentation hierarchy. Autodoc extracts live signatures. The generator removes obsolete generated RST pages and Sphinx prunes corresponding HTML and source copies.
- The required build passed with **zero Sphinx warnings**.

  ```bash
  /tmp/rulforge-lumina-env/bin/python -m sphinx \
      -j 4 -b html -W --keep-going \
      docs docs/_build/scientific-html
  ```

- Catalogue validation confirmed 214 searchable documents, one primary API entry per object and signatures matching the checkout. Each of the 124 scientific fragments is included once. The HTML validator checked 216 pages and their local links and fragments, including the notebook download and usage examples. The generated sidebar contains all three main branches and loads the expansion hook. Sidebar verification used the generated HTML and initialization code.
- The DirectRegression example passed with a named architecture, an initialized architecture object and separately supplied components. Its evaluation call passed. Targeted construction checks covered additional registered and custom selections, including conditional Gaussian backbones and survival heads. The library imported from `/home/regea/rul_lib-v0.1/rulforge/__init__.py`.

## Remaining compatibility limitations

- Name-based complete architecture selection applies a point-regression preset. An initialized non-graph object follows the standard point path and must map time-major windows to scalar predictions. Registered graph objects use graph preparation and must already match the effective geometry. Several graph presets expect 50-step windows, and STFA’s default prior follows a particular 14-sensor order.
- Conditional Gaussian methods take component backbones and Gaussian heads. The default Inception backbone expects 18 effective sensor inputs. The convolutional posterior paths require zero dropout and compatible trainable affine operations. Recurrent Flipout instead requires sampled recurrent state and KL-aware components. Deep ensembles require independently constructed members.
- Constructor compatibility depends on representation kind, width, layout and objective operands. Generic registry entries are available to a method only where its builder accepts those contracts. Survival heads must match their formulation’s output width, teacher and student parameters must be independent, and Similarity components must preserve masks and aligned reconstruction.
