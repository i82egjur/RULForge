# RULForge v0.1 training and inference refactoring

## Package structure

The refactoring was implemented in `/home/regea/rul_lib-v0.1`. The original checkout was untouched. No commit was created.

**Before**

```text
rulforge/
├── methods/
├── components/
├── core/
├── training/
│   └── strategies/optimization/
├── inference/
│   └── prediction/
├── data/
├── configs/
├── evaluation/
└── catalog.py
```

**After**

```text
rulforge/
├── methods/
│   ├── direct_regression/
│   ├── pseudo_label/
│   ├── representation_learning/
│   ├── similarity/
│   └── survival/
├── components/
│   ├── generic/
│   │   ├── training/
│   │   └── inference/
│   ├── direct_regression/
│   ├── pseudo_label/
│   ├── representation_learning/
│   │   ├── fine_tuning/
│   │   ├── generative/
│   │   ├── metric_learning/
│   │   └── reconstruction/
│   ├── similarity/
│   └── survival/
├── core/
│   ├── training/
│   └── inference/
├── data/
├── configs/
├── evaluation/
└── catalog.py
```

Both former top-level packages are gone. Library, benchmark, script, test and documentation consumers use the canonical paths. The detailed implementation tree is in [CODE_STRUCTURE.md](../../CODE_STRUCTURE.md).

## Training

- `core.training` owns the shared epoch and batch runner, gradient updates, validation reduction, seed handling, best-checkpoint selection and atomic checkpoint writes and restores. `core.device` handles device selection and nested batch transfer.
- `components.generic.training` contains `Standard` and the rolling validation policy. `Standard` configures native PyTorch optimizers and schedulers, with optional clipping and singleton filtering. `DirectRegression(optimization=...)` accepts a compatible policy. Existing presets use their original configurations.
- `components.representation_learning.fine_tuning` contains `Joint`, `Frozen`, `Progressive` and the readout selections used by the contrastive recipe and the external temporal benchmark. `AE`, `CVAE`, `CBHRL`, `RBM` and `SSL` accept a downstream fine-tuning callable. CVAE retains its frozen labelled branch by default. CBHRL retains head-only optimization when its schedule enables encoder gradients. The paired CNN methods retain their joint defaults.
- Contrastive and Siamese pair samplers moved into metric learning components. The shared CNN pair sampler sits under representation learning because reconstruction, contrastive and energy-based methods consume it. SRGAN censoring batches and its discriminator and generator optimizer setup live in adversarial components. The alternating objectives and update order remain with SRGAN.
- The methods own their objectives, stage order and state transfer. Recurrent Flipout and RVE now declare their supervised objectives directly. The ensemble method owns its member seeds, stages and CPU release. Survival estimators supply their likelihoods to a common survival recipe that preserves gradient-bearing cohort evaluation, marginal mini-batches and the recorded history. Fitted time support, censoring survival and the Breslow baseline are survival components.

## Inference

- `core.inference` executes batches under no-grad, collects their forecast columns and manages evaluation modes. The production methods supply the prediction procedure directly.
- `components.generic.inference` contains the reusable dropout context, Gaussian moments, empirical distribution assembly and central interval calculations. Conditional Gaussian prediction preserves the variance convention and optional predictive draws. Ensemble and posterior weight mixtures, latent sample distributions, and terminal sequential Gaussians retain their own output contracts.
- Similarity retains its reference matching procedure. KIDM still fits the affine latent readout on reference observations. Survival still exposes residual distributions with the fitted censoring and time support. Method-specific prediction and data handling stay with those methods and their components.

## Moved, consolidated and removed

| Original code | Outcome |
| --- | --- |
| `training/base.py` | Split into internal experiment binding in `methods/_experiment.py` and generic epoch, update, seed and checkpoint execution in `core/training/`. The implicit encoder-plus-regressor constructor was removed. |
| `training/stage.py`, `training/checkpoint.py` | Moved and simplified in `core/training/`. |
| `training/_assembly.py` | Moved to `methods/` and removed the prediction and fine-tuning registry lookups. |
| `training/supervised.py`, `training/validation.py` | Split shared reduction into core and point scoring and supervised stage composition into methods. Removed the duplicate point-only trainer plan and the static `PointValidation` wrapper. |
| `training/survival.py` | Moved cohort training and per-method objectives to survival methods. Shared batch and gradient execution moved to core. Fitted distribution operations moved to survival components. Removed inactive trainer branches for unregistered survival formulations. Their separately used loss and distribution primitives remain available. |
| `training/strategies/optimization/` | Moved `Standard` and `Alternating` to their component families. Removed `Coordinated` and the unused alternating `update` entry. The existing external temporal benchmark still uses `OptimizerSequence` to step its two native optimizers in order after one backward pass. |
| `inference/prediction/` | Removed `PredictionRunner` and `PredictionLoader`. Migrated reusable batch collection to core and forecast logic to methods and components. Benchmark name adaptation runs in the existing benchmark tools. |
| `inference/modes.py`, `inference/distributions.py` | Moved the underlying functions and removed the static `InferenceMode` and `PredictiveDistribution` wrappers. |
| Former package initializers and fine-tuning registry | Deleted the obsolete package exports and the string-to-fine-tuning class registry. Removed the stateless `DevicePolicy` wrapper and unused method-specific re-exports from generic packages. |

`Stage` remains the internal data contract for an objective, its optimizer policy and validation callbacks. The private experiment object binds data and scientific state for estimators and active benchmark workflows. The checkpoints retain model weights, trainability flags, history and method state. The saved format does not include optimizer state.

### Source size

Counts cover Python files under `rulforge/`. Physical lines include docstrings. The nonblank count excludes blank lines and lines containing only a comment.

| Measure | Before | After | Change |
| --- | ---: | ---: | ---: |
| Python files | 419 | 424 | +5 |
| Packages | 108 | 107 | −1 |
| Classes | 276 | 268 | −8 |
| Physical lines | 28,554 | 28,229 | −325 |
| Nonblank, non-comment lines | 24,205 | 23,834 | −371 |

The former training and inference packages contained 20 Python files and 1,950 physical lines. Their surviving logic contributes to the final counts under core, components, methods and the benchmark tools. The package-wide difference measures the net reduction after migrations, consolidation and new strategy wiring.

## Validation

Checks ran sequentially in `k40` on CPU with Python 3.7.12 and PyTorch 1.0.1. The imported module was `/home/regea/rul_lib-v0.1/rulforge/__init__.py`. Both former package names failed module discovery. The source check confirmed that core imports no components or methods and that generic components have no direct imports from method-specific families.

- **32 targeted tests passed.** They covered direct construction and component injection, supervised fitting, representation pretraining, parameter freezing, validation reductions, checkpoint selection and restoration, ensemble independence, probabilistic outputs, intervals and survival prediction. The benchmark-only modular Gaussian path failed in the first run after the supervised split. It passed after restoring its objective and forecast wiring.
- **14 one-epoch synthetic recipe checks passed.** They reused the recorded [migration fixtures](../v0.1/migration-synthetic.json) for GAN, KIDM, SAMSVAE, RVAE, KoopmanVAE, Siamese, CVAE, CBHRL, USL, SSL, RBM, statistical pseudo-labels, LSTM and HAGCN. Separate checks confirmed that SRGAN updates both the discriminator and generator, that the injected SGD policy receives the point-network parameters, and that AE unfreezes only the scheduled block. CVAE was checked with both joint and frozen policies.
- **12 synthetic baseline comparisons passed.** The previous cleanup artifacts matched 44 forecast and representation arrays at `atol=1e-4, rtol=1e-5`, 22 loss and gradient arrays at `atol=rtol=1e-12`, and 43 resolved configuration entries. HAGCN representations had the largest absolute difference at about `9.06e-5`, within the previous tolerance. The archived LSTM checkpoint loaded and reproduced the refitted forecast within `1e-6`. The initial bitwise comparison differed by about `6.71e-8`. Current checkpoint round trips passed their existing checks. [Previous cleanup report](../v01_cleanup/FINAL_REPORT.md)
- **The external temporal benchmark passed** one pretraining epoch and one regression epoch, with finite test and validation Gaussian forecasts.
- **Sphinx generated HTML** in one `python -m sphinx` run using the existing Sphinx 5.3.0 and Alabaster environment. Strict warning mode flagged a stale `Alternating.update` autodoc entry. The source now names `update_component`, and both documented members were checked against the live class after the single build.

## Remaining limitations

Validation used synthetic CPU inputs and stored baseline artifacts. It covers the affected behavior without full benchmarks, real FD001 training or CUDA runs. Restore-before-fit support is recipe-specific. Methods that need fitting data to construct their networks or pretraining components still require a matching initialized estimator for restoration.
