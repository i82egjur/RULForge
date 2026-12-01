# RULForge v0.1 cleanup

## Outcome

The worktree at `/home/regea/rul_lib-v0.1` is on branch `v0.1`, with HEAD at `893a5c0`. The cleanup preserves the existing worktree changes. The original `/home/regea/rul_lib` checkout and historical checkpoints and results were untouched. No branch, worktree or commit was created.

The `rulforge/models`, `rulforge/architectures` and `rulforge/losses` packages were removed. The empty `rulforge/learning` and `rulforge/trainers` trees were also removed. Active source, tests, configuration, CLI, benchmark tools and documentation use the canonical paths. The starting worktree already contained the bulk of the earlier migration. The measurements below use that worktree as the starting point.

## Removed mechanisms and migrated implementations

- Removed model and architecture compatibility facades, the aggregate loss re-export, historical estimator constructors and the family-based production catalogue. `method_catalog()` describes live classes and their configurations. The production API constructs estimators directly.
- Consolidated 19 point-network wrappers into `DirectRegression`. Graph, recurrent, convolutional, attention and Transformer networks still use their own components and resolved scientific configurations.
- Removed string-based stage assembly. Each method supplies its scientific plan to the shared training engine. SRGAN supplies its alternating trainer. Statistical pseudo-labelling owns its teacher and student stages. The graph adapter remains with the direct-regression recipe.
- Kept a single named loss registry. Squared-error, rooted, norm-based and sampled variants share the squared-error implementation. Gaussian and empirical CRPS share the CRPS module. Scale- and variance-parameterized Gaussian NLL now share the same scoring operation, including the optional constant. The variance floor still preserves the unclipped gradient. KL, contrastive, temporal, reconstruction, survival and regularization terms remain in their corresponding components and are composed by the methods.
- Shared the paired CNN constructor used by RBM and SSL. Removed their unused domain-tradeoff setting. The paired AE still supports domain discrimination. Consolidated convolution padding and removed redundant graph-view adapters and unused imports.
- Moved packaged presets to `configs/methods`. Historical command-line selector names live in the benchmark layer. Dataset readers and dataset-specific settings remain in `benchmarks/`. The unpublished temporal diffusion experiment, its sampler and its JSON profile moved outside the installable package. Its reusable encoder, readout and objective remain selectable.

[Removed files and destinations](removed_files.csv) records 89 retired or relocated paths. It includes 15 removals, 27 consolidations, 44 migrations, two externalizations and one split between the package and benchmarks.

## Code statistics

The scope is Python source in `rulforge/`. Package counts include the root package. Standalone functions are module-level definitions. Source line counts include docstrings. The second line count omits blank lines and lines containing only a Python comment.

| Measure | Before | After | Change |
| --- | ---: | ---: | ---: |
| Python files | 457 | 419 | −38 |
| Packages | 118 | 108 | −10 |
| Classes | 312 | 276 | −36 |
| Standalone functions | 64 | 105 | +41 |
| Physical source lines | 30,800 | 28,554 | −2,246 |
| Non-blank, non-comment source lines | 26,091 | 24,205 | −1,886 |

- **Deleted.** The 12 package Python files removed outright contained 313 lines. Three obsolete documentation helpers were also removed outside the package.
- **Consolidated.** The 27 retired source files contained 1,043 lines before cleanup. The locators, input geometry and initialization still used by the methods are included in their surviving implementations. The 1,043 lines measure the old files as a group.
- **Migrated.** The graph adapter and SRGAN trainer and batch iterator occupied 257 lines at their former package locations. The pseudo-label stage also moved out of the supervised engine. The 41 packaged method JSON files moved to their canonical directory.
- **Externalized.** The temporal research sampler, initialization and stage plan accounted for 440 original Python lines. Those operations and the benchmark-only name translations still exist outside the package. Their relocation contributes to the smaller installable footprint.
- **Introduced.** A preset locator and shared paired-CNN method account for 54 lines across two new package files. Additional assembly and validation edits are included in the before-and-after totals. Moving stage logic to module-level functions accounts for much of the increase in standalone definitions.

## Final package structure

```text
rulforge/
├── methods/
├── components/
├── configs/
├── data/
├── training/
├── inference/
├── evaluation/
├── core/
└── catalog.py
```

[Code structure](../../CODE_STRUCTURE.md) lists the defining modules. The [method catalogue](../../MODEL_CATALOG.md) lists 26 public estimators, 19 complete point networks and their configurations.

## Preserved scientific methods

- `DirectRegression` supports complete networks, named components and initialized PyTorch modules.
- `HeteroscedasticRegression`, `MCDropoutRegression`, `DeepEnsembleRegression`, `LocalReparameterizationRegression`, `FlipoutRegression` and `RadialVariationalRegression` retain their Gaussian or mixture outputs. Flipout retains both convolutional and recurrent configurations. The ensemble tests check independent seeds and parameters.
- `RVE`, `AE`, `CBHRL`, `CVAE`, `KIDM`, `KoopmanVAE`, `RBM`, `RVAE`, `SAMSVAE`, `Siamese`, `SSL`, `SRGAN` and `USL` retain their representation or preparation stages. `Similarity` retains its reference trajectories. `StatisticalPseudoLabels` retains separate teacher and student fitting.
- `CoxPH`, `DeepHit`, `DiscreteWeibullRUL` and `WeibullRUL` retain right-censoring and residual survival predictions.

## Validation

- Used k40 with Python 3.7.12 and PyTorch 1.0.1. Verified `rulforge.__file__` pointed at the v0.1 worktree. Imported all 419 Python modules, resolved all 41 packaged presets and verified the obsolete package names no longer resolve. The built distribution tree also exposed the 26 public methods and 41 preset files.
- Ran 136 repository tests sequentially. There were 132 passes and four environment skips. Checks covered current save and restore, forward and gradient behavior, custom components, named selections, censoring, survival and ensemble independence.
- Compared 43 resolved configurations with the starting worktree, excluding the two removed no-op settings. Twenty-four synthetic fit and predict cases passed in both versions. The compared arrays included 22 loss values and gradients across 11 objectives, which matched at `atol=rtol=1e-12`. The 78 forecast and representation arrays matched at `atol=1e-4, rtol=1e-5`. HAGCN and RBM representations exceeded the previous audit's tighter absolute tolerance. Repeat runs of the starting worktree showed variation of the same order. A checkpoint saved in the starting worktree restored in the cleaned worktree and reproduced the LSTM point forecast. The external temporal workflow fitted synthetic trajectories and returned finite Gaussian forecasts.
- Reused the prior report to identify two existing fixture failures. The architecture fixture now supplies `hidden_dims` for the MLP. The supervised restore fixture now passes the original labelled partition. Both tests passed on rerun.
- Regenerated the catalogue and structure documentation. Built HTML with `python -m sphinx` using the existing Sphinx 5.3 and Alabaster environment. All six getting-started examples and local links across 318 generated pages passed.

## Limitations

The four skipped cases require CUDA or local FD001 and FEMTO1 fixtures. The numerical comparisons used synthetic data. Full benchmarks and the archived-checkpoint audit were outside this validation run. Recipe-specific restore requirements still apply where the fitting data are needed to construct a network or its preparation stages.
