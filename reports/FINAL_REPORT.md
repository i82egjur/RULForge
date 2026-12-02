# RULForge release integration

The local RULForge 0.1.0 release candidate is prepared for review.
The source-and-documentation revision is
`60886dcde8263f604924c1f2fccd92aaf27a6409`.
The accompanying bundle preserves the original recovery commits plus the
candidate changes and integration reports. Public release remains blocked.

## Integrated changes

- Recovered the 17 validated source commits linked to the documentation
  completeness deployment and reconciled the newer API work with them.
- Standardized the public prediction boundary for all 26 estimators.
  Outcome alignment and survival landmark selection are available through
  evaluation. Public components expose their sensor and statistical
  contracts, including separate Gaussian dispersion and temporal diffusion.
- Registered the CNN, LSTM and SMSAE reconstruction architectures with
  their scientific constraints. Tests exercise independent estimator
  configurations for the five globally reusable components.
- Built the generated catalogues, modern CPU installation workflows and the
  canonical GitHub Pages Actions pipeline. The Pages workflow requires a
  validated site from an explicitly identified source and release edition.

## Verification

| Check | Result |
| --- | --- |
| Legacy CPU and modern CPU suites | 158 tests in each environment, with 154 passing and four skipped. The FD001 opt-in test passed separately. |
| Historical numerical comparison | 166 values and arrays matched exactly across outputs, gradients, losses, weights and policies. |
| FD001 | Four one-epoch method comparisons, two controlled repeats, and ten complete and censored survival cohort comparisons. Exact scores and deltas are in REGRESSION_RESULTS.csv. |
| Documentation | 534 source signatures and 531 rendered signatures checked. Zero missing parameters, outdated fields or required Returns omissions. All 223 installed examples passed. The strict Sphinx build and internal link and anchor checks passed across 209 HTML pages. |
| Packaging | Legacy and modern CPU installations passed standalone import and training smoke checks. Modern dependency validation passed. The source distribution produced an installable wheel with the existing third-party notice. |
| Citation | CITATION.cff passed validation against the archived CFF 1.2.0 schema. |

## Remaining release gates

The K40 driver was unavailable, so the FD001 evidence is CPU-based.
The proposed minimum modern Python and standalone numpydoc still need the
hosted matrix to pass. The project licence and third-party redistribution
remain unapproved. The administrator checklist covers the switch to
GitHub Pages Actions. The release readiness report records the integration
commands, responsible approval gates and TestPyPI procedure.

The checkout's Git metadata is read-only. The incremental commits are
available in the separate local candidate checkout and portable bundle.
The source files and requested reports are present in this workspace.
