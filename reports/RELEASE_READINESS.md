# Release readiness

The source is ready for an integration review. Stable redistribution
remains blocked by project licence approval and unresolved third-party
records. The candidate must also pass the hosted checks at the reviewed
commit. The local CPU runs and official FD001 measurements are recorded in
[FINAL_REPORT.md](FINAL_REPORT.md).

| Area | Release decision |
| --- | --- |
| Public API | 173 explicit exports and 26 audited estimators. The manifest freezes import identity, signatures, registries and selectors. |
| Scientific regressions | Existing scientific assertions retained. The official FD001 LSTM and conditional Gaussian tutorial runs use matching data hashes, parameter counts and hyperparameters. Numerical deltas are in [REGRESSION_RESULTS.csv](REGRESSION_RESULTS.csv). |
| Compatibility | Family pages include configured and exercised contracts. [COMPATIBILITY_MATRIX.csv](COMPATIBILITY_MATRIX.csv) records conditions, rejected pairings and untested pairs. |
| Installation | Legacy and modern CPU wheel installs validated locally. A modern wheel was built from the source distribution. Proposed stable Python minimum is 3.11. |
| Accelerators | CUDA and the optional TorchQuantum circuit were unavailable for these checks. CPU and classical configurations passed. |
| Hosted checks | Legacy, modern and Documentation workflows are prepared. Candidate-hosted runs and optional remote accelerators remain unverified. |
| Redistribution | Development provenance validation passes. The stable gate rejects open records and the absence of an approved project licence. |

## Publication procedure

The existing Documentation workflow builds the version, edition and source
SHA into the HTML and metadata. Its validation mode tests the PR source
without deploying. Stable edition deployment requires the existing team
approval controls and now also checks the provenance gate. Documented
source references and the edition are published together through the
single GitHub Actions Pages pipeline.

The repository administrator should verify the GitHub Pages publishing
source and the deployed build independently. Once the Actions deployment is
confirmed, the administrator can retire the old `gh-pages` branch.
[GitHub Pages publishing source](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site)

Resolve the file-specific items in [THIRD_PARTY_REVIEW.md](THIRD_PARTY_REVIEW.md)
and have the author approve the official Python support policy. Stable
publication requires a passing `python scripts/validate_release_provenance.py --release`
and a build from the approved source revision.
