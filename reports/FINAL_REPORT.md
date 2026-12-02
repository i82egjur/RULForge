# RULForge 0.1.0 release candidate

The public API freeze is implemented in the checkout that started at
`ba750c3841a8fe21406eedec407390aad8c20eca` on
`refactor/public-api-freeze`. The workspace marks `.git` read-only.
The incremental commits were made using writable Git metadata and are
available in `/tmp/rulforge-public-api-freeze.bundle`. The changes are
also present in the workspace source files. The code and build checks
used revision `5e56d3d4ac477e673ff9edcfcb9e925a79480eab`.

## API and compatibility

- The manifest contains 173 explicit canonical exports. Every canonical
  module path has at most three segments. The installed smoke test imports
  every entry and checks the compatibility re-exports.
- The architecture audit covers all 26 public estimators. DirectRegression
  uses `architecture=` for complete point predictors and `encoder=` for
  representation injection. AE and Similarity retain their distinct
  scientific architecture contracts. Deprecated selectors emit warnings
  and conflicting selections raise informative errors.
- The compatibility matrix records 3,483 configuration and pairing rows,
  including 59 verified, 261 conditional, 11 incompatible and 3,152
  untested records. All five family pages expose the configured uses and
  verified or conditional selections from that evidence. The 129 public
  components include 22 global, 70 subfamily and 37 method-scoped exports.
- The dependency floors follow the tested legacy combination. The
  author can adopt the proposed Python 3.11 stable minimum while retaining
  the Python 3.7 experimental workflow.

## Validation

| Check | Result |
| --- | --- |
| Baseline unittest suite on k40 | 154 passed, 4 skipped, 158 total |
| Candidate unittest suites on k40 and on Python 3.13 with PyTorch 2.15.0+cpu | 161 passed and 4 skipped in each environment |
| Installed documentation examples on both environments | 233 passing records, 2 records for the official FD001 external-data workflow and its inclusion, and 1 optional TorchQuantum record. All four synthetic FD001 modes passed. |
| Example imports | Zero noncanonical public imports. Six explicitly marked development examples exercise internal implementation references. |
| Source and rendered docstrings | Zero failing rows across 550 source and 556 rendered signatures. Strict Sphinx build passed. Local links passed across 209 HTML pages, and 207 source pages were present in the search index. |
| Packages | Installed the legacy wheel and the modern wheel built from the sdist. Modern `pip check` passed. Both wheels contain 44 configuration files and the CeRULEo notice. |
| Release provenance | Development validation passed. Stable validation rejected the unresolved redistribution records and missing author-approved project licence. |

The full test suites skipped two unavailable CUDA checks and two opt-in
dataset integration tests for FD001 and FEMTO1. The separate FD001 reader
test passed. With the official FD001 data, the baseline and candidate used
identical file hashes, scientific configurations and parameter counts.
All five conditional Gaussian metrics matched exactly. The LSTM recorded
differences within floating-point variation in the measured runs.
The largest relative difference in the final run was 3.2 × 10⁻⁷. The scientific source and configuration paths
remain intact apart from the API bindings and documentation described in
[API_CHANGES.md](API_CHANGES.md).

The local Sphinx build uses the existing Lumina tooling. The built-in
source parser and rendered audit were exercised locally. The independent
`--numpydoc` source check remains in the hosted documentation job because
its pinned dependency was unavailable locally. Candidate-hosted Actions
runs, CUDA execution and optional quantum execution remain pending.
[Task ledger](TASK_LEDGER.csv)

## Proposed GitHub integration commands

Run these from a clean writable clone of `i82egjur/RULForge` with the
bundle saved at the path shown. Review the branch and obtain authorization
to send the changes to the public repository before running the push and
draft PR commands.

```bash
git bundle verify /tmp/rulforge-public-api-freeze.bundle
git fetch /tmp/rulforge-public-api-freeze.bundle refs/heads/refactor/public-api-freeze:refs/heads/refactor/public-api-freeze
git switch refactor/public-api-freeze
git log --reverse --oneline ba750c3841a8fe21406eedec407390aad8c20eca..HEAD
git diff --stat ba750c3841a8fe21406eedec407390aad8c20eca..HEAD
git push -u origin refactor/public-api-freeze
gh pr create --repo i82egjur/RULForge --draft --base main --head refactor/public-api-freeze --title "Freeze the RULForge public API" --body "Review the public API, installed documentation, compatibility evidence and stable provenance gate. Validation details and release blockers are recorded in reports/FINAL_REPORT.md."
gh workflow run documentation.yml --repo i82egjur/RULForge --ref refactor/public-api-freeze -f edition=validate
gh pr checks refactor/public-api-freeze --repo i82egjur/RULForge --watch
```

Stable publication requires clearing [the provenance records](LICENSE_AUDIT.csv)
and passing `python scripts/validate_release_provenance.py --release`.
The GitHub Pages administrator can review the existing pipeline and old
branch after independently verifying an approved deployment.
