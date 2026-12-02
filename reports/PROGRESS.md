# Integration progress

- Recorded GitHub refs, the workspace baseline, source provenance and the
  original FD001 smoke scores. The original source and deployment repositories
  remain independent of the candidate.
- Recovered the 17 validated commits through `102ef98`. Integrated the
  feature-only prediction boundary, reconstruction selection, time-major
  convolution input and explicit component reuse in `e03a21c`.
- Diagnosed three modern dependency changes through the full Python 3.13 suite.
  Adapted spectral functions, trapezoidal integration and trusted checkpoint
  loading while retaining the legacy implementations.
- Confirmed the source docstring audit with zero failing rows. The strict
  rendered documentation and deployment checks are tracked in TASK_LEDGER.csv.
- Registered the DeVol encoder and three reconstruction configurations.
  Validated two independent estimator configurations per global component.
- Completed four one-epoch FD001 comparisons, two fixed-environment repeats,
  and ten complete and censored survival comparisons. The historical matched
  computation harness compared 166 arrays exactly.
- Built and installed modern and legacy CPU wheels in separate environments.
  Built a modern wheel from the source distribution and verified attribution
  in both artifacts.
- Added the canonical Pages workflow and the modern CPU matrix. Reviewed the
  published revision, licence sources, and the proposed deployment settings.
- Final strict documentation build passed with the candidate SHA and
  package version in its metadata. All 223 installed examples passed.
- Reran the modern CPU suite and the independent installed-package API
  smoke in both environments. The opt-in FD001 reader/estimator test
  passed on the legacy CPU environment.
- Prepared the local bundle and left publication behind the documented
  approval and validation gates.
