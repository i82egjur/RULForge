# Release readiness

Public release remains blocked. The candidate builds and runs locally.
The owner must approve the project licence and third-party redistribution,
the hosted jobs must pass for the selected source SHA, and the remaining
CUDA requirements need validation on an accessible K40.

## Review and integration

The verified remote review base is `594f6670bebf0e1c730bfcf8a3df72acfd042dbb`.
The 17 previous recovery commits are the original revisions in
`fd994d4737ab33cf3339a93c0c9488a26aa118a4..102ef98a1b94e0e4ee9960d179c78be631dcdba1`.
The new source commits are
`e03a21cef0e6bab769ae5d4f5259d28ec7d2750a`,
`70b235a89ea349afd75371da858ee7ec6f2dcb3f` and
`60886dcde8263f604924c1f2fccd92aaf27a6409`. The bundle's last commit records
validation and release reports. Its branch contains the full review range.

Review from a clean checkout before proposing integration.

```bash
git bundle verify /tmp/rulforge-release-integration/rulforge-release-integration.bundle
git fetch /tmp/rulforge-release-integration/rulforge-release-integration.bundle refs/heads/release-integration-candidate
git branch review/rulforge-release-integration FETCH_HEAD
git log --reverse --format='%H %s' 594f667..review/rulforge-release-integration
git diff --stat 594f667..review/rulforge-release-integration
git diff 594f667..review/rulforge-release-integration -- rulforge scripts .github
```

Open a review against the current remote main only after confirming the
owner's redistribution decision. Validate the candidate or proposed merge
SHA through the legacy CPU, modern CPU matrix and canonical documentation
jobs. Rebuild and compare if main moves during review.

## GitHub Pages administrator checklist

- [ ] Record the deployed version and current Pages source. The remote
  `gh-pages` tip at inspection was `b4d3642ead976c00fc2262bbff16efb65689e3ad`.
- [ ] Change the Pages publishing source to GitHub Actions. Retire
  branch-based publication and any independent HTML push process.
- [ ] Configure the `github-pages` environment for approved maintainers,
  the `main` branch and approved release tags. Review required reviewers,
  deployment policies and token permissions.
- [ ] On the intended source revision, dispatch the Documentation workflow in
  validation mode and confirm its SHA and package version in the artifact.
- [ ] Enable `RULFORGE_PAGES_APPROVED=true` only after release approvals.
  Dispatch the development edition on main or the stable edition from the
  approved release tag. The workflow checks the ref, source SHA and version.
- [ ] Confirm the deployed homepage and build metadata identify the approved
  source. Verify the Pages environment and source settings in GitHub.

These settings were prepared as a checklist and were not applied.
[GitHub Pages publishing source](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site)

## TestPyPI validation procedure

After redistribution approval, select an unused candidate version and build
the wheel and source distribution in the approved checkout. Run
`python -m build` and `python -m twine check dist/*`. After explicit approval
to upload, use `python -m twine upload --repository testpypi dist/*`.

Use a fresh venv. Install the CPU PyTorch wheel and the runtime dependencies
from their approved indexes, then install the exact candidate wheel with
`python -m pip install --no-deps --only-binary=:all: --index-url https://test.pypi.org/simple/ rulforge==<candidate-version>`.
Run `pip check`, the installed API smoke script and the standalone examples
from a temporary directory. Record the version, wheel hash and source SHA.
[Python Packaging User Guide](https://packaging.python.org/en/latest/guides/using-testpypi/)

## Release gates

- [ ] Approve the project licence and resolve the remaining source provenance.
- [ ] Pass hosted legacy, modern and documentation checks at the reviewed SHA.
- [ ] Confirm the minimum modern version through the prepared matrix.
- [ ] Confirm the required FD001 CUDA runs on a K40 with a functioning driver.
- [ ] Verify approved TestPyPI artifacts and the release documentation workflow.
- [ ] Review the release notes, public API changes and version metadata.

No remote branch, tag, documentation deployment or index upload was performed.
