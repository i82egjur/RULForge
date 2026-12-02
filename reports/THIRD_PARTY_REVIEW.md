# Third-party review

Stable publication is blocked while the owner approves project terms and
resolves the open redistribution records. [LICENSE_AUDIT.csv](LICENSE_AUDIT.csv)
records local files, comparison revisions, original files when identified
and the evidence for each decision. A comparison revision identifies the
version actually inspected. Where derivation remains uncertain, it does
not establish which revision the local code used.

- **CeRULEo.** Compared the CNLSTM, InceptionTime and MVCNN architecture
  files and corresponding local implementation modules at the recorded
  revision. The PyTorch adaptation retains the upstream MIT notice naming
  Luciano Lorenti in both archive formats. The initializer and recurrent
  helper provenance remains open. [Pinned CeRULEo catalog](https://github.com/lucianolorenti/ceruleo/tree/1ad630c0cfcbe23f7dd184e5abbefe8e0a0cb1fc/ceruleo/models/keras/catalog)
- **BayesRUL.** Recorded the inspected checkout and candidate links for
  conditional Gaussian prediction, member aggregation, posterior layers and
  configuration presets. The relevant source licence and exact derivation
  remain unverified. [Pinned BayesRUL source](https://github.com/lbasora/bayesrul/tree/2943f4d85a1bb71910c100c956b32c3f6b595ceb)
- **DKO_KIDM.** The inspected upstream file contains the conditioned
  operator, encoder and decoder architecture. The local conditioned
  operator follows the dense/SELU construction with different interfaces.
  The evidence requires a derivation and permissions decision. [Pinned DKO_KIDM model](https://github.com/seregagarmaev/DKO_KIDM/blob/f5f25085e0326ad43251ed01ef1b6a7319148c8f/src/models.py)
- **Providence.** Recorded the candidate Weibull source files and observed
  the upstream proprietary marking. The local survival pages credit the
  scientific formulations. Establish whether the local source derives
  solely from published mathematics or uses protected expression before any
  redistribution. [Pinned Providence marking](https://github.com/rtx-corp-open-source/providence/blob/cd0d3bae64efdf65bdc82eec2e731c4df74a151c/LICENSE_AND_REQUIRED_MARKING.rst)
- **Graph architectures.** The audit records architecture files individually
  alongside their available paper references. The source of any adapted
  expression and the applicable terms remain open. The graph methods and
  their tests remain in the repository.
- **WTTE-RNN.** The inspected code and upstream MIT licence identify Egil
  Martinsson. The local PyTorch survival methods describe an implementation
  of the published likelihood. Verify source-level derivation before
  settling the notice obligation. [Pinned WTTE-RNN source and licence](https://github.com/ragulpr/wtte-rnn/tree/162f5c17f21db79a316d563b60835d178142fd69)
- **rul-datasets.** The C-MAPSS, N-CMAPSS, FEMTO and XJTU-SY reader headers
  contain matching prose from the pinned upstream files. The audit records
  these as adaptations with verbatim passages. Upstream metadata declares
  MIT. Obtain the applicable full notice and verify the revision and
  remaining helper mappings. The wheel excludes benchmark readers.
  [Pinned rul-datasets metadata](https://github.com/tilman151/rul-datasets/blob/f0ac3142f2fe6340e53e6158dc4f9f0ba979277a/pyproject.toml)
- **NASA C-MAPSS.** Official data stays external. Validation used local
  files and separate synthetic fixtures. The data terms apply independently.

Scientific citations explain method origin. A file-level source record
establishes how code or text was derived and which terms govern it. To
resolve a row, verify the applicable licence and retain its notice, obtain
permission, document an independent reimplementation from published
formulations, or exclude the affected material from the distributable
package with author approval.

`CITATION.cff` keeps Rafael Egea's authorship and version and adds discovery
metadata for the software. Confirm any additional authors and copyright
holders with the project owner.

`python scripts/validate_release_provenance.py` validates the register for
development. `python scripts/validate_release_provenance.py --release`
also requires the author-approved project licence and rejects open
redistribution records. The stable documentation job enforces this
gate. The README retains its pending redistribution notice.
