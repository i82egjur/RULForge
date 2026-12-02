# Third-party review

Public redistribution remains blocked. The project source has no approved
project licence, and several adapted implementations lack a source and
permission record at file level. The README retains the pending
redistribution notice.

## Confirmed notices and provenance

- CeRULEo's MIT licence names Luciano Lorenti. The existing notice is
  included in the wheel and source distribution. GitHub confirmed the
  source revision cited in the recurrent and convolutional ports.
  Map the initialization helpers and each architecture file to the
  original files before approval.
  [CeRULEo licence](https://github.com/lucianolorenti/ceruleo/blob/main/LICENSE)
  [Pinned source](https://github.com/lucianolorenti/ceruleo/tree/1ad630c0cfcbe23f7dd184e5abbefe8e0a0cb1fc)
- WTTE-RNN's MIT licence names Egil Martinsson. The local survival pages
  describe a formulation-based implementation. Compare the loss code
  against the pinned upstream revision before determining notice obligations.
  [WTTE-RNN licence](https://github.com/ragulpr/wtte-rnn/blob/master/LICENSE)
- The `rul-datasets` package metadata declares MIT. The standard licence
  paths checked through GitHub returned 404. Confirm the full notice and
  construct a per-reader mapping for any adapted reader.
  [rul-datasets package metadata](https://github.com/tilman151/rul-datasets/blob/master/pyproject.toml)

## Unresolved sources

The earlier audit and the integration both found no licence at the checked
BayesRUL and DKO_KIDM paths. The review still needs the exact source revisions,
a derivation decision and redistribution permission where applicable.
References to scientific papers identify the method. Source provenance
records the origin and terms of adapted files. The graph and Providence
review needs the same file-level evidence.
[BayesRUL](https://github.com/lbasora/bayesrul)
[DKO_KIDM](https://github.com/seregagarmaev/DKO_KIDM)

## Software citation

The existing `CITATION.cff` identifies Rafael Egea, the name in the
original RULForge source and deployment commit metadata. Its repository,
documentation URL and version match the candidate metadata. Validation
against the archived CFF 1.2.0 schema passed. Confirm any additional
software authors or copyright holders with the project owner. The
scientific pages retain the citations for the underlying methods.
[RULForge source commit](https://github.com/i82egjur/RULForge/commit/594f6670bebf0e1c730bfcf8a3df72acfd042dbb)
