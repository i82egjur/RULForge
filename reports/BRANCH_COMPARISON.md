# Branch comparison and recovery

| Checkout or deployment | Exact revision | Working tree at inspection | Integration decision |
| --- | --- | --- | --- |
| Integration source | `fd994d4737ab33cf3339a93c0c9488a26aa118a4` | Clean | Starting revision |
| API consolidation source | `fd994d4737ab33cf3339a93c0c9488a26aa118a4` | 246 modified, 37 deleted, 41 untracked | Reconcile inference signatures, readouts, time-major convolution, imports and installed examples with the validated recovery branch |
| Release source | `fd994d4737ab33cf3339a93c0c9488a26aa118a4` | 137 modified, six untracked | Its validated release fixes already occur in the component consolidation history through `f8e30f622bff3420e80cd910589a5c73cfc6cb80` |
| Component consolidation source | `102ef98a1b94e0e4ee9960d179c78be631dcdba1` | Clean | Recover the original descendant commits and the associated science and documentation |
| Original rul_lib main | `594f6670bebf0e1c730bfcf8a3df72acfd042dbb` | 108 modified, 216 deleted, 142 untracked | Use committed main as the review base. Its unrelated working tree was inspected and left in place |
| Documentation completeness | `feeec6c2ae457a721437d3c9f45749398359bbb5` | Published HTML snapshot | The deployment's source-commit.txt identifies `102ef98a1b94e0e4ee9960d179c78be631dcdba1` |
| Intermediate documentation | `b6ef7a6dbacad076d9f8a50622b72c5b18144462` | Published HTML snapshot | Checked RST source and navigation. The artifact has no source-commit.txt |
| API architecture documentation | `b4d3642ead976c00fc2262bbff16efb65689e3ad` | Clean deployment checkout | Consulted its architecture placement, public imports and encoder grouping. The artifact has no source-commit.txt |

All 17 committed recovery changes are the original descendants in
`fd994d4..102ef98`. They include filtering hidden failure labels from
the fit boundary, training-only scaler state, disjoint asset checks,
restored API documentation, component reorganization, independent
regression fixtures and corrected convolution geometry. The history is
available intact in the candidate branch.

The API checkout's changes were uncommitted at the same base. Recovered
edits have a source blob fingerprint in the table below. The integration
preserves the recovered documentation and convolution geometry and retains
the existing implementation modules behind shallow imports.

| API source path | Worktree blob at recovery |
| --- | --- |
| `rulforge/methods/_fitting.py` | `83becba359664b70e4b1b26772173048e0ce6aaf` |
| `rulforge/methods/survival/base.py` | `f86a06956ac4aecb5d05ab7737f4b30c91a3c4b8` |
| `rulforge/components/generic/encoders/recurrent/gru_layer.py` | `aca566824973a21cd989f8926ffbba1f0a826d7e` |
| `rulforge/components/generic/encoders/recurrent/stacked_lstm.py` | `36662dc5f1d9967366899cac84ebd3501b1b952d` |
| `rulforge/components/generic/layers/native_lstm.py` | `2af5d55c4997f9224262a076334bc18acb0509b0` |
| `rulforge/components/generic/encoders/convolutional/cnn.py` | `e155dff4d1e6720cc8d2d7c8092255be8700f20d` |
| `rulforge/components/__init__.py` | `db14cf59fc52cdf8a4375eadefa876e3144f5cf2` |
| `rulforge/methods/_catalog.py` | `58bb733a90b5d6250f4fa10505d1fd6774d7f936` |
| `scripts/validate_documentation.py` | `c748200d75d04e7183ba75dab87f5fb2f4ba64d3` |
| `scripts/validate_survival_fd001.py` | `36d04eac44754e70dbfbea4228f74f74b478cf98` |
| `tests/test_survival.py` | `6046b77ed83670fbdcffbb47c5e548b54abc2f78` |

## Candidate difference against main

The validated source-and-documentation tree at
`60886dcde8263f604924c1f2fccd92aaf27a6409` is a descendant of main.
Its diff adds the modular package, public discovery APIs, documentation,
tests, presets and packaging. It also integrates the historical repository
reorganization. The source diff against main covers 1,197 files. The
additional review commit supplies these integration reports.

The full diff was checked for unresolved merge markers. Seven-character
reStructuredText heading underlines in generated pages account for Git's
conflict-marker diagnostics. Seven inherited files also have a trailing
blank line. The committed integration edits passed their staged diff checks.
