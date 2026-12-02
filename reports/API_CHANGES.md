# Public API changes

| Previous API | Candidate API |
| --- | --- |
| `predict(X, y, terminal=...)` | Use `predict(X, terminal=...)` for forecasts and `evaluate(X, y, terminal=...)` for scoring. |
| Survival `predict(X, y, landmark=...)` | Use `evaluate(X, y, landmark=...)` for cohort scoring and `predict(preselected_windows)` for landmark inference. |
| `lr=` on estimator constructors | Prefer `learning_rate=`. Existing `lr` keywords and the configuration-file fields still resolve. Conflicting arguments raise an error. |
| `AE(preset="cnn_autoencoder")` | Prefer `AE(architecture="cnn_autoencoder")`. Component composition without a complete named architecture is still available. |
| `Similarity(autoencoder="lstm")` | Prefer `Similarity(architecture="lstm_autoencoder")` or `architecture="smsae"`. External PyTorch modules and factories still use `autoencoder=`. |
| The convolutional encoder accepted (batch, channels, time) | `TemporalConvEncoder` accepts (batch, time, channels). It transposes internally before Conv1d. Transpose tensors at direct call sites that supplied the old layout. |
| DeVol-style Inception selections used convolution-dimension names | Discover `devol_inception` and `devol_inception_18`. The latter retains the historical 18-sensor guard. Archived selection strings resolve as input aliases. |
| GRU and stacked LSTM had a single output strategy | GRU supports native state, sequence, terminal and directional readouts. StackedLSTM supports last-step or sequence outputs and per-layer dropout. The historical defaults are preserved. |

The supported top-level namespaces are `rulforge`, `rulforge.methods`,
`rulforge.components`, `rulforge.data`, `rulforge.evaluation` and
`rulforge.losses`. Extension roles are available under
`rulforge.components.contracts` and `rulforge.components.training`.
The shallow component exports point to their existing implementations.
The `reconstruction_architectures()` discovery function lists complete
reconstruction selections and their estimator constraints.

Older trusted checkpoints retain their metadata and array support through
an explicit deserialization path on modern PyTorch. Match the method and
architecture used when saving. Encoders built with the former invalid
convolution geometry can have dense weights incompatible with the
corrected dimensions.
