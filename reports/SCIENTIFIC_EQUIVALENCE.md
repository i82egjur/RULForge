# Scientific regression evidence

## Matched computations

The CPU comparison used seed 19 and identical historical module settings.
It compared outputs, scalar losses, input gradients, parameter gradients
and the state after one SGD step. All 166 arrays matched exactly. The tested
cases include recurrent masking with interior and fully masked sequences,
the 18-sensor DeVol encoder, the historical four-layer convolutional encoder
and decoder, parameter freezing, and Similarity objective weights. The
harness transposes the encoder input and its gradient when comparing the two
public layouts. Evidence is `component-parity.log` and the paired NPZ files
in the validation directory.

The corrected alternating-convolution geometry is an intentional change
for odd depth and even kernels. The tests exercise odd and even kernels,
full-length reconstruction and gradients. Historical four-layer odd-kernel
configurations retain bitwise-equal results. The GRU directional harness
matches the native sequence and hidden-state order. SAM's independent
directional networks remain a distinct contract. Existing Bayesian tests
compare stochastic draws against the implied weight-sampling moments.

## FD001

The original and integration snapshots used the same raw file checksums,
seed, train and validation assets, test assets, normalization and model
parameter counts. The Gaussian LSTM and AE smoke metrics were identical.
LSTM and SSL had small numerical changes. Under fixed Python hashing and
BLAS thread settings, the SSL RMSE was 21.77264159 at baseline and
21.77265334 after integration. The initial comparison used the default
Python hashing environment, under which SSL yielded a different absolute
score. The recorded deltas describe the exact protocols and are kept
separate from claims of benchmark reproducibility.

The complete and censored survival cohorts ran for continuous Weibull,
discrete Weibull, Cox PH, DeepHit and the Chu convolutional/LSTM encoder.
All ten candidate cohorts passed distribution support, monotonicity,
evaluation applicability and checkpoint reload checks. Baseline and
candidate matched cohort membership and all metric applicability statuses.
The maximum absolute difference across comparable survival metrics was
2.04e-6. This is a fixed-protocol CPU regression comparison. Full
multi-seed CUDA training remains blocked by the driver.

The archived prior preset JSONL contains 41 passing FD001 smoke records,
including input geometry and model state. This turn reran the representative
four-method protocol and the survival fixtures. It did not repeat the
complete preset sweep or the publication training schedules.
