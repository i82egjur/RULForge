# API baseline

- Branch `refactor/public-api-freeze` at `ba750c3841a8fe21406eedec407390aad8c20eca` on tesla-k40.
- Activated k40 with Python 3.7.12, PyTorch 1.0.1, NumPy 1.19.2, SciPy 1.6.2 and scikit-learn 1.0.2. CUDA was unavailable.
- Declared Python range was >=3.7. Runtime dependencies were unbounded. Existing CI pinned the k40 stack and tested Python 3.9, 3.11 and 3.13 with CPU PyTorch.
- Baseline unittest discovery ran 158 tests in 20.297 s. 154 passed. Two CUDA checks were skipped because CUDA was unavailable. FD001 and FEMTO1 integration checks were opt-in. The separate FD001 reader check passed.
- The source auditor reported 534 signatures and zero failing rows. The checked-in rendered report contained 531 rows.
- The documentation inventory contained 179 entries and 178 distinct objects, including 26 estimators. There were 93 entries with module paths deeper than three segments, including internal reference entries. The live component inventory contained 92 subfamily, 38 method and five global entries.
- AST inspection of the original validator coverage found 65 unique source/block/module/symbol mismatches against the baseline inventory. This count includes aliases and excludes RST outside the original discovery scope. The final example audit uses complete discovery and classifies implementation examples.

Baseline compatibility metadata reported reuse scope, required capabilities, compatible consumers,
experimental status and optional dependencies. The release inventory also tracked configured use
and the featured replacement examples. The earlier matrix used DEFAULT, VERIFIED_COMPATIBLE
and REJECTED entries.

## Registry identifiers

- **encoders** `bayesian_lstm`, `bidirectional_lstm`, `convolutional`, `convolutional_rbm`, `devol_inception`, `devol_inception_18`, `diffusion_lstm`, `feature_sequence_mlp`, `gated_transformer`, `gru`, `inception_time`, `lstm`, `lstm_state`, `masked_variational_lstm`, `multiview_cnn`, `pooled_conv`, `probabilistic_lstm`, `projected_state_lstm`, `qdr_temporal`, `recurrent_projection`, `sam_bigru`, `similarity_attention`, `stacked_lstm`, `variational_dense`.
- **decoders** `conditional_generator`, `convolutional`, `gaussian_mlp`, `koopman_lstm`, `one_hidden_sequence_mlp`, `recurrent`, `seq2seq_lstm`, `similarity_attention`, `variational_mlp`.
- **regressors** `affine`, `bayesian_mlp`, `contrastive_mlp`, `convolutional_mlp`, `dense_column`, `evidential`, `gaussian_linear`, `gaussian_mlp`, `gru`, `linear`, `lstm_readout`, `masked_linear`, `mlp`, `mlp_vector`, `positive_gaussian`, `recurrent_mlp`, `siamese_mlp`, `sigmoid_linear`, `survival_head`, `tanh_mlp`, `weibull_ph_head`.
- **projectors** `attention`, `attention_pooling`, `contrastive_projection`, `dense`, `dense_projection`, `flatten`, `gaussian_projection`, `identity`, `koopman_projection`, `last_state`, `last_step`, `linear`, `mean_pooling`, `sequence_projection`, `temporal_average`.
- **training protocols** `adversarial_censoring`, `anchor_pair_refinement`, `conditional_gaussian_regression`, `conditioned_dynamics_reconstruction`, `contrastive_divergence`, `graph_regression`, `health_indicator_reconstruction`, `joint_variational_reconstruction`, `pair_distance_pretraining`, `paired_regression`, `paired_window_reconstruction`, `sequential_variational`, `supervised`, `supervised_distillation`, `survival_likelihood`, `target_distance_contrastive`, `variational_latent_dynamics`, `variational_readout`, `variational_reconstruction_transfer`, `weight_posterior_regression`, `window_reconstruction`.
- **pretraining losses** `bce_logits`, `koopman_consistency`, `mae`, `mse`, `norm_rmse`, `rbm_contrastive_divergence`, `rmse`, `sampled_kl`, `sequential_elbo`, `similarity_reconstruction`, `smooth_l1`, `standard_kl_scale`, `supcr`, `temporal_displacement_crps`, `variational_mse`.
- **regression losses** `bayesian_gaussian`, `binary_survival_nll`, `cox_cc_nll`, `cox_ph_nll`, `cox_time_nll`, `deephit_ranking`, `discrete_nll`, `empirical_crps`, `evidential_nll`, `ewc`, `gan_censored`, `gaussian_crps`, `gaussian_nll`, `graph_smoothness`, `kl_div`, `koopman_consistency`, `mae`, `mse`, `negative_weight_elbo`, `norm_rmse`, `piecewise_nll`, `rmse`, `sampled_kl`, `sampled_rmse`, `sequential_elbo`, `siamese_mae`, `similarity_reconstruction`, `smooth_l1`, `standard_kl_scale`, `variational_mse`, `weibull_nll`.
- **evaluation metrics** `bayesrul_nll`, `concordance_index`, `crps`, `integrated_brier_score`, `kruskal_stress`, `log_nasa_score`, `mae`, `min_predictive_std`, `mpiw`, `mse`, `nasa_score`, `nasa_tolerance_accuracy`, `nll`, `nmpiw`, `phm2012_score`, `picp`, `reliability_score`, `rmsce`, `rmse`, `sharpness`, `survival_concordance`, `temporal_reference_stress`, `triplet_accuracy`, `trustworthiness`.

- **Complete point architectures** `astgcnn`, `attention`, `cnlstm`, `cnn`, `dvgtformer`, `fc_stgnn`, `gru_cm`, `hagcn`, `hier_corr_pool`, `inception_time`, `logo`, `lstm`, `mvcnn`, `rgcnu`, `st_conv`, `stagnn`, `stfa`, `stgnn`, `transformer`.
- **Reconstruction architectures** `cnn_autoencoder`, `lstm_autoencoder`, `smsae`.
- **Estimators** `AE`, `CBHRL`, `CVAE`, `CoxPH`, `DeepEnsembleRegression`, `DeepHit`, `DirectRegression`, `DiscreteWeibullRUL`, `FlipoutRegression`, `HeteroscedasticRegression`, `KIDM`, `KoopmanVAE`, `LocalReparameterizationRegression`, `MCDropoutRegression`, `RBM`, `RVAE`, `RVE`, `RadialVariationalRegression`, `SAMSVAE`, `SRGAN`, `SSL`, `Siamese`, `Similarity`, `StatisticalPseudoLabels`, `USL`, `WeibullRUL`.

## Documented imports and live signatures

| Documented path | Signature |
| --- | --- |
| `rulforge.Evaluator` | `()` |
| `rulforge.available_losses` | `()` |
| `rulforge.available_methods` | `()` |
| `rulforge.available_metrics` | `()` |
| `rulforge.available_pretraining_losses` | `()` |
| `rulforge.available_regression_losses` | `()` |
| `rulforge.available_training_protocols` | `(*, modular_only=False)` |
| `rulforge.complete_architectures` | `()` |
| `rulforge.component_catalog` | `(category=None)` |
| `rulforge.evaluate_predictions` | `(y_true, y_pred=None, *, metrics=None, output_path=None, **inputs)` |
| `rulforge.method_catalog` | `(name=None)` |
| `rulforge.reconstruction_architectures` | `()` |
| `rulforge.components.AttentionDecoder` | `(latent_dim, seq_len, output_dim, num_layers_lstm=3, num_hidden_lstm=32, dropout=0.2)` |
| `rulforge.components.CompactTemporalEncoder` | `(input_shape, width=8, qubits=4, blocks=2, bottleneck='quantum', hidden=16, dropout=0.0, entangle=True, reupload=True)` |
| `rulforge.components.DeVolInceptionEncoder` | `(input_shape, activation='relu', dropout=0.0, bias=True, require_18_sensors=False)` |
| `rulforge.components.DenseProjection` | `(input_dim, output_dim, hidden_dims=(), activation='relu', dropout=None, *, bias=True, glorot_init=False, inplace=False, output_activation=None, output_dropout=None, normalization=None)` |
| `rulforge.components.DenseVariationalEncoder` | `(input_dim, hidden_dim=10, feature_dim=None, latent_dim=7, dropout=0.5, dropout_last=False, module_names=('features', 'mu', 'logvar'))` |
| `rulforge.components.EncodedRegressor` | `(encoder, regressor, feature_extractor=None, *, encoder_name='0', regressor_name='1', projector='original')` |
| `rulforge.components.Flatten` | `(output_size=None)` |
| `rulforge.components.FlipoutLSTMEncoder` | `(input_dim, hidden_dim=32, *, flipout=None)` |
| `rulforge.components.GRUEncoder` | `(input_dim, hidden_dim, num_layers=1, dropout=0.0, bidirectional=False, *, readout='state')` |
| `rulforge.components.GaussianNet` | `(input_dim, output_dim, hidden_dim=128)` |
| `rulforge.components.GaussianProjection` | `(input_dim, output_dim, parameter='logvar', *, input_kind='vector', bias=True, min_sigma=0.0001, spectral=False, glorot_init=False)` |
| `rulforge.components.Identity` | `()` |
| `rulforge.components.LSTMAutoencoder` | `(input_dim, hidden_dim=32, feature_extractor=None)` |
| `rulforge.components.LSTMEncoder` | `(input_dim, hidden_dim=32, num_layers=2, dropout=0.0, bidirectional=False, normalize=False, feature_extractor=None, readout='last', projection_dim=None)` |
| `rulforge.components.LastState` | `(bidirectional=False)` |
| `rulforge.components.LastStep` | `()` |
| `rulforge.components.MLPDecoder` | `(latent_dim, output_dim, hidden_dims=(20, 28), activation='relu', dropout=0.5, dropout_last=False, container_name=None)` |
| `rulforge.components.MLPHead` | `(input_dim, hidden_dims=(), activation='relu', dropout=None, out_dim=1, squeeze=False, glorot_init=False, *, named=False, inplace=False, names=None, dropout_last=True, after_dropout=None, input_dropout=None, input_batch_norm=False, output_activation=None, container_name=None)` |
| `rulforge.components.MaskedVariationalLSTM` | `(input_dim, hidden_dim=300, latent_dim=2, *, mask_value=-99.0)` |
| `rulforge.components.PooledConv` | `(input_dim, embed_dim=128, kernel_size=10, feature_extractor=None)` |
| `rulforge.components.PositiveGaussianHead` | `(input_dim, minimum=1e-09)` |
| `rulforge.components.ProbabilisticLSTM` | `(input_dim, seq_len, num_layers_1_lstm=3, num_hidden_1_lstm=32, num_hidden2_lstm=32, attention_size=4, dropout=0.2, precomputed_features=False, feature_extractor=None, attention=False, diffusion=False)` |
| `rulforge.components.ProjectorPipeline` | `(projector, *, input_kind=None, input_size=None, source='encoder', bidirectional=None)` |
| `rulforge.components.SMSAE` | `(input_dim, hidden_dims, num_heads, dropout=0.2, feature_extractor=None, selections=None)` |
| `rulforge.components.SelfAttentionPooling` | `(input_size, attention_size, return_weights=True)` |
| `rulforge.components.SimilarityEncoder` | `(input_dim, hidden_dims, num_heads, dropout=0.2)` |
| `rulforge.components.StackedLSTM` | `(input_dim, hidden_sizes=(32, 64), dropout=0.2, feature_extractor=None, normalize=True, dropout_last=False, *, readout='last')` |
| `rulforge.components.TemporalAverage` | `(time_dim=-1, bins=None)` |
| `rulforge.components.TemporalConvDecoder` | `(in_channels, base_filters, kernel_size, num_layers, latent_dim, seq_len, dropout)` |
| `rulforge.components.TemporalConvEncoder` | `(in_channels, base_filters, kernel_size, num_layers, latent_dim, seq_len, dropout, norm_outputs)` |
| `rulforge.components.contracts.BaseDecoder` | `()` |
| `rulforge.components.contracts.BaseEncoder` | `()` |
| `rulforge.components.contracts.BaseLoss` | `()` |
| `rulforge.components.contracts.BaseProjector` | `()` |
| `rulforge.components.contracts.BaseRULModel` | `()` |
| `rulforge.components.contracts.BaseRegressor` | `()` |
| `rulforge.components.direct_regression.CNN` | `(in_channels, seq_len, num_layers, kernel_size, base_filters, latent_dim, dropout=0.0, optim_type='adam', lr=0.001, encoder='cnn', feature_extractor=None, selections=None, normalize_embeddings=False, *, projector='original')` |
| `rulforge.components.direct_regression.GaussianRUL` | `(input_shape, encoder='devol_inception_18', regressor='positive_gaussian', activation='relu', dropout=0.0, bias=True, method='hnn', posterior=None, feature_extractor=None, *, projector='original')` |
| `rulforge.components.direct_regression.LSTM` | `(input_size, hidden_size1=32, hidden_size2=64, dense_size1=32, dense_size2=16, dropout=0.2, feature_extractor=None, sigmoid=False, selections=None, *, encoder=None, projector='original', regressor=None)` |
| `rulforge.components.direct_regression.architectures.convolutional.InceptionTime` | `(input_shape, *, encoder=None, projector='original', regressor=None, feature_extractor=None, **architecture)` |
| `rulforge.components.direct_regression.architectures.convolutional.MVCNN` | `(input_shape, *, feature_extractor=None, encoder=None, regressor=None, projector='original', **architecture)` |
| `rulforge.components.direct_regression.architectures.graph.ASTGCNN` | `(num_nodes, time_length, encoder_out_dim, output_dim, K, tcn_kernel=6, regressor=None, *, projector='original')` |
| `rulforge.components.direct_regression.architectures.graph.DVGTformer` | `(num_nodes, time_length, d_model, num_heads, lambda_param, d_ff, dropout, num_blocks, feature_extractor=None, regressor=None)` |
| `rulforge.components.direct_regression.architectures.graph.FCSTGNN` | `(patch_size, num_patch, encoder_time_out, encoder_hidden_dim, encoder_out_dim, encoder_conv_kernel, hidden_dim, num_sequential, num_node, num_windows, pooling_choice='mean', decay=0.7, moving_window=(2, 2), stride=(1, 2), positional_dropout=0.1, max_positions=5000, encoder_dropout=0.0, regressor=None)` |
| `rulforge.components.direct_regression.architectures.graph.GRUCM` | `(time_length, num_nodes, gru_hidden_dim=128, dropout=0.2, regressor=None)` |
| `rulforge.components.direct_regression.architectures.graph.HAGCN` | `(patch_size, num_patch, encoder_hidden_dim, hidden_dim, output_dim, dropout=0.2, pool_nodes=(10, 5, 1), regressor=None)` |
| `rulforge.components.direct_regression.architectures.graph.HierCorrPool` | `(patch_size, num_patch, input_dim, hidden_dim, embedding_dim, num_nodes, encoder_conv_kernel, num_nodes_out, feature_extractor=None, cnn_kernel=8, cnn_dropout=0.35, regressor=None)` |
| `rulforge.components.direct_regression.architectures.graph.LOGO` | `(patch_size, num_patch, num_nodes, hidden_dim, feature_extractor=None, dropout=0.2, dense_dims=(16, 8), regressor=None)` |
| `rulforge.components.direct_regression.architectures.graph.RGCNU` | `(num_nodes, time_length, hidden_dim, encoder_hidden_dim, kernel_size, alpha, dropout=0.5, regressor=None, scale_regressor=None)` |
| `rulforge.components.direct_regression.architectures.graph.STAGNN` | `(num_nodes, time_length, hidden_dim, output_dim, num_heads, threshold, dropout=0.0, regressor=None)` |
| `rulforge.components.direct_regression.architectures.graph.STConv` | `(num_nodes, time_length, kernel_size, regressor=None)` |
| `rulforge.components.direct_regression.architectures.graph.STFA` | `(patch_size, num_patch, num_nodes, hidden_dim, output_dim, encoder_hidden_dim, device, num_heads, dropout, adjacency=None, regressor=None)` |
| `rulforge.components.direct_regression.architectures.graph.STGNN` | `(patch_size, num_patch, num_nodes, hidden_dim, K, top_k, regressor=None)` |
| `rulforge.components.direct_regression.architectures.recurrent.AttentionLSTM` | `(encoder, decoder, input_size, feature_extractor=None, feature_attention_size=4, *, projector='original')` |
| `rulforge.components.direct_regression.architectures.recurrent.CNLSTM` | `(input_shape, *, encoder=None, projector='original', regressor=None, feature_extractor=None, **architecture)` |
| `rulforge.components.direct_regression.architectures.transformer.GCUTransformer` | `(seq_size=50, in_chans=14, embed_dim=128, depth=2, num_heads=4, feature_extractor=None, head_hidden=50, head_output=10, dropout=0.1, max_positions=1024, gating_kernel=3, selections=None, *, projector='original')` |
| `rulforge.components.direct_regression.ensemble.ensemble.DeepEnsemble` | `(members, seeds)` |
| `rulforge.components.direct_regression.gaussian_head.GaussianRegressionHead` | `(input_dim)` |
| `rulforge.components.direct_regression.losses.graph.graph_smoothness` | `(features, adjacency, gamma)` |
| `rulforge.components.direct_regression.losses.graph.pooling_kl` | `(log_prior, score, reduction='batchmean')` |
| `rulforge.components.direct_regression.losses.variational.bayesian_gaussian` | `(mean, std, target, kl, kl_weight=1e-06, reduction='mean')` |
| `rulforge.components.direct_regression.losses.variational.negative_weight_elbo` | `(mean_nll, kl, dataset_size, input_elements=1)` |
| `rulforge.components.direct_regression.variational.bayesian_head.BayesianHead` | `(input_dim, dense_size1=32, dense_size2=16, min_std=0.0001, flipout=None)` |
| `rulforge.components.direct_regression.variational.linear_flipout.LinearFlipout` | `(in_features, out_features, prior_std=1.0, initial_rho=-5.0)` |
| `rulforge.components.direct_regression.variational.recurrent.BayesianLSTMCell` | `(input_dim, hidden_dim, **flipout)` |
| `rulforge.components.direct_regression.variational.variational.VariationalAffine` | `(layer, method, initial_scale, prior_loc=0.0, prior_scale=1.0, from_weights=True)` |
| `rulforge.components.direct_regression.variational.weight_posterior.WeightPosterior` | `(location, initial_scale, radial=False)` |
| `rulforge.components.generic.decoders.recurrent.seq2seq.Seq2SeqDecoder` | `(input_size, num_layers, num_hidden, seq_len, attention_size, regressor=None)` |
| `rulforge.components.generic.encoders.attention.transformer.gated.GatedTransformerEncoder` | `(seq_size=50, in_chans=14, embed_dim=128, depth=2, num_heads=4, feature_extractor=None, head_hidden=50, head_output=10, dropout=0.1, max_positions=1024, gating_kernel=3)` |
| `rulforge.components.generic.encoders.convolutional.inception_time.inception_module.inception_time` | `(input_shape, nb_filters, use_residual, use_bottleneck, depth, kernel_size, bottleneck_size, inception_number)` |
| `rulforge.components.generic.encoders.convolutional.multiview.multiview_cnn` | `(input_shape, view_kernels, projection=())` |
| `rulforge.components.generic.encoders.recurrent.projected.recurrent_projection` | `(input_shape, recurrent_widths, dense_widths, dense_activation, recurrent_dropout=0.0, *, projection_shape=None, convolution_layers=0, convolution_width=None, kernel_size=None, pool_size=None, dropout=None)` |
| `rulforge.components.generic.inference.distributions.gaussian_moments` | `(loc, scale, variance='population')` |
| `rulforge.components.generic.inference.distributions.prediction_interval` | `(prediction, confidence)` |
| `rulforge.components.generic.inference.mc_dropout.dropout_inference` | `(model)` |
| `rulforge.components.generic.layers.ProjectionHead` | `(input_dim: int, proj_dim: int = 32, hidden_dim: int = None)` |
| `rulforge.components.generic.layers.SequenceProjection` | `(input_size, hidden_size, dropout=None)` |
| `rulforge.components.generic.layers.multi_head_attention.MultiHeadSelfAttention` | `(embed_dim: int, num_heads: int, dropout: float = 0.1)` |
| `rulforge.components.generic.layers.same_conv_1d.SameConv1d` | `(in_channels, out_channels, kernel_size, bias=True)` |
| `rulforge.components.generic.layers.same_conv_2d.SameConv2d` | `(in_channels, out_channels, kernel_size)` |
| `rulforge.components.generic.losses.CRPSLoss` | `()` |
| `rulforge.components.generic.losses.MAELoss` | `(*, reduction='mean')` |
| `rulforge.components.generic.losses.NLLLoss` | `()` |
| `rulforge.components.generic.losses.SmoothL1Loss` | `(beta=1.0, reduction='mean')` |
| `rulforge.components.generic.losses.SquaredErrorLoss` | `(*, reduction='mean', root=False, norm=False, sampled=False, epsilon=0.0)` |
| `rulforge.components.generic.losses.variational_mse` | `(prediction, target, mean, logvar, kl_weight=1.0, kl_dim=1)` |
| `rulforge.components.generic.losses.gaussian.GaussianKL` | `()` |
| `rulforge.components.generic.projectors.LatentProjection` | `(latent_dim=32, koopman_dim=32)` |
| `rulforge.components.generic.projectors.Linear` | `(in_features, out_features, bias=True)` |
| `rulforge.components.generic.projectors.MaskedLSTMOutput` | `(sequence: Union[torch.Tensor, torch.nn.utils.rnn.PackedSequence], states: tuple, mask: torch.Tensor, lengths: torch.Tensor, sorted_indices: Union[torch.Tensor, NoneType])` |
| `rulforge.components.generic.regressors.deterministic.gru.GRUReadout` | `(input_dim, hidden_dim=50)` |
| `rulforge.components.generic.regressors.deterministic.linear.linear` | `(input_dim, activation=None, glorot_init=False)` |
| `rulforge.components.generic.regressors.deterministic.lstm.RULRegressor` | `(latent_dim=7, dropout=0.5, hidden_dim=32, dense_dim=8)` |
| `rulforge.components.generic.regressors.deterministic.sigmoid_column.SigmoidColumnHead` | `(input_dim)` |
| `rulforge.components.generic.regressors.probabilistic.affine_moments.AffineMomentHead` | `(input_dim, hidden_dims=(32, 16), out_dim=1)` |
| `rulforge.components.pseudo_label.distillation_network.DistillationRegressor` | `(input_dim, hidden_dim=32, num_layers=2, feature_extractor=None, encoder=None, regressor=None, dense_dim=None, encoder_name='lstm_inc', *, projector='original')` |
| `rulforge.components.representation_learning.fine_tuning.Frozen` | `(encoder=None, regressor=None)` |
| `rulforge.components.representation_learning.fine_tuning.Joint` | `()` |
| `rulforge.components.representation_learning.fine_tuning.ParameterSelection` | `(selected, frozen=())` |
| `rulforge.components.representation_learning.fine_tuning.Progressive` | `(encoder, schedule)` |
| `rulforge.components.representation_learning.fine_tuning.ReadoutAfterContrastive` | `(encoder, regressor, unfreeze_epoch)` |
| `rulforge.components.representation_learning.fine_tuning.ScheduledReadout` | `(encoder, regressor, config)` |
| `rulforge.components.representation_learning.generative.adversarial.alternating.Alternating` | `(factory, discriminator, generator, scheduler, clip)` |
| `rulforge.components.representation_learning.generative.adversarial.discriminator.RULDiscriminator` | `(input_dim, hidden_sizes=(30, 10), evidential=False, dropout=0.0, channels_first=True, feature_extractor=None, encoder=None, regressor=None, projector='original')` |
| `rulforge.components.representation_learning.generative.attention_gru.SAMBiGRU` | `(input_dim, hidden_dim=128)` |
| `rulforge.components.representation_learning.generative.conditional_generator.ConditionalGenerator` | `(n_features, seq_len, noise_dim=200, hidden_sizes=(200, 100), channels_first=True)` |
| `rulforge.components.representation_learning.generative.energy_based.rbm.ConvolutionalRBM` | `(channels, filters, feature_extractor=None)` |
| `rulforge.components.representation_learning.generative.evidential_head.EvidentialHead` | `(input_dim)` |
| `rulforge.components.representation_learning.generative.losses.censored_adversarial.gan_censored` | `(prediction, time, censor_time, scale, real_features, neighbor_features, generated_features, failure_weight=1.0, censor_weight=1.0, matching_weight=0.0, generated_weight=0.0, epsilon=1e-06)` |
| `rulforge.components.representation_learning.generative.losses.energy.rbm_contrastive_divergence` | `(positive, negative)` |
| `rulforge.components.representation_learning.generative.losses.evidential.evidential_nll` | `(params, y, regularization=1.0, eps=1e-06)` |
| `rulforge.components.representation_learning.generative.losses.sequential.sequential_elbo` | `(output, target, kl_weight=1.0)` |
| `rulforge.components.representation_learning.metric_learning.kidm.conditioned_operator.ConditionedOperator` | `(input_dim, hidden_dim=128)` |
| `rulforge.components.representation_learning.metric_learning.koopman.koopman_operator.KoopmanOperator` | `(latent_dim=32)` |
| `rulforge.components.representation_learning.metric_learning.koopman_decoder.KoopmanDecoder` | `(latent_dim, seq_len, output_dim, hidden_dim=128, num_layers=2, dropout=0.1)` |
| `rulforge.components.representation_learning.metric_learning.least_squares.LeastSquaresReadout` | `()` |
| `rulforge.components.representation_learning.metric_learning.losses.contrastive.supcr_loss` | `(z1, z2, y, tau=0.5, normalize=False, squared=True)` |
| `rulforge.components.representation_learning.metric_learning.losses.dynamics.koopman_consistency` | `(target, prediction)` |
| `rulforge.components.representation_learning.metric_learning.losses.paired.siamese_mae` | `(first, second, gap, target_first, target_second, weight=1.0)` |
| `rulforge.components.representation_learning.metric_learning.losses.regularization.ewc_penalty` | `(parameters, fisher, reference, weight)` |
| `rulforge.components.representation_learning.metric_learning.losses.temporal.TemporalDisplacementCRPSLoss` | `(latent_dim, eps=1e-08, lambda_reg=5.0)` |
| `rulforge.components.representation_learning.reconstruction.cnn_autoencoder.AutoencoderPretraining` | `(in_channels, seq_len, num_layers, kernel_size, base_filters, latent_dim, dropout, domain_tradeoff, feature_extractor=None, selections=None, *, projector='original', reconstruction_encoder=None)` |
| `rulforge.components.similarity.autoencoders.decoder.SimilarityDecoder` | `(latent_dim, output_dim, hidden_dims, num_heads, dropout=0.2)` |
| `rulforge.components.similarity.health_indicators.predict_health_indicator` | `(model, loader, device)` |
| `rulforge.components.similarity.losses.reconstruction.similarity_reconstruction` | `(reconstruction, signal, prediction, target, mask, reconstruction_weight=1.0, supervision_weight=1.0)` |
| `rulforge.components.similarity.matching.trajectory.TrajectorySimilarity` | `()` |
| `rulforge.components.survival.distributions.residual.SurvivalDistribution` | `(output, fitted)` |
| `rulforge.components.survival.heads.SurvivalHead` | `(input_dim, output_dim)` |
| `rulforge.components.survival.heads.weibull_ph.WeibullPHHead` | `(input_dim)` |
| `rulforge.components.survival.losses.CoxLikelihood` | `()` |
| `rulforge.components.survival.losses.DiscreteLikelihood` | `()` |
| `rulforge.components.survival.losses.WeibullLikelihood` | `()` |
| `rulforge.components.training.RollingValidationStop` | `(window)` |
| `rulforge.components.training.Standard` | `(factory, scheduler=None, clip=None, skip_singletons=False, clip_kind='norm')` |
| `rulforge.data.FeatureExtractor` | `(features=None, patch_size=None, sampling_rate=None, band=None, ema_alpha=None, stft_frame=None, spectral_interval=None, spectral_band_width=None)` |
| `rulforge.data.SensorPartitions` | `(train: tuple, validation: tuple, test: tuple, dataset: Union[str, NoneType] = None, validation_labels_known: bool = False, validation_metadata: Union[rulforge.data.trajectory_metadata.TrajectoryMetadata, NoneType] = None, test_metadata: Union[rulforge.data.trajectory_metadata.TrajectoryMetadata, NoneType] = None, pretraining: Union[Sequence, NoneType] = None, training_censored: Union[Sequence, NoneType] = None, shared_validation_runs: Union[bool, NoneType] = None) -> None` |
| `rulforge.data.SurvivalTarget` | `(asset_id: object, landmark: numpy.ndarray, duration: numpy.ndarray, event: int) -> None` |
| `rulforge.data.TrajectoryMetadata` | `(ids: Union[Tuple, NoneType] = None, timestamps: Union[Tuple, NoneType] = None, censored: Union[Tuple, NoneType] = None) -> None` |
| `rulforge.losses.available_losses` | `()` |
| `rulforge.losses.build_loss` | `(name, **hyperparameters)` |
| `rulforge.methods.AE` | `(*, architecture=None, preset=None, encoder=None, projector=None, decoder=None, regressor=None, reconstruction_loss=None, regression_loss=None, fine_tuning=None, pretrain_epochs=None, epochs=None, batch_size=None, learning_rate=None, lr=None, seed=0, device=None, window_size=None, feature_extractor=None, configuration=None)` |
| `rulforge.methods.CBHRL` | `(*, evaluation_batch_size=None, enc_hidden_dim=None, enc_layers=None, enc_dropout=None, proj_dim=None, proj_mlp_hidden=None, reg_hidden_dim=None, reg_dropout=None, reg_act=None, tau=None, pretrain_epochs=None, pretrain_patience=None, early_stopping=None, max_grad_norm=None, unfreeze_epoch=None, scheduler_factor=None, scheduler_patience=None, scheduler_min_lr=None, epochs=None, batch_size=None, learning_rate=None, lr=None, seed=0, device=None, window_size=None, feature_extractor=None, encoder='original', projector='original', regressor='original', fine_tuning=None, encoder_hidden_dim=None, encoder_layers=None, encoder_dropout=None, projector_dim=None, projector_hidden_dim=None, regressor_hidden_dim=None, regressor_dropout=None, regressor_activation=None)` |
| `rulforge.methods.CVAE` | `(*, evaluation_batch_size=None, weight_decay=None, early_stopping=None, hidden_dim=None, pretrain_epochs=None, pretrain_patience=None, beta=None, latent_dim=None, encoder_hidden_dim=None, feature_dim=None, decoder_dims=None, dropout=None, prediction_input=None, decoder_hidden_dim=None, rul_hidden_dim=None, rul_dense_dim=None, epochs=None, batch_size=None, learning_rate=None, lr=None, seed=0, device=None, window_size=None, feature_extractor=None, encoder='original', projector='original', regressor='original', decoder='original', fine_tuning=None)` |
| `rulforge.methods.CoxPH` | `(*, epochs, batch_size, learning_rate=None, lr=None, encoder='lstm', projector='original', head=None, representation_size=None, feature_extractor=None, window_size=None, bins=None, optimizer=None, seed=0, device=None)` |
| `rulforge.methods.DeepEnsembleRegression` | `(*, backbone=None, projector=None, regressor=None, member_factory=None, ensemble_size=None, epochs=None, batch_size=None, learning_rate=None, lr=None, seed=0, device=None, window_size=None, feature_extractor=None, predictive_samples=None, configuration=None)` |
| `rulforge.methods.DeepHit` | `(*, bins, likelihood_weight, sigma, epochs, batch_size, learning_rate=None, lr=None, encoder='lstm', projector='original', head=None, representation_size=None, feature_extractor=None, window_size=None, optimizer=None, seed=0, device=None)` |
| `rulforge.methods.DirectRegression` | `(model=None, *, backbone=None, projector=None, regressor=None, epochs=None, batch_size=None, learning_rate=None, lr=None, seed=0, device=None, window_size=None, feature_extractor=None, configuration=None, optimization=None)` |
| `rulforge.methods.DiscreteWeibullRUL` | `(*, epochs, batch_size, learning_rate=None, lr=None, encoder='lstm', projector='original', head=None, representation_size=None, feature_extractor=None, window_size=None, bins=None, optimizer=None, seed=0, device=None)` |
| `rulforge.methods.FlipoutRegression` | `(*, backbone=None, projector=None, regressor=None, epochs=None, batch_size=None, learning_rate=None, lr=None, seed=0, device=None, window_size=None, feature_extractor=None, draws=None, predictive_samples=None, pretrain_epochs=None, training_draws=None, configuration=None)` |
| `rulforge.methods.HeteroscedasticRegression` | `(*, backbone=None, projector=None, regressor=None, epochs=None, batch_size=None, learning_rate=None, lr=None, seed=0, device=None, window_size=None, feature_extractor=None, draws=None, predictive_samples=None, pretrain_epochs=None, training_draws=None, configuration=None)` |
| `rulforge.methods.KIDM` | `(*, evaluation_batch_size=None, weight_decay=None, early_stopping=None, control_dim=None, hidden_dim=None, obsdim=None, subsampling_step=None, sigma=None, reg_dropout=None, scheduler_factor=None, scheduler_patience=None, epochs=None, batch_size=None, learning_rate=None, lr=None, seed=0, device=None, window_size=None, feature_extractor=None, encoder='original', projector='original', decoder='original', observable_dim=None, regressor_dropout=None)` |
| `rulforge.methods.KoopmanVAE` | `(*, evaluation_batch_size=None, weight_decay=None, early_stopping=None, kl_weight=None, koopman_weight=None, checkpoint_warmup=None, training_draws=None, num_layers_1_lstm=None, num_hidden_1_lstm=None, num_hidden2_lstm=None, attention_size=None, dropout=None, hidden_dims=None, regressor_dropout=None, koopman_dim=None, exponential_smoothing=None, smoothing_span=None, draws=None, scheduler_factor=None, scheduler_patience=None, scheduler_min_lr=None, epochs=None, batch_size=None, learning_rate=None, lr=None, seed=0, device=None, window_size=None, feature_extractor=None, encoder='original', projector='original', regressor='original', observable_projector='original', encoder_lstm_layers=None, encoder_first_lstm_hidden_dim=None, encoder_second_lstm_hidden_dim=None)` |
| `rulforge.methods.LocalReparameterizationRegression` | `(*, backbone=None, projector=None, regressor=None, epochs=None, batch_size=None, learning_rate=None, lr=None, seed=0, device=None, window_size=None, feature_extractor=None, draws=None, predictive_samples=None, pretrain_epochs=None, training_draws=None, configuration=None)` |
| `rulforge.methods.MCDropoutRegression` | `(*, backbone=None, projector=None, regressor=None, epochs=None, batch_size=None, learning_rate=None, lr=None, seed=0, device=None, window_size=None, feature_extractor=None, draws=None, predictive_samples=None, pretrain_epochs=None, training_draws=None, configuration=None)` |
| `rulforge.methods.RBM` | `(*, evaluation_batch_size=None, num_layers=None, base_filters=None, latent_dim=None, dropout=None, kernel_size=None, weight_decay=None, early_stopping=None, pretrain_epochs=None, pretrain_lr=None, pretrain_weight_decay=None, max_grad_norm=None, scheduler_factor=None, scheduler_patience=None, scheduler_min_lr=None, epochs=None, batch_size=None, learning_rate=None, lr=None, seed=0, device=None, window_size=None, feature_extractor=None, encoder=None, projector='original', regressor=None, fine_tuning=None)` |
| `rulforge.methods.RVAE` | `(*, evaluation_batch_size=None, weight_decay=None, early_stopping=None, kl_weight=None, reconstruction_weight=None, checkpoint_warmup=None, kl_epsilon=None, training_draws=None, num_layers_1_lstm=None, num_hidden_1_lstm=None, num_hidden2_lstm=None, attention_size=None, encoder_dropout=None, num_layers_lstm=None, num_hidden_lstm=None, decoder_dropout=None, hidden_dims=None, exponential_smoothing=None, smoothing_span=None, draws=None, scheduler_factor=None, scheduler_patience=None, scheduler_min_lr=None, epochs=None, batch_size=None, learning_rate=None, lr=None, seed=0, device=None, window_size=None, feature_extractor=None, encoder='original', projector='original', regressor='original', decoder='original', encoder_lstm_layers=None, encoder_first_lstm_hidden_dim=None, encoder_second_lstm_hidden_dim=None, decoder_lstm_layers=None, decoder_lstm_hidden_dim=None)` |
| `rulforge.methods.RVE` | `(*, evaluation_batch_size=None, early_stopping=None, kl_weight=None, max_grad_norm=None, hidden_dim=None, latent_dim=None, readout_hidden_dim=None, exponential_smoothing=None, smoothing_span=None, draws=None, optimizer_betas=None, optimizer_eps=None, epochs=None, batch_size=None, learning_rate=None, lr=None, seed=0, device=None, window_size=None, feature_extractor=None, backbone=None, projector='original', regressor='original')` |
| `rulforge.methods.RadialVariationalRegression` | `(*, backbone=None, projector=None, regressor=None, epochs=None, batch_size=None, learning_rate=None, lr=None, seed=0, device=None, window_size=None, feature_extractor=None, draws=None, predictive_samples=None, pretrain_epochs=None, training_draws=None, configuration=None)` |
| `rulforge.methods.SAMSVAE` | `(*, evaluation_batch_size=None, weight_decay=None, early_stopping=None, lambda_u=None, max_grad_norm=None, hidden_dim=None, latent_dim=None, scheduler_factor=None, scheduler_patience=None, scheduler_min_lr=None, epochs=None, batch_size=None, learning_rate=None, lr=None, seed=0, device=None, window_size=None, feature_extractor=None, encoder='original', projector='original', regressor='original', decoder='original')` |
| `rulforge.methods.SRGAN` | `(*, evaluation_batch_size=None, weight_decay=None, early_stopping=None, use_generator=None, evidential=None, dropout=None, channels_first=None, hidden_sizes=None, generator_hidden_sizes=None, noise_dim=None, k_neighbors=None, lambda_ft=None, lambda_st=None, lambda_matching=None, lambda_generated=None, evidential_regularization=None, lambda_neighbor=None, grad_clip=None, scheduler_factor=None, scheduler_patience=None, scheduler_min_lr=None, epochs=None, batch_size=None, learning_rate=None, lr=None, seed=0, device=None, window_size=None, feature_extractor=None, encoder='original', projector='original', regressor='original', decoder='original')` |
| `rulforge.methods.SSL` | `(*, evaluation_batch_size=None, num_layers=None, base_filters=None, latent_dim=None, dropout=None, kernel_size=None, weight_decay=None, early_stopping=None, pretrain_epochs=None, pretrain_lr=None, pretrain_weight_decay=None, max_grad_norm=None, scheduler_factor=None, scheduler_patience=None, scheduler_min_lr=None, epochs=None, batch_size=None, learning_rate=None, lr=None, seed=0, device=None, window_size=None, feature_extractor=None, encoder=None, projector='original', regressor=None, fine_tuning=None)` |
| `rulforge.methods.Siamese` | `(*, evaluation_batch_size=None, early_stopping=None, lambda_pen=None, max_grad_norm=None, embed_dim=None, hidden_dim=None, kernel_size=None, dropout=None, scheduler_factor=None, scheduler_patience=None, scheduler_min_lr=None, epochs=None, batch_size=None, learning_rate=None, lr=None, seed=0, device=None, window_size=None, feature_extractor=None, encoder='original', projector='original', regressor='original')` |
| `rulforge.methods.Similarity` | `(*, evaluation_batch_size=None, omega_1=None, omega_2=None, min_dim=None, reduction_factor=None, max_heads=None, dropout=None, alpha=None, delta_T=None, lam=None, gamma=None, top_k=None, epochs=None, batch_size=None, learning_rate=None, lr=None, seed=0, device=None, window_size=None, feature_extractor=None, autoencoder=None, encoder='original', projector='original', regressor='original', decoder='original', time_step=None, variance_penalty=None, reconstruction_weight=None, supervision_weight=None, architecture=None)` |
| `rulforge.methods.StatisticalPseudoLabels` | `(*, evaluation_batch_size=None, teacher_epochs=None, teacher_lr=None, alpha=None, teacher_hidden_dim=None, teacher_num_layers=None, dense_dim=None, student_hidden_dim=None, student_num_layers=None, exponential_smoothing=None, smoothing_span=None, batch_size=None, learning_rate=None, lr=None, seed=0, device=None, window_size=None, feature_extractor=None, encoder='original', projector='original', regressor='original', teacher_encoder='original', teacher_projector='original', teacher_regressor='original')` |
| `rulforge.methods.USL` | `(*, evaluation_batch_size=None, h1=None, h2=None, d1=None, d2=None, dropout=None, pretrain_epochs=None, alpha_A=None, target_ratio=None, beta_huber=None, pretrain_patience=None, early_stopping=None, regression_lr=None, alpha_E=None, max_grad_norm=None, ewc_clip=None, epochs=None, batch_size=None, learning_rate=None, lr=None, seed=0, device=None, window_size=None, feature_extractor=None, encoder='original', projector='original', regressor='original', first_lstm_hidden_dim=None, second_lstm_hidden_dim=None, first_dense_dim=None, second_dense_dim=None, anchor_weight=None)` |
| `rulforge.methods.WeibullRUL` | `(*, epochs, batch_size, learning_rate=None, lr=None, encoder='lstm', projector='original', head=None, representation_size=None, feature_extractor=None, window_size=None, bins=None, optimizer=None, seed=0, device=None)` |
| `torch.nn.BCEWithLogitsLoss` | `(weight=None, size_average=None, reduce=None, reduction='mean', pos_weight=None)` |
