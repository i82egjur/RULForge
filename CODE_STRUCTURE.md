# RULForge code structure

## Architectural overview

RULForge estimates remaining useful life (RUL) from ordered sensor windows or trajectories. The `rulforge.models` façade exports estimator classes with `fit`, `predict` and checkpoint methods. Most estimators resolve geometry, preprocessing and their network at fit time. The survival estimators use their own fitted wrapper and event-time trainer.

`architectures` contains reusable encoders, projectors, decoders, readouts and layer utilities. `models` owns method-specific networks and assemblies, including the shared graph backbones and graph layers. `configs` supplies the JSON-backed defaults for preset-based estimators. `data` aligns windows, targets and censoring, then constructs method-specific batches. `core` supplies numerical, device and seed helpers.

`learning` defines which stages, objectives and transfers each method uses. `training` executes those stages, handles optimization and checkpointing, and owns the adversarial and survival loops. `losses` provides differentiable mathematical objectives. `inference` runs fitted networks, converts forecasts to original units and constructs distributions or reference-based forecasts. `evaluation` scores aligned observations, predictions and representations using its own metric contracts.

## Complete package tree

```text
rulforge/ — Tools for estimating remaining useful life.
├── architectures/ — Predefined neural architectures for remaining useful life estimation.
│   ├── components/ — Reusable neural layers and convenience imports for representation projectors.
│   │   ├── __init__.py — Reusable neural layers and convenience imports for representation projectors.
│   │   ├── convolution_geometry.py — Compute padding and length for temporal convolutions.
│   │   ├── dense_layers.py — Assemble ordered affine, activation and dropout layers.
│   │   ├── distributions.py — Shared neural parameterization of Gaussian distributions.
│   │   ├── dropout_1d.py — Drop whole input channels independently during training.
│   │   ├── flipout.py — Linear layers with Flipout perturbations and Gaussian weight posteriors.
│   │   ├── gelu.py — Dense layer construction and tensor activations shared by neural components.
│   │   ├── initialization.py — PyTorch 1.0.1 primitives for the CeRULEo Keras catalog ports.
│   │   └── multi_head_attention.py — Attend over sequence positions with a configurable number of heads.
│   ├── decoders/ — Neural decoders for reconstructing sequences from latent representations.
│   │   ├── attention/ — Attention components.
│   │   │   ├── __init__.py — Attention components.
│   │   │   └── masked_attention.py — Mirrored attention decoder for the supervised health indicator.
│   │   ├── convolutional/ — Convolutional components.
│   │   │   ├── __init__.py — Convolutional components.
│   │   │   ├── cnn.py — Transposed-convolution decoder for sensor-window reconstruction.
│   │   │   ├── conditional.py — Conditional generation in the discriminator input feature space.
│   │   │   └── unflatten.py — Reshape and channel-dropout layers for convolutional networks.
│   │   ├── dense/ — Dense components.
│   │   │   ├── __init__.py — Dense components.
│   │   │   └── sequence_mlp.py — Time-distributed dense reconstruction of sensor sequences.
│   │   ├── recurrent/ — Recurrent components.
│   │   │   ├── seq2seq/ — Seq2seq.
│   │   │   │   ├── __init__.py — Seq2seq.
│   │   │   │   ├── additive_attention.py — Additive attention for the recurrent sequence decoder.
│   │   │   │   └── seq2seq.py — Decode recurrent states and attention context to a RUL readout.
│   │   │   ├── __init__.py — Recurrent components.
│   │   │   ├── attention.py — Recurrent decoders for reconstruction and sequence-to-sequence regression.
│   │   │   └── koopman.py — Decode Koopman observables into a sensor sequence.
│   │   ├── __init__.py — Neural decoders for reconstructing sequences from latent representations.
│   │   └── base.py — Decode a declared representation into the declared output.
│   ├── encoders/ — Neural encoders for mapping sensor windows to latent representations.
│   │   ├── attention/ — Attention components.
│   │   │   ├── transformer/ — Transformer components.
│   │   │   │   ├── components/ — Implementation components.
│   │   │   │   │   ├── __init__.py — Implementation components.
│   │   │   │   │   ├── encoder.py — Stack transformer blocks over an input embedding sequence.
│   │   │   │   │   ├── encoder_layer.py — Define the Layers.
│   │   │   │   │   ├── feed_forward.py — Two affine layers with a ReLU, dropout and a normalized residual.
│   │   │   │   │   ├── gating.py — Weight and combine embedded transformer streams.
│   │   │   │   │   ├── multi_head_attention.py — Multi-head projection, attention and residual normalization.
│   │   │   │   │   ├── positional_encoding.py — Add fixed sinusoidal encodings to sequence embeddings.
│   │   │   │   │   └── scaled_dot_product.py — Scaled dot-product attention with optional masking and dropout.
│   │   │   │   ├── __init__.py — Transformer components.
│   │   │   │   └── gated.py — Encode sensor sequences using convolutional gating and temporal self-attention.
│   │   │   ├── __init__.py — Attention components.
│   │   │   └── masked_attention.py — Attention encoder for the trajectory health indicator.
│   │   ├── components/ — Implementation components.
│   │   │   ├── __init__.py — Implementation components.
│   │   │   ├── batch_norm.py — Normalize axis 1 using Keras population moments and running statistics.
│   │   │   ├── feature_sequential.py — An ordered preset stack with a boundary before its output readout.
│   │   │   ├── lstm.py — Run a Keras-layout LSTM with a single bias vector per direction.
│   │   │   ├── native_lstm.py — Shared batch-first LSTM construction and sequence processing.
│   │   │   ├── same_conv_1d.py — Apply stride-one SAME convolution to (batch, channels, time).
│   │   │   ├── same_conv_2d.py — Apply stride-one SAME convolution to (batch, channels, height, width).
│   │   │   ├── temporal_channels.py — Transpose time and channel axes of a three-dimensional tensor.
│   │   │   ├── window_encoder.py — Shared validation and hidden layers for fixed-window encoders.
│   │   │   └── window_shape.py — Require a nonempty tensor with the configured (time, channels) axes.
│   │   ├── convolutional/ — Convolutional components.
│   │   │   ├── components/ — Implementation components.
│   │   │   │   ├── __init__.py — Implementation components.
│   │   │   │   ├── expand_filter.py — Add the singleton filter axis to (batch, time, sensors).
│   │   │   │   ├── inception_branches.py — Parallel branches shared by the temporal Inception variants.
│   │   │   │   ├── temporal_convolution_layers.py — Construct per-sensor temporal layers for the convolutional encoders.
│   │   │   │   └── window_conv2d.py — Shared convolution and readout assembly for fixed-window image encoders.
│   │   │   ├── inception_conv2d/ — Inception conv2d.
│   │   │   │   ├── __init__.py — Inception conv2d.
│   │   │   │   ├── inception_block.py — Parallel temporal convolution and pooling branches.
│   │   │   │   └── inception_conv2d.py — Fixed-window Inception encoder.
│   │   │   ├── inception_time/ — Inception time.
│   │   │   │   ├── __init__.py — Inception time.
│   │   │   │   ├── inception_module.py — Temporal CNN encoders using Keras layer semantics.
│   │   │   │   └── inception_residual.py — Implement the InceptionTime residual projection.
│   │   │   ├── __init__.py — Convolutional components.
│   │   │   ├── cnn.py — Convolutional encoders for fixed-length sensor windows.
│   │   │   ├── multiview.py — Project a window and concatenate convolutional views along time.
│   │   │   └── pooled_conv.py — Convolution and global average pooling for paired RUL regression.
│   │   ├── dense/ — Dense components.
│   │   │   └── __init__.py — Dense components.
│   │   ├── energy_based/ — Energy-based encoders.
│   │   │   ├── __init__.py — Energy-based encoders.
│   │   │   └── rbm.py — Convolutional restricted Boltzmann machines for filter pretraining.
│   │   ├── hybrid/ — Hybrid components.
│   │   │   ├── qdr/ — Qdr.
│   │   │   │   ├── __init__.py — Qdr.
│   │   │   │   ├── qdr.py — Temporal encoders for the QDR-RUL experiment and its matched controls.
│   │   │   │   └── reuploading_circuit.py — Differentiable TorchQuantum state-vector circuit with exact Z readout.
│   │   │   └── __init__.py — Hybrid components.
│   │   ├── probabilistic/ — Probabilistic components.
│   │   │   ├── bayesian_lstm/ — Bayesian lstm.
│   │   │   │   ├── __init__.py — Bayesian lstm.
│   │   │   │   ├── bayesian_lstm.py — Recurrent sequence encoder with a Flipout weight posterior.
│   │   │   │   └── bayesian_lstm_cell.py — LSTM cell with Flipout affine transforms for the four gates.
│   │   │   ├── __init__.py — Probabilistic components.
│   │   │   ├── dense_gaussian.py — Time-distributed dense feature extraction with diagonal Gaussian outputs.
│   │   │   ├── gaussian_recurrent.py — Recurrent encoders for diagonal Gaussian latents and temporal diffusion.
│   │   │   └── masked_gaussian.py — Keras-compatible masked bidirectional variational encoder.
│   │   ├── recurrent/ — Recurrent components.
│   │   │   ├── __init__.py — Recurrent components.
│   │   │   ├── attention_gru.py — Produce forward and backward GRU contexts for sequential latent inference.
│   │   │   ├── gru_layer.py — Bidirectional GRU with separate temporal attention in each direction.
│   │   │   ├── lstm.py — Recurrent encoders for deterministic RUL and contrastive learning.
│   │   │   ├── projected.py — Keras-layout recurrent encoders for time-major sensor windows.
│   │   │   └── stacked_lstm.py — Separate LSTM layers with optional dropout between their outputs.
│   │   ├── __init__.py — Neural encoders for mapping sensor windows to latent representations.
│   │   └── base.py — Encode model inputs into the declared representation.
│   ├── projector/ — Representation transformations between encoders and their consumers.
│   │   ├── __init__.py — Representation transformations between encoders and their consumers.
│   │   ├── attention.py — Learned pooling of encoder representations.
│   │   ├── base.py — Contract for native representation transformations.
│   │   ├── dense_layer.py — Dense representation and sequence projections.
│   │   ├── flatten.py — Flatten all nonbatch axes into one feature vector.
│   │   ├── gaussian.py — Map final-axis features to diagonal Gaussian or diffusion parameters.
│   │   ├── identity.py — Representation transformations between encoders and their consumers.
│   │   ├── last_state.py — Select the last recurrent layer's terminal state.
│   │   ├── last_step.py — Readouts of recurrent states and temporal feature sequences.
│   │   ├── latent_projection.py — Project latent states into observable Koopman coordinates.
│   │   ├── masked_lstm_output.py — Masked recurrence with states in batch order.
│   │   ├── pipeline.py — Compose representation transformations using declared component geometry.
│   │   ├── projection_head.py — Two-layer projection into the space used by a contrastive objective.
│   │   ├── sequence.py — Project a flat vector to a fixed time-by-channel sequence.
│   │   ├── sequence_kinds.py — List temporal representation kinds accepted by sequence projectors.
│   │   └── temporal_average.py — Average time over a channel-first map or batch-first sequence.
│   ├── regressors/ — Point, Gaussian, Bayesian and evidential prediction heads.
│   │   ├── deterministic/ — Deterministic components.
│   │   │   ├── mlp/ — Mlp.
│   │   │   │   ├── __init__.py — Mlp.
│   │   │   │   ├── mlp.py — Configurable dense readouts and the layouts used by published presets.
│   │   │   │   └── squeeze_output.py — Remove a singleton prediction column.
│   │   │   ├── __init__.py — Deterministic components.
│   │   │   ├── gru.py — Read a point RUL and representation from the final GRU state.
│   │   │   ├── least_squares.py — Fit the inference-time linear readout used by conditioned dynamics.
│   │   │   ├── linear.py — Construct the scalar affine operation used for point and masked readouts.
│   │   │   ├── lstm.py — Recurrent readouts for latent sequences.
│   │   │   └── sigmoid_column.py — Apply a sigmoid to a scalar affine readout.
│   │   ├── probabilistic/ — Probabilistic components.
│   │   │   ├── __init__.py — Probabilistic components.
│   │   │   ├── affine_moments.py — Predict RUL or propagate diagonal Gaussian moments through an affine readout.
│   │   │   ├── bayesian.py — Gaussian prediction using Flipout dense layers.
│   │   │   ├── evidential.py — NIG parameterization used in evidential SRGAN.
│   │   │   ├── gaussian.py — Gaussian outputs and moment propagation through a regression head.
│   │   │   └── positive_gaussian.py — Predict positive Gaussian location and scale from a single affine readout.
│   │   ├── survival/ — Survival.
│   │   │   ├── __init__.py — Survival.
│   │   │   ├── survival_head.py — Readout from a vector representation to raw survival outputs.
│   │   │   └── weibull_ph.py — Parametric proportional hazards with a shared Weibull baseline.
│   │   ├── __init__.py — Point, Gaussian, Bayesian and evidential prediction heads.
│   │   └── base.py — Map a declared input representation to the declared prediction.
│   ├── __init__.py — Predefined neural architectures for remaining useful life estimation.
│   ├── catalog.py — Describe the input and output contracts of the architecture factories.
│   └── registry.py — Factories for independently initialized neural components.
├── configs/ — Load and validate RUL model configurations.
│   ├── __init__.py — Load and validate RUL model configurations.
│   ├── _model_names.py — Resolve public families and variants to their original configuration files.
│   ├── model_configuration.py — Load and validate RUL model configurations.
│   └── model_family.py — Named model family and its preset variants.
├── core/ — Shared runtime contracts and compatibility support.
│   ├── __init__.py — Shared runtime contracts and compatibility support.
│   ├── device.py — Resolve the device used by a RUL experiment.
│   ├── distances.py — Euclidean distances over the final feature axis.
│   └── tensors.py — Shape and target operations shared by training and forecasting.
├── data/ — Trajectory inputs and configurable bearing feature extraction.
│   ├── sampling/ — Construct methodology-specific batches from the existing dataset partitions.
│   │   ├── gan/ — Gan.
│   │   │   ├── __init__.py — Gan.
│   │   │   ├── gan.py — Labelled failure windows and censored histories for adversarial training.
│   │   │   └── min_iterations_sampler.py — Sampler for min iterations batches.
│   │   ├── __init__.py — Construct methodology-specific batches from the existing dataset partitions.
│   │   ├── contrastive_enhanced.py — Pair windows by elapsed steps for enhanced contrastive training.
│   │   ├── contrastive_loss.py — Within-trajectory contrastive pairs and labelled RUL windows.
│   │   ├── cvae.py — Sampling and data loaders for contrastive variational reconstruction.
│   │   ├── gnn_preprocess.py — Graph-window batches for supervised graph regression.
│   │   ├── koopman.py — Trajectory datasets and horizon targets for Koopman reconstruction.
│   │   ├── koopman_vae.py — Paired trajectory sampling for the stochastic Koopman model.
│   │   ├── loader_partitions.py — Construct methodology-specific batches from the existing dataset partitions.
│   │   ├── lstm.py — Supervised loaders shared by LSTM, attention and other point regressors.
│   │   ├── preprocessing_similarity.py — Windowed data and health-indicator targets for matching trajectories.
│   │   ├── rbm.py — Within-trajectory window pairs for convolutional pretraining.
│   │   ├── registry.py — Choose the trajectory sampling and batch preparation path.
│   │   ├── rvae.py — Window and censoring loaders for recurrent variational training.
│   │   ├── sam_svae.py — Sequence loaders for labelled and unlabelled latent-state training.
│   │   ├── siamese.py — Sampling of endpoint pairs from the same degradation trajectory.
│   │   └── temporal_loss.py — RUL observations with explicit event metadata and physical time units.
│   ├── __init__.py — Trajectory inputs and configurable bearing feature extraction.
│   ├── _inputs.py — Normalize public array inputs while retaining trajectory boundaries.
│   ├── features.py — Name-selected, channel-independent features of time-domain patches.
│   ├── partitions.py — Pre-windowed, ordered trajectories supplied by the dataset readers.
│   ├── survival.py — Observed endpoint targets aligned to chronological sensor windows.
│   ├── trajectory_metadata.py — Optional IDs and per-window metadata, ordered like the sensor trajectories.
│   ├── trajectory_windows.py — Window raw trajectories and align labels at window endpoints.
│   └── windows.py — Operations on pre-windowed run-to-failure data.
├── evaluation/ — Shared RUL evaluation.
│   ├── metrics/ — Metrics for point, probabilistic, representation and survival forecasts.
│   │   ├── __init__.py — Metrics for point, probabilistic, representation and survival forecasts.
│   │   ├── deterministic.py — Point prediction metrics in the original units of the targets.
│   │   ├── probabilistic.py — Scoring rules and interval diagnostics for native predictive formats.
│   │   ├── representation.py — Numerical diagnostics for temporal latent representations.
│   │   └── survival.py — Censor-aware metrics for fitted residual-lifetime distributions.
│   ├── __init__.py — Shared RUL evaluation.
│   ├── catalog.py — Metadata derived from the unified evaluator's execution registry.
│   ├── evaluator.py — Validate predictive inputs and run registered RUL metrics.
│   └── metric.py — Definition of a registered evaluation metric.
├── inference/ — Inference components.
│   ├── prediction/ — Prediction.
│   │   ├── __init__.py — Prediction.
│   │   ├── loader.py — Prepare prediction data without rebuilding or resampling training streams.
│   │   └── prediction.py — Collect forecasts and associated representations from fitted models.
│   ├── __init__.py — Inference components.
│   ├── distributions.py — Summarize predictive distributions and construct central intervals.
│   ├── ensemble.py — Predictive uncertainty from independent Gaussian regressors.
│   ├── modes.py — Temporarily control model evaluation and dropout flags.
│   ├── similarity.py — Health-indicator extraction and similarity-based RUL estimation.
│   └── survival.py — Interpret native survival head outputs in original time units.
├── learning/ — Learning components.
│   ├── plans/ — Plans components.
│   │   ├── reconstruction/ — Reconstruction.
│   │   │   ├── components/ — Implementation components.
│   │   │   │   ├── __init__.py — Implementation components.
│   │   │   │   ├── labelled_and_unlabelled.py — Iterate labelled and unlabelled sequence batches together.
│   │   │   │   └── rolling_validation_stop.py — The KIDM preset compares to the preceding patience-sized score window.
│   │   │   ├── __init__.py — Reconstruction.
│   │   │   └── reconstruction.py — Reconstruction stages with optional supervised readouts.
│   │   ├── __init__.py — Plans components.
│   │   ├── dynamics.py — Fit explicit latent transitions, optionally alongside downstream RUL.
│   │   ├── energy_pretraining.py — Energy-model pretraining and transfer to a supervised predictor.
│   │   ├── paired_reconstruction.py — Create paired CNN pretraining and supervised transfer stages.
│   │   ├── relational.py — Training on paired observations and other relations.
│   │   ├── supervised.py — Stage plans and validation objectives for supervised trainers.
│   │   └── weight_uncertainty.py — Supervised stages for conditional-Gaussian weight uncertainty models.
│   ├── __init__.py — Learning components.
│   └── protocols.py — Data, objectives, stage order and transfer rules for learning protocols.
├── losses/ — Differentiable objectives and discovery for RUL training.
│   ├── pretraining/ — Pretraining components.
│   │   ├── __init__.py — Pretraining components.
│   │   ├── composite.py — Combine weighted objectives over selected subsets of a batch.
│   │   ├── contrastive.py — Supervised contrastive regression on paired views of sensor windows.
│   │   ├── dynamics.py — Score Koopman observable consistency.
│   │   ├── energy.py — Compute the contrastive-divergence objective for RBM pretraining.
│   │   ├── paired.py — Objectives with paired predictions or multiple differently shaped inputs.
│   │   ├── temporal.py — Distributional losses for within-trajectory temporal displacement.
│   │   └── variational.py — Objectives for variational reconstruction and probabilistic prediction.
│   ├── regression/ — Regression components.
│   │   ├── __init__.py — Regression components.
│   │   ├── censored_adversarial.py — Evidential regression and censored-trajectory GAN objectives.
│   │   ├── crps.py — Continuous ranked probability scores.
│   │   ├── evidential.py — Score Normal–Inverse-Gamma predictions with an evidence penalty.
│   │   ├── mae.py — Mean absolute error with explicit shape validation.
│   │   ├── nll.py — Negative log likelihood for Gaussian forecasts and Gaussian mixtures.
│   │   ├── normal.py — Shape contract shared by elementwise Gaussian training scores.
│   │   ├── sample_score.py — Compatibility import for empirical CRPS.
│   │   ├── smooth_l1.py — The enhanced trainer's beta-scaled Huber objective.
│   │   └── squared_error.py — Squared residual scores for point, reconstruction and sampled forecasts.
│   ├── regularization/ — Regularization components.
│   │   ├── __init__.py — Regularization components.
│   │   ├── gaussian.py — KL terms for variational latents, sampled embeddings and weight posteriors.
│   │   └── penalties.py — Graph, parameter and weight penalties for training objectives.
│   ├── survival/ — Likelihoods and time-grid operations for censored survival models.
│   │   ├── __init__.py — Likelihoods and time-grid operations for censored survival models.
│   │   ├── cox.py — Evaluate the linear time-varying log risk on broadcast-compatible inputs.
│   │   ├── discrete.py — Stable inclusive prefix log-sum-exp along axis zero.
│   │   └── weibull.py — Right-censored event-time objectives, in native PyTorch.
│   ├── __init__.py — Differentiable objectives and discovery for RUL training.
│   ├── base.py — Contract shared by native PyTorch loss modules.
│   ├── catalog.py — Input contracts and stage placements for registered objectives.
│   └── registry.py — Registry for the RUL optimization objectives.
├── models/ — Public RUL methods with a shared fit and predict interface.
│   ├── adversarial/ — Adversarial RUL methods.
│   │   ├── gan/ — Gan.
│   │   │   ├── components/ — Implementation components.
│   │   │   │   ├── __init__.py — Implementation components.
│   │   │   │   ├── discriminator.py — Recurrent discriminator for conditional RUL generation.
│   │   │   │   └── gan_network.py — Bundle the suspension-history discriminator and conditional generator.
│   │   │   ├── __init__.py — Gan.
│   │   │   └── gan.py — SRGAN(-S) regression with optional handcrafted input features.
│   │   └── __init__.py — Adversarial RUL methods.
│   ├── bayesian/ — Bayesian RUL methods.
│   │   ├── bayesrul/ — Bayesrul.
│   │   │   ├── components/ — Implementation components.
│   │   │   │   ├── __init__.py — Implementation components.
│   │   │   │   ├── gaussian_rul.py — Conditional Gaussian regression for RUL.
│   │   │   │   ├── variational.py — Native variational affine operators for Gaussian and radial weight posteriors.
│   │   │   │   └── weight_posterior.py — One mean-field Gaussian or tensor-wise radial posterior event.
│   │   │   ├── __init__.py — Bayesrul.
│   │   │   └── bayesrul.py — Conditional Gaussian BayesRUL and its uncertainty variants.
│   │   ├── flipout_lstm/ — Flipout lstm.
│   │   │   ├── __init__.py — Flipout lstm.
│   │   │   ├── bayesian_network.py — Bayesian LSTM and Flipout readout for conditional Gaussian RUL prediction.
│   │   │   └── flipout_lstm.py — Flipout LSTM layers and Bayesian Gaussian RUL regression.
│   │   └── __init__.py — Bayesian RUL methods.
│   ├── contrastive/ — Contrastive RUL methods.
│   │   ├── siamese/ — Siamese.
│   │   │   ├── __init__.py — Siamese.
│   │   │   ├── siamese.py — Shared encoder and readout for paired RUL and RUL differences.
│   │   │   └── siamese_network.py — Share a convolutional encoder and RUL head between two observations.
│   │   ├── ssl/ — Ssl.
│   │   │   ├── __init__.py — Ssl.
│   │   │   ├── pair_encoder.py — Adapt window layouts for a shared paired encoder.
│   │   │   └── ssl.py — Learn CNN features from within-run time gaps, then regress on observed RUL.
│   │   ├── __init__.py — Contrastive RUL methods.
│   │   ├── cbhrl.py — Learn BiLSTM representations with RUL-supervised contrastive regression.
│   │   └── usl.py — Fit a labelled LSTM anchor and refine it with temporal pairs and EWC.
│   ├── direct_regression/ — Direct regression RUL methods.
│   │   ├── cnn/ — Cnn.
│   │   │   ├── __init__.py — Cnn.
│   │   │   ├── cnn.py — Direct convolutional point regression.
│   │   │   └── cnn_network.py — Predict point RUL with a convolutional sensor encoder and dense readout.
│   │   ├── graph/ — Spatial and temporal graph architectures for sensor-window regression.
│   │   │   ├── astgcnn/ — Astgcnn.
│   │   │   │   ├── components/ — Implementation components.
│   │   │   │   │   ├── __init__.py — Implementation components.
│   │   │   │   │   ├── gated_adjacency.py — Build a learned distance adjacency for adaptive temporal graph convolution.
│   │   │   │   │   └── graph_gate.py — Gate temporal convolution features using the original signal channels.
│   │   │   │   ├── __init__.py — Astgcnn.
│   │   │   │   ├── astgcnn.py — Adaptive spatial-temporal graph CNN for supervised RUL prediction.
│   │   │   │   └── model.py — Spatial and temporal graph architectures for sensor-window regression.
│   │   │   ├── components/ — Implementation components.
│   │   │   │   ├── __init__.py — Implementation components.
│   │   │   │   ├── attention_layer.py — Aggregate adjacent node features with learned attention.
│   │   │   │   ├── attention_network.py — Average independently parameterized graph attention heads.
│   │   │   │   ├── bidirectional_lstm.py — Run a bidirectional LSTM over per-node temporal features.
│   │   │   │   ├── chebyshev.py — Apply graph convolution over Chebyshev polynomial basis terms.
│   │   │   │   ├── chomp_1d.py — Graph constructions and layers shared by multiple RUL architectures.
│   │   │   │   ├── construction.py — Return pairwise cosine with the graph's requested norm and denominator floor.
│   │   │   │   ├── convolution.py — Project adjacency-aggregated node features.
│   │   │   │   ├── feature_graph.py — Adapt graph input axes and geometry to the configured feature extractor.
│   │   │   │   ├── message_passing.py — Project messages at each adjacency power and aggregate across depths.
│   │   │   │   └── temporal_conv_net.py — Stack causal dilated temporal convolutions.
│   │   │   ├── dvgtformer/ — Dvgtformer.
│   │   │   │   ├── components/ — Implementation components.
│   │   │   │   │   ├── __init__.py — Implementation components.
│   │   │   │   │   ├── graph_view_attention.py — Graph attention over the temporal or spatial view of a sensor window.
│   │   │   │   │   ├── spatial_view.py — Compatibility for the historical spatial graph-attention block.
│   │   │   │   │   └── temporal_view.py — Compatibility for the historical temporal graph-attention block.
│   │   │   │   ├── __init__.py — Dvgtformer.
│   │   │   │   ├── dvgtformer.py — Dual-view graph transformer for RUL.
│   │   │   │   └── model.py — DVGTformer graph RUL regression.
│   │   │   ├── fc_stgnn/ — Fc stgnn.
│   │   │   │   ├── components/ — Implementation components.
│   │   │   │   │   ├── __init__.py — Implementation components.
│   │   │   │   │   ├── conv_node_features.py — Encode time patches for connected spatial-temporal graph propagation.
│   │   │   │   │   ├── positional_encoding.py — Add sinusoidal positions along the patch sequence.
│   │   │   │   │   ├── spatiotemporal_message_pool.py — Aggregate and pool fully connected spatio-temporal neighborhoods.
│   │   │   │   │   └── window_adjacency.py — Learn a projection for dot-product adjacency.
│   │   │   │   ├── __init__.py — Fc stgnn.
│   │   │   │   ├── fc_stgnn.py — Fully connected spatial-temporal graph network for RUL.
│   │   │   │   └── model.py — FCSTGNN graph RUL regression.
│   │   │   ├── gru_cm/ — Gru cm.
│   │   │   │   ├── __init__.py — Gru cm.
│   │   │   │   ├── gru_cm.py — Graph recurrent unit with a correlation module for supervised RUL prediction.
│   │   │   │   ├── model.py — GRUCM graph RUL regression.
│   │   │   │   └── propagation_layer.py — Exchange learned messages between sensor features at each time step.
│   │   │   ├── hagcn/ — Hagcn.
│   │   │   │   ├── components/ — Implementation components.
│   │   │   │   │   ├── __init__.py — Implementation components.
│   │   │   │   │   ├── isomorphism_layer.py — Apply graph isomorphism aggregation and projection.
│   │   │   │   │   └── self_attention_pool.py — Score and retain a subset of nodes with regularized attention pooling.
│   │   │   │   ├── __init__.py — Hagcn.
│   │   │   │   ├── hagcn.py — Hierarchical attention graph convolutional network for supervised RUL prediction.
│   │   │   │   └── model.py — HAGCN graph RUL regression.
│   │   │   ├── hiercorrpool/ — Hiercorrpool.
│   │   │   │   ├── components/ — Implementation components.
│   │   │   │   │   ├── __init__.py — Implementation components.
│   │   │   │   │   ├── cluster_assignment.py — Predict soft cluster assignments from node features and their connectivity.
│   │   │   │   │   ├── hierarchical_pool.py — Pool a graph with a learned assignment matrix.
│   │   │   │   │   └── temporal_node_features.py — Encode sensor patches with the pooling model's convolutional stack.
│   │   │   │   ├── __init__.py — Hiercorrpool.
│   │   │   │   ├── hiercorrpool.py — Hierarchical correlation pooling for RUL.
│   │   │   │   └── model.py — HierCorrPool graph RUL regression.
│   │   │   ├── logo/ — Logo.
│   │   │   │   ├── __init__.py — Logo.
│   │   │   │   ├── graph_attention_block.py — Fuse local and global graph correlations using attention.
│   │   │   │   ├── logo.py — Local-global correlation fusion graph network for supervised RUL prediction.
│   │   │   │   └── model.py — LOGO graph RUL regression.
│   │   │   ├── rgcnu/ — Rgcnu.
│   │   │   │   ├── components/ — Implementation components.
│   │   │   │   │   ├── __init__.py — Implementation components.
│   │   │   │   │   ├── feature_fusion.py — Fuse temporal and sensor features for point and dispersion heads.
│   │   │   │   │   ├── learned_adjacency.py — Build trainable adjacency from projected sensor time series.
│   │   │   │   │   ├── spatial_correlation.py — Apply graph propagation to the spatial correlation representation.
│   │   │   │   │   └── temporal_dependency.py — Encode temporal dependencies with a recurrent layer.
│   │   │   │   ├── __init__.py — Rgcnu.
│   │   │   │   ├── model.py — RGCNU graph RUL regression.
│   │   │   │   └── rgcnu.py — Recurrent graph convolutional network with uncertainty estimation for supervised RUL prediction.
│   │   │   ├── st_conv/ — St conv.
│   │   │   │   ├── __init__.py — St conv.
│   │   │   │   ├── model.py — STConv graph RUL regression.
│   │   │   │   ├── st_conv.py — Spatio-temporal graph convolution for supervised RUL prediction.
│   │   │   │   └── temporal_convolution.py — Convolve and activate a channel-first time sequence.
│   │   │   ├── stagnn/ — Stagnn.
│   │   │   │   ├── __init__.py — Stagnn.
│   │   │   │   ├── model.py — STAGNN graph RUL regression.
│   │   │   │   ├── multi_head_temporal.py — Aggregate temporal encodings from multiple heads.
│   │   │   │   └── stagnn.py — Spatio-temporal adaptive graph neural network for supervised RUL prediction.
│   │   │   ├── __init__.py — Spatial and temporal graph architectures for sensor-window regression.
│   │   │   ├── stfa.py — Spatial-temporal feature-attention network for supervised RUL prediction.
│   │   │   ├── stfa_model.py — STFA graph RUL regression.
│   │   │   ├── stgnn.py — Spatio-temporal graph neural network for supervised RUL prediction.
│   │   │   └── stgnn_model.py — STGNN graph RUL regression.
│   │   ├── lstm/ — Lstm.
│   │   │   ├── __init__.py — Lstm.
│   │   │   ├── lstm.py — Direct recurrent point regression.
│   │   │   └── recurrent_network.py — Predict scalar RUL from stacked LSTM features.
│   │   ├── seq2seq/ — Seq2seq.
│   │   │   ├── components/ — Implementation components.
│   │   │   │   ├── __init__.py — Implementation components.
│   │   │   │   ├── self_concat_attention.py — Compute additive attention from concatenated keys and queries.
│   │   │   │   └── sequence_network.py — Implement the encoder decoder component.
│   │   │   ├── __init__.py — Seq2seq.
│   │   │   └── seq2seq.py — Sequence-to-sequence RUL prediction with feature and temporal attention.
│   │   ├── transformer/ — Transformer.
│   │   │   ├── __init__.py — Transformer.
│   │   │   ├── transformer.py — Gated temporal transformer and its RUL readout.
│   │   │   └── transformer_network.py — Predict RUL from gated transformer features.
│   │   ├── __init__.py — Direct regression RUL methods.
│   │   ├── _composition.py — Build an encoder and readout from a model preset.
│   │   ├── cnlstm.py — Direct regression RUL methods.
│   │   ├── inception.py — Inception-style temporal convolutional RUL regression.
│   │   └── multiview.py — Compose multiview convolution with a dense RUL readout.
│   ├── distillation/ — Distillation RUL methods.
│   │   ├── pseudo_labels/ — Pseudo labels.
│   │   │   ├── __init__.py — Pseudo labels.
│   │   │   ├── distillation_network.py — Compose a configurable recurrent encoder and point readout.
│   │   │   └── pseudo_labels.py — Recurrent teacher–student distillation for RUL.
│   │   └── __init__.py — Distillation RUL methods.
│   ├── energy_based/ — Energy based RUL methods.
│   │   ├── __init__.py — Energy based RUL methods.
│   │   └── rbm.py — Pretrain a convolutional RBM and transfer its filters to a supervised CNN.
│   ├── health_indicator/ — RUL estimation from health-indicator trajectories.
│   │   ├── __init__.py — RUL estimation from health-indicator trajectories.
│   │   └── similarity.py — RUL estimation by matching trajectories of learned health indicators.
│   ├── reconstruction/ — Autoencoders for RUL methods.
│   │   ├── cnn_autoencoder/ — Cnn autoencoder.
│   │   │   ├── __init__.py — Cnn autoencoder.
│   │   │   ├── cnn_autoencoder.py — Convolutional autoencoder used for paired pretraining.
│   │   │   └── cnn_autoencoder_network.py — Share a CNN encoder across reconstruction and optional domain discrimination.
│   │   ├── __init__.py — Autoencoders for RUL methods.
│   │   ├── attention_autoencoder.py — Learn a supervised health indicator with a self-attention autoencoder.
│   │   └── lstm_autoencoder.py — Recurrent autoencoder with a scalar health indicator at each time step.
│   ├── survival/ — Class-based time-to-event methods for RUL.
│   │   ├── __init__.py — Class-based time-to-event methods for RUL.
│   │   ├── base.py — Fit and predict interface shared by the survival RUL methods.
│   │   ├── cox_ph.py — Cox proportional hazards at one common landmark with a Breslow baseline.
│   │   ├── deephit.py — Single-event DeepHit with censored likelihood and comparable-pair ranking.
│   │   ├── discrete_weibull.py — Unit-interval Weibull time-to-event likelihood for integer durations.
│   │   └── weibull.py — Continuous Weibull time-to-event likelihood for residual life.
│   ├── temporal/ — Temporal RUL methods.
│   │   ├── kidm/ — Kidm.
│   │   │   ├── components/ — Implementation components.
│   │   │   │   ├── __init__.py — Implementation components.
│   │   │   │   ├── conditioned_operator.py — Map degradation controls to parameters for a Koopman operator.
│   │   │   │   └── kidm_network.py — Reconstruct sensor sequences and evolve learned degradation observables.
│   │   │   ├── __init__.py — Kidm.
│   │   │   └── kidm.py — Conditioned Koopman degradation dynamics and a latent RUL readout.
│   │   ├── koopman_vae/ — Koopman vae.
│   │   │   ├── components/ — Implementation components.
│   │   │   │   ├── __init__.py — Implementation components.
│   │   │   │   ├── koopman_operator.py — Trainable projections and conditioned operators for Koopman dynamics.
│   │   │   │   └── koopman_vae_network.py — Predict sampled RUL from stochastic Koopman observable trajectories.
│   │   │   ├── __init__.py — Koopman vae.
│   │   │   └── koopman_vae.py — Stochastic Koopman observables and sampled RUL regression.
│   │   ├── __init__.py — Temporal RUL methods.
│   │   └── diffusion.py — Temporal diffusion predictor and its Gaussian RUL readout.
│   ├── variational/ — Variational RUL methods.
│   │   ├── components/ — Implementation components.
│   │   │   ├── __init__.py — Implementation components.
│   │   │   └── recurrent_network.py — Predict RUL draws from recurrent Gaussian latents.
│   │   ├── cvae/ — Cvae.
│   │   │   ├── __init__.py — Cvae.
│   │   │   ├── conditional_network.py — Reconstruct with independent Gaussian branches and predict point RUL.
│   │   │   └── cvae.py — Conditional variational representation transfer for RUL.
│   │   ├── sam_svae/ — Sam svae.
│   │   │   ├── components/ — Implementation components.
│   │   │   │   ├── __init__.py — Implementation components.
│   │   │   │   ├── sequence_branch.py — A recurrent latent prior, posterior, and observation model.
│   │   │   │   └── sequence_network.py — Infer sequential Gaussian observations with supervised and auxiliary latent branches.
│   │   │   ├── __init__.py — Sam svae.
│   │   │   └── sam_svae.py — Sequential Gaussian latent states for semi-supervised RUL prediction.
│   │   ├── __init__.py — Variational RUL methods.
│   │   ├── rvae.py — Joint recurrent variational reconstruction and sampled RUL prediction.
│   │   └── rve.py — RVE with a masked recurrent encoder and sampled latent readout.
│   ├── __init__.py — Public RUL methods with a shared fit and predict interface.
│   ├── _fitting.py — Shared fit and prediction interface for predefined methods.
│   ├── _modular.py — Resolve and assemble the component predictor through the standard trainer.
│   ├── catalog.py — Predefined methodology metadata joined to live preset configuration.
│   ├── encoded_regressor.py — Compose an encoder and a head, with optional feature readout stages.
│   ├── encoder_readout.py — Use the raw feature boundary for an explicit projector selection.
│   └── rul_model.py — Shared prediction contracts and encoder/projector composition.
├── training/ — Composable training stages for RUL experiments.
│   ├── adversarial/ — Adversarial.
│   │   ├── __init__.py — Adversarial.
│   │   ├── adversarial.py — Censored GAN training with ordered discriminator and generator updates.
│   │   └── epoch_batches.py — Pair each labelled batch with a censored batch when available.
│   ├── strategies/ — Parameter selection, optimizer updates and methodology-specific batch construction.
│   │   ├── fine_tuning/ — Policy for selecting the trainable parameters during fine-tuning.
│   │   │   ├── __init__.py — Policy for selecting the trainable parameters during fine-tuning.
│   │   │   ├── contrastive_readout.py — Preserve the original head-only optimizer after encoder gradients are enabled.
│   │   │   ├── frozen.py — Freeze the encoder and optimize the downstream regressor.
│   │   │   ├── joint.py — Select parameters independently of the representation objective.
│   │   │   ├── parameter_selection.py — Enable selected modules and freeze designated modules.
│   │   │   ├── progressive.py — Release encoder blocks at their scheduled epochs.
│   │   │   ├── registry.py — Fine-tuning policies selectable by training presets.
│   │   │   └── scheduled_readout.py — Manage the configured staged readout schedule.
│   │   ├── optimization/ — Optimization policies for single, alternating and coordinated updates.
│   │   │   ├── __init__.py — Optimization policies for single, alternating and coordinated updates.
│   │   │   ├── alternating.py — Configure separate updates for the discriminator and generator.
│   │   │   ├── coordinated.py — Use a shared loss with independent optimizer settings and update order.
│   │   │   ├── optimizer_sequence.py — Perform one backward pass and step the supplied optimizers in order.
│   │   │   └── standard.py — Optimizer and scheduler factories and batch update policies.
│   │   └── __init__.py — Parameter selection, optimizer updates and methodology-specific batch construction.
│   ├── __init__.py — Composable training stages for RUL experiments.
│   ├── _assembly.py — Translate resolved presets into injected trainer components.
│   ├── base.py — Shared RUL training lifecycle and model state.
│   ├── checkpoint.py — Track early stopping and restore the best model weights.
│   ├── graph.py — Build graph models with their objectives, optimizers, and validation.
│   ├── stage.py — Describe one optimization stage in a trainer's execution plan.
│   ├── survival.py — Optimization and fitted state for the survival predictor family.
│   └── validation.py — Dataset-level scores used to select point-prediction checkpoints.
├── __init__.py — Tools for estimating remaining useful life.
├── __main__.py — List the models and reusable components available in RULForge.
└── catalog.py — Public discovery for independently selectable RULForge components.
```

## Methods

The component column lists constructor injection points. Rows with an integrated architecture expose model-specific scalar settings. Point forecasts are per eligible window unless the row indicates trajectory matching or terminal sequence prediction. See the canonical pages for input layout, fitting options, defaults and executable examples.

### Direct regression

| Class and documentation | Source | Public import path | Configurable components | Learning strategy | Prediction |
| --- | --- | --- | --- | --- | --- |
| [`AttentionLSTM`](docs/catalogs/models/lstm-attention.rst) | [`rulforge/models/direct_regression/seq2seq/seq2seq.py:33`](rulforge/models/direct_regression/seq2seq/seq2seq.py#L33) | `rulforge.models.AttentionLSTM` | `encoder`, `projector`, `regressor`, `decoder` | [regression](docs/training/protocols/supervised.rst) | point RUL |
| [`CNLSTM`](docs/catalogs/models/CNLSTM.rst) | [`rulforge/models/direct_regression/cnlstm.py:11`](rulforge/models/direct_regression/cnlstm.py#L11) | `rulforge.models.CNLSTM` | `encoder`, `projector`, `regressor` | [regression](docs/training/protocols/supervised.rst) | point RUL |
| [`CNN`](docs/catalogs/models/cnn-regression.rst) | [`rulforge/models/direct_regression/cnn/cnn.py:17`](rulforge/models/direct_regression/cnn/cnn.py#L17) | `rulforge.models.CNN` | `encoder`, `projector`, `regressor` | [regression](docs/training/protocols/supervised.rst) | point RUL |
| [`GCUTransformer`](docs/catalogs/models/gcu-transformer.rst) | [`rulforge/models/direct_regression/transformer/transformer.py:27`](rulforge/models/direct_regression/transformer/transformer.py#L27) | `rulforge.models.GCUTransformer` | `encoder`, `projector`, `regressor` | [regression](docs/training/protocols/supervised.rst) | point RUL |
| [`InceptionTime`](docs/catalogs/models/InceptionTime.rst) | [`rulforge/models/direct_regression/inception.py:9`](rulforge/models/direct_regression/inception.py#L9) | `rulforge.models.InceptionTime` | `encoder`, `projector`, `regressor` | [regression](docs/training/protocols/supervised.rst) | point RUL |
| [`LSTM`](docs/catalogs/models/stacked-lstm-mlp.rst) | [`rulforge/models/direct_regression/lstm/lstm.py:14`](rulforge/models/direct_regression/lstm/lstm.py#L14) | `rulforge.models.LSTM` | `encoder`, `projector`, `regressor` | [regression](docs/training/protocols/supervised.rst) | point RUL |
| [`MVCNN`](docs/catalogs/models/MVCNN.rst) | [`rulforge/models/direct_regression/multiview.py:21`](rulforge/models/direct_regression/multiview.py#L21) | `rulforge.models.MVCNN` | `encoder`, `projector`, `regressor` | [regression](docs/training/protocols/supervised.rst) | point RUL |

### Graph-based direct regression

| Class and documentation | Source | Public import path | Configurable components | Learning strategy | Prediction |
| --- | --- | --- | --- | --- | --- |
| [`ASTGCNN`](docs/catalogs/models/ASTGCNN.rst) | [`rulforge/models/direct_regression/graph/astgcnn/model.py:11`](rulforge/models/direct_regression/graph/astgcnn/model.py#L11) | `rulforge.models.ASTGCNN` | `projector`, `regressor` | [regression](docs/training/protocols/graph_regression.rst) | point RUL |
| [`DVGTformer`](docs/catalogs/models/DVGTformer.rst) | [`rulforge/models/direct_regression/graph/dvgtformer/model.py:9`](rulforge/models/direct_regression/graph/dvgtformer/model.py#L9) | `rulforge.models.DVGTformer` | Integrated | [regression](docs/training/protocols/graph_regression.rst) | point RUL |
| [`FCSTGNN`](docs/catalogs/models/FC_STGNN.rst) | [`rulforge/models/direct_regression/graph/fc_stgnn/model.py:9`](rulforge/models/direct_regression/graph/fc_stgnn/model.py#L9) | `rulforge.models.FCSTGNN` | Integrated | [regression](docs/training/protocols/graph_regression.rst) | point RUL |
| [`GRUCM`](docs/catalogs/models/GRU_CM.rst) | [`rulforge/models/direct_regression/graph/gru_cm/model.py:9`](rulforge/models/direct_regression/graph/gru_cm/model.py#L9) | `rulforge.models.GRUCM` | Integrated | [regression](docs/training/protocols/graph_regression.rst) | point RUL |
| [`HAGCN`](docs/catalogs/models/HAGCN.rst) | [`rulforge/models/direct_regression/graph/hagcn/model.py:9`](rulforge/models/direct_regression/graph/hagcn/model.py#L9) | `rulforge.models.HAGCN` | Integrated | [regression](docs/training/protocols/graph_regression.rst) | point RUL |
| [`HierCorrPool`](docs/catalogs/models/HierCorrPool.rst) | [`rulforge/models/direct_regression/graph/hiercorrpool/model.py:9`](rulforge/models/direct_regression/graph/hiercorrpool/model.py#L9) | `rulforge.models.HierCorrPool` | Integrated | [regression](docs/training/protocols/graph_regression.rst) | point RUL |
| [`LOGO`](docs/catalogs/models/LOGO.rst) | [`rulforge/models/direct_regression/graph/logo/model.py:9`](rulforge/models/direct_regression/graph/logo/model.py#L9) | `rulforge.models.LOGO` | Integrated | [regression](docs/training/protocols/graph_regression.rst) | point RUL |
| [`RGCNU`](docs/catalogs/models/RGCNU.rst) | [`rulforge/models/direct_regression/graph/rgcnu/model.py:9`](rulforge/models/direct_regression/graph/rgcnu/model.py#L9) | `rulforge.models.RGCNU` | Integrated | [regression](docs/training/protocols/graph_regression.rst) | point RUL |
| [`STAGNN`](docs/catalogs/models/STAGNN.rst) | [`rulforge/models/direct_regression/graph/stagnn/model.py:9`](rulforge/models/direct_regression/graph/stagnn/model.py#L9) | `rulforge.models.STAGNN` | Integrated | [regression](docs/training/protocols/graph_regression.rst) | point RUL |
| [`STConv`](docs/catalogs/models/ST_Conv.rst) | [`rulforge/models/direct_regression/graph/st_conv/model.py:9`](rulforge/models/direct_regression/graph/st_conv/model.py#L9) | `rulforge.models.STConv` | Integrated | [regression](docs/training/protocols/graph_regression.rst) | point RUL |
| [`STFA`](docs/catalogs/models/STFA.rst) | [`rulforge/models/direct_regression/graph/stfa_model.py:9`](rulforge/models/direct_regression/graph/stfa_model.py#L9) | `rulforge.models.STFA` | Integrated | [regression](docs/training/protocols/graph_regression.rst) | point RUL |
| [`STGNN`](docs/catalogs/models/STGNN.rst) | [`rulforge/models/direct_regression/graph/stgnn_model.py:9`](rulforge/models/direct_regression/graph/stgnn_model.py#L9) | `rulforge.models.STGNN` | Integrated | [regression](docs/training/protocols/graph_regression.rst) | point RUL |

### Bayesian and Gaussian regression

| Class and documentation | Source | Public import path | Configurable components | Learning strategy | Prediction |
| --- | --- | --- | --- | --- | --- |
| [`BayesianLSTM`](docs/catalogs/models/bayesian_lstm.rst) | [`rulforge/models/bayesian/flipout_lstm/flipout_lstm.py:37`](rulforge/models/bayesian/flipout_lstm/flipout_lstm.py#L37) | `rulforge.models.BayesianLSTM` | `encoder`, `projector`, `regressor` | [regression](docs/training/protocols/weight_posterior_regression.rst) | Gaussian mixture from Flipout weight draws |
| [`BayesRUL`](docs/catalogs/models/bayesrul.rst) | [`rulforge/models/bayesian/bayesrul/bayesrul.py:10`](rulforge/models/bayesian/bayesrul/bayesrul.py#L10) | `rulforge.models.BayesRUL` | `encoder`, `projector`, `regressor` | [deterministic_pretraining (optional) → gaussian_regression or member_*](docs/training/protocols/conditional_gaussian_regression.rst) | single Gaussian RUL or Gaussian mixture RUL with uncertainty decomposition |

### Contrastive, temporal-pair and Siamese learning

| Class and documentation | Source | Public import path | Configurable components | Learning strategy | Prediction |
| --- | --- | --- | --- | --- | --- |
| [`CBHRL`](docs/catalogs/models/contrastive_loss.rst) | [`rulforge/models/contrastive/cbhrl.py:12`](rulforge/models/contrastive/cbhrl.py#L12) | `rulforge.models.CBHRL` | `encoder`, `projector`, `regressor` | [contrastive_views → regression](docs/training/protocols/target_distance_contrastive.rst), `contrastive_readout` | point RUL |
| [`Siamese`](docs/catalogs/models/siamese.rst) | [`rulforge/models/contrastive/siamese/siamese.py:29`](rulforge/models/contrastive/siamese/siamese.py#L29) | `rulforge.models.Siamese` | `encoder`, `projector`, `regressor` | [paired_regression](docs/training/protocols/paired_regression.rst) | point RUL |
| [`SSL`](docs/catalogs/models/ssl.rst) | [`rulforge/models/contrastive/ssl/ssl.py:10`](rulforge/models/contrastive/ssl/ssl.py#L10) | `rulforge.models.SSL` | `encoder`, `projector`, `regressor` | [pair_distance → regression](docs/training/protocols/pair_distance_pretraining.rst) | point RUL |
| [`USL`](docs/catalogs/models/contrastive_enhanced.rst) | [`rulforge/models/contrastive/usl.py:8`](rulforge/models/contrastive/usl.py#L8) | `rulforge.models.USL` | `encoder`, `projector`, `regressor` | [anchor_regression → pair_refinement](docs/training/protocols/anchor_pair_refinement.rst) | point RUL |

### Reconstruction-based learning

| Class and documentation | Source | Public import path | Configurable components | Learning strategy | Prediction |
| --- | --- | --- | --- | --- | --- |
| [`CNNAutoencoder`](docs/catalogs/models/cnn_autoencoder.rst) | [`rulforge/models/reconstruction/cnn_autoencoder/cnn_autoencoder.py:11`](rulforge/models/reconstruction/cnn_autoencoder/cnn_autoencoder.py#L11) | `rulforge.models.CNNAutoencoder` | `encoder`, `projector`, `regressor`, `decoder` | [reconstruction → regression](docs/training/protocols/paired_window_reconstruction.rst) | point RUL |

### Variational representation learning

| Class and documentation | Source | Public import path | Configurable components | Learning strategy | Prediction |
| --- | --- | --- | --- | --- | --- |
| [`CVAE`](docs/catalogs/models/cvae.rst) | [`rulforge/models/variational/cvae/cvae.py:13`](rulforge/models/variational/cvae/cvae.py#L13) | `rulforge.models.CVAE` | `encoder`, `projector`, `regressor`, `decoder` | [reconstruction → regression](docs/training/protocols/variational_reconstruction_transfer.rst), `selected` | point RUL |
| [`RVAE`](docs/catalogs/models/rvae.rst) | [`rulforge/models/variational/rvae.py:11`](rulforge/models/variational/rvae.py#L11) | `rulforge.models.RVAE` | `encoder`, `projector`, `regressor`, `decoder` | [joint_reconstruction](docs/training/protocols/joint_variational_reconstruction.rst) | empirical RUL draws |
| [`RVE`](docs/catalogs/models/rve.rst) | [`rulforge/models/variational/rve.py:13`](rulforge/models/variational/rve.py#L13) | `rulforge.models.RVE` | `encoder`, `projector`, `regressor` | [regression](docs/training/protocols/variational_readout.rst) | empirical RUL draws |
| [`SAMSVAE`](docs/catalogs/models/sam_svae.rst) | [`rulforge/models/variational/sam_svae/sam_svae.py:36`](rulforge/models/variational/sam_svae/sam_svae.py#L36) | `rulforge.models.SAMSVAE` | `encoder`, `projector`, `regressor`, `decoder` | [sequential_elbo](docs/training/protocols/sequential_variational.rst) | Gaussian RUL at the terminal sequence step |

### Latent dynamics

| Class and documentation | Source | Public import path | Configurable components | Learning strategy | Prediction |
| --- | --- | --- | --- | --- | --- |
| [`KIDM`](docs/catalogs/models/kidm.rst) | [`rulforge/models/temporal/kidm/kidm.py:37`](rulforge/models/temporal/kidm/kidm.py#L37) | `rulforge.models.KIDM` | `encoder`, `projector`, `decoder` | [reconstruction](docs/training/protocols/conditioned_dynamics_reconstruction.rst) | point RUL from a fitted latent readout |
| [`KoopmanVAE`](docs/catalogs/models/koopman_vae.rst) | [`rulforge/models/temporal/koopman_vae/koopman_vae.py:39`](rulforge/models/temporal/koopman_vae/koopman_vae.py#L39) | `rulforge.models.KoopmanVAE` | `encoder`, `projector`, `regressor`, `observable_projector` | [latent_transition](docs/training/protocols/variational_latent_dynamics.rst) | empirical RUL draws |

### Energy-based pretraining

| Class and documentation | Source | Public import path | Configurable components | Learning strategy | Prediction |
| --- | --- | --- | --- | --- | --- |
| [`RBM`](docs/catalogs/models/rbm.rst) | [`rulforge/models/energy_based/rbm.py:10`](rulforge/models/energy_based/rbm.py#L10) | `rulforge.models.RBM` | `encoder`, `projector`, `regressor` | [contrastive_divergence → regression](docs/training/protocols/contrastive_divergence.rst) | point RUL |

### Adversarial learning

| Class and documentation | Source | Public import path | Configurable components | Learning strategy | Prediction |
| --- | --- | --- | --- | --- | --- |
| [`SRGAN`](docs/catalogs/models/gan.rst) | [`rulforge/models/adversarial/gan/gan.py:40`](rulforge/models/adversarial/gan/gan.py#L40) | `rulforge.models.SRGAN` | `encoder`, `projector`, `regressor`, `decoder` | [adversarial](docs/training/protocols/adversarial_censoring.rst) | point RUL |

### Pseudo-labelling and distillation

| Class and documentation | Source | Public import path | Configurable components | Learning strategy | Prediction |
| --- | --- | --- | --- | --- | --- |
| [`StatisticalPseudoLabels`](docs/catalogs/models/statistical-pseudo-labels.rst) | [`rulforge/models/distillation/pseudo_labels/pseudo_labels.py:18`](rulforge/models/distillation/pseudo_labels/pseudo_labels.py#L18) | `rulforge.models.StatisticalPseudoLabels` | `encoder`, `projector`, `regressor`, `teacher_encoder`, `teacher_regressor` | [teacher → distillation](docs/training/protocols/supervised_distillation.rst) | point RUL |

### Health-indicator similarity

| Class and documentation | Source | Public import path | Configurable components | Learning strategy | Prediction |
| --- | --- | --- | --- | --- | --- |
| [`Similarity`](docs/catalogs/models/similarity.rst) | [`rulforge/models/health_indicator/similarity.py:20`](rulforge/models/health_indicator/similarity.py#L20) | `rulforge.models.Similarity` | `autoencoder`, `encoder`, `projector`, `regressor`, `decoder` | [health_indicator](docs/training/protocols/health_indicator_reconstruction.rst) | point RUL from health-trajectory matching |

### Survival analysis

| Class and documentation | Source | Public import path | Configurable components | Learning strategy | Prediction |
| --- | --- | --- | --- | --- | --- |
| [`CoxPH`](docs/catalogs/models/cox_ph.rst) | [`rulforge/models/survival/cox_ph.py:5`](rulforge/models/survival/cox_ph.py#L5) | `rulforge.models.CoxPH` | `encoder`, `projector` | [survival](docs/training/protocols/survival_likelihood.rst) | residual survival distribution and point RUL |
| [`DeepHit`](docs/catalogs/models/deephit.rst) | [`rulforge/models/survival/deephit.py:7`](rulforge/models/survival/deephit.py#L7) | `rulforge.models.DeepHit` | `encoder`, `projector` | [survival](docs/training/protocols/survival_likelihood.rst) | residual survival distribution and point RUL |
| [`DiscreteWeibullRUL`](docs/catalogs/models/weibull_discrete.rst) | [`rulforge/models/survival/discrete_weibull.py:5`](rulforge/models/survival/discrete_weibull.py#L5) | `rulforge.models.DiscreteWeibullRUL` | `encoder`, `projector` | [survival](docs/training/protocols/survival_likelihood.rst) | residual survival distribution and point RUL |
| [`WeibullRUL`](docs/catalogs/models/weibull.rst) | [`rulforge/models/survival/weibull.py:5`](rulforge/models/survival/weibull.py#L5) | `rulforge.models.WeibullRUL` | `encoder`, `projector` | [survival](docs/training/protocols/survival_likelihood.rst) | residual survival distribution and point RUL |

## Components

Shared architectural components are grouped by the contracts they implement. Encoders produce latent features or recurrent states. Projectors adapt type, layout and width. Regressors return point, Gaussian, evidential or event-time parameters. Decoders reconstruct signals, generate feature windows or perform attention-based sequence decoding. `GaussianNet` serves both the head and decoder roles. The reconstruction namespace also exports sensor autoencoder modules for the similarity method.

- **Encoder (15)**. [`BayesianLSTM`](docs/architectures/encoders/bayesian_lstm.rst), [`CompactTemporalEncoder`](docs/architectures/encoders/qdr_temporal.rst), [`ConvolutionalRBM`](docs/architectures/encoders/convolutional_rbm.rst), [`DenseVariationalEncoder`](docs/architectures/encoders/variational_dense.rst), [`Encoder`](docs/architectures/encoders/convolutional.rst), [`GatedTransformerEncoder`](docs/architectures/encoders/gated_transformer.rst), [`GRUEncoder`](docs/architectures/encoders/gru.rst), [`Inception`](docs/architectures/encoders/inception_conv2d.rst), [`LSTMEncoder`](docs/architectures/encoders/lstm.rst), [`MaskedVariationalLSTM`](docs/architectures/encoders/masked_variational_lstm.rst), [`PooledConv`](docs/architectures/encoders/pooled_conv.rst), [`ProbabilisticLSTM`](docs/architectures/encoders/probabilistic_lstm.rst), [`SAMBiGRU`](docs/architectures/encoders/sam_bigru.rst), [`SimilarityEncoder`](docs/architectures/encoders/similarity_attention.rst), [`StackedLSTM`](docs/architectures/encoders/stacked_lstm.rst).
- **Decoder (7)**. [`AttentionDecoder`](docs/architectures/decoders/recurrent.rst), [`ConditionalGenerator`](docs/architectures/decoders/conditional_generator.rst), [`Decoder`](docs/architectures/decoders/convolutional.rst), [`KoopmanDecoder`](docs/architectures/decoders/koopman_lstm.rst), [`MLPDecoder`](docs/architectures/decoders/variational_mlp.rst), [`Seq2SeqDecoder`](docs/architectures/decoders/seq2seq_lstm.rst), [`SimilarityDecoder`](docs/architectures/decoders/similarity_attention.rst).
- **Regressor (12)**. [`AffineMomentHead`](docs/architectures/regressors/affine.rst), [`BayesianHead`](docs/architectures/regressors/bayesian_mlp.rst), [`EvidentialHead`](docs/architectures/regressors/evidential.rst), [`GaussianNet`](docs/architectures/regressors/gaussian_mlp.rst), [`GaussianRegressionHead`](docs/architectures/regressors/gaussian_linear.rst), [`GRUReadout`](docs/architectures/regressors/gru.rst), [`MLPHead`](docs/architectures/regressors/mlp.rst), [`PositiveGaussianHead`](docs/architectures/regressors/positive_gaussian.rst), [`RULRegressor`](docs/architectures/regressors/lstm_readout.rst), [`SigmoidColumnHead`](docs/architectures/regressors/sigmoid_linear.rst), [`SurvivalHead`](docs/architectures/regressors/survival_head.rst), [`WeibullPHHead`](docs/architectures/regressors/weibull_ph_head.rst).
- **Projector (13)**. [`DenseProjection`](docs/architectures/projectors/dense_projection.rst), [`Flatten`](docs/architectures/projectors/flatten.rst), [`GaussianProjection`](docs/architectures/projectors/gaussian_projection.rst), [`Identity`](docs/architectures/projectors/identity.rst), [`LastState`](docs/architectures/projectors/last_state.rst), [`LastStep`](docs/architectures/projectors/last_step.rst), [`LatentProjection`](docs/architectures/projectors/koopman_projection.rst), [`Linear`](docs/architectures/projectors/linear.rst), [`ProjectionHead`](docs/architectures/projectors/contrastive_projection.rst), [`ProjectorPipeline`](docs/architectures/projectors/pipeline.rst), [`SelfAttentionPooling`](docs/architectures/projectors/attention_pooling.rst), [`SequenceProjection`](docs/architectures/projectors/sequence_projection.rst), [`TemporalAverage`](docs/architectures/projectors/temporal_average.rst).
- **Reconstruction module (2)**. [`LSTMAutoencoder`](docs/catalogs/reconstruction/LSTMAutoencoder.rst), [`SMSAE`](docs/catalogs/reconstruction/SMSAE.rst).

Reusable internal layers include convolution geometry, dense layer assembly, initialization, attention, GELU, Flipout and layout adapters. The method packages own the GAN discriminator and network, BayesRUL weight posteriors, distillation teacher/student assembly, sequential VAE state branches and Koopman operators. Graph message passing and node pooling are shared inside the graph family. The CNLSTM, InceptionTime and MVCNN encoder selection names resolve integrated stacks. The linear and masked linear readouts reuse the same affine operation as the linear projector.

## Losses

A row counts one implementation. Several constructor flag combinations or named objective settings can select the same implementation. Consumers are derived from the estimator defaults and all BayesRUL variants, including validation objectives. Standalone objectives remain available as callable losses. PyTorch's BCE-with-logits is used directly for domain classification.

| Canonical loss | Source | Mathematical family and configurations | Principal estimator consumers |
| --- | --- | --- | --- |
| [`bayesian_gaussian`](docs/losses/regression/bayesian_gaussian.rst) | [`rulforge/losses/pretraining/variational.py`](rulforge/losses/pretraining/variational.py) | posterior. `bayesian_gaussian` (`kl_weight, reduction`) | `BayesianLSTM` |
| [`BCEWithLogitsLoss`](docs/losses/pretraining/bce_logits.rst) | PyTorch `torch.nn` | domain. `bce_logits` (`reduction`) | `CNNAutoencoder` |
| [`binary_survival_nll`](docs/losses/regression/binary_survival_nll.rst) | [`rulforge/losses/survival/discrete.py`](rulforge/losses/survival/discrete.py) | survival. `binary_survival_nll` | Standalone objective |
| [`cox_cc_nll`](docs/losses/regression/cox_cc_nll.rst) | [`rulforge/losses/survival/cox.py`](rulforge/losses/survival/cox.py) | survival. `cox_cc_nll` | Standalone objective |
| [`cox_ph_nll`](docs/losses/regression/cox_ph_nll.rst) | [`rulforge/losses/survival/cox.py`](rulforge/losses/survival/cox.py) | survival. `cox_ph_nll` | `CoxPH` |
| [`cox_time_nll`](docs/losses/regression/cox_time_nll.rst) | [`rulforge/losses/survival/cox.py`](rulforge/losses/survival/cox.py) | survival. `cox_time_nll` | Standalone objective |
| [`CRPSLoss`](docs/losses/regression/crps.rst) | [`rulforge/losses/regression/crps.py`](rulforge/losses/regression/crps.py) | samples, gaussian. `empirical_crps` (`fair, reduction`), `gaussian_crps` (`reduction, min_scale`) | `KoopmanVAE`, `RVAE` |
| [`deephit_ranking`](docs/losses/regression/deephit_ranking.rst) | [`rulforge/losses/survival/discrete.py`](rulforge/losses/survival/discrete.py) | survival. `deephit_ranking` (`sigma, block`) | `DeepHit` |
| [`discrete_nll`](docs/losses/regression/discrete_nll.rst) | [`rulforge/losses/survival/discrete.py`](rulforge/losses/survival/discrete.py) | survival. `discrete_nll` | `DeepHit` |
| [`evidential_nll`](docs/losses/regression/evidential_nll.rst) | [`rulforge/losses/regression/evidential.py`](rulforge/losses/regression/evidential.py) | evidential. `evidential_nll` (`regularization, eps`) | `SRGAN` |
| [`ewc_penalty`](docs/losses/regression/ewc.rst) | [`rulforge/losses/regularization/penalties.py`](rulforge/losses/regularization/penalties.py) | ewc. `ewc` | `USL` |
| [`gan_censored`](docs/losses/regression/gan_censored.rst) | [`rulforge/losses/regression/censored_adversarial.py`](rulforge/losses/regression/censored_adversarial.py) | censored. `gan_censored` (`failure_weight, censor_weight, matching_weight, generated_weight, epsilon`) | `SRGAN` |
| [`graph_smoothness`](docs/losses/regression/graph_smoothness.rst) | [`rulforge/losses/regularization/penalties.py`](rulforge/losses/regularization/penalties.py) | graph. `graph_smoothness` (`gamma`) | `LOGO` |
| [`koopman_consistency`](docs/losses/pretraining/koopman_consistency.rst) | [`rulforge/losses/pretraining/dynamics.py`](rulforge/losses/pretraining/dynamics.py) | koopman. `koopman_consistency` | `KoopmanVAE` |
| [`MAELoss`](docs/losses/pretraining/mae.rst) | [`rulforge/losses/regression/mae.py`](rulforge/losses/regression/mae.py) | point. `mae` (`reduction`) | `CNLSTM`, `InceptionTime`, `MVCNN` |
| [`negative_weight_elbo`](docs/losses/regression/negative_weight_elbo.rst) | [`rulforge/losses/pretraining/variational.py`](rulforge/losses/pretraining/variational.py) | weight elbo. `negative_weight_elbo` (`dataset_size, input_elements`) | `BayesRUL` |
| [`NLLLoss`](docs/losses/regression/nll.rst) | [`rulforge/losses/regression/nll.py`](rulforge/losses/regression/nll.py) | gaussian. `gaussian_nll` (`reduction, min_scale, full`) | `BayesRUL` |
| [`piecewise_nll`](docs/losses/regression/piecewise_nll.rst) | [`rulforge/losses/survival/discrete.py`](rulforge/losses/survival/discrete.py) | survival. `piecewise_nll` | Standalone objective |
| [`pooling_kl`](docs/losses/regression/kl_div.rst) | [`rulforge/losses/regularization/gaussian.py`](rulforge/losses/regularization/gaussian.py) | pool. `kl_div` (`reduction`) | `HAGCN` |
| [`rbm_contrastive_divergence`](docs/losses/pretraining/rbm_contrastive_divergence.rst) | [`rulforge/losses/pretraining/energy.py`](rulforge/losses/pretraining/energy.py) | rbm. `rbm_contrastive_divergence` | `RBM` |
| [`sampled_kl`](docs/losses/pretraining/sampled_kl.rst) | [`rulforge/losses/regularization/gaussian.py`](rulforge/losses/regularization/gaussian.py) | sampled kl. `sampled_kl` (`epsilon`) | `RVAE` |
| [`sequential_elbo`](docs/losses/pretraining/sequential_elbo.rst) | [`rulforge/losses/pretraining/variational.py`](rulforge/losses/pretraining/variational.py) | sequence. `sequential_elbo` (`kl_weight`) | `SAMSVAE` |
| [`siamese_mae`](docs/losses/regression/siamese_mae.rst) | [`rulforge/losses/pretraining/paired.py`](rulforge/losses/pretraining/paired.py) | siamese. `siamese_mae` (`weight`) | `Siamese` |
| [`similarity_reconstruction`](docs/losses/pretraining/similarity_reconstruction.rst) | [`rulforge/losses/pretraining/paired.py`](rulforge/losses/pretraining/paired.py) | similarity. `similarity_reconstruction` (`reconstruction_weight, supervision_weight`) | `Similarity` |
| [`SmoothL1Loss`](docs/losses/pretraining/smooth_l1.rst) | [`rulforge/losses/regression/smooth_l1.py`](rulforge/losses/regression/smooth_l1.py) | point. `smooth_l1` (`beta, reduction`) | `USL` |
| [`SquaredErrorLoss`](docs/losses/pretraining/squared_error.rst) | [`rulforge/losses/regression/squared_error.py`](rulforge/losses/regression/squared_error.py) | point, samples. `mse` (`reduction`), `norm_rmse` defaults `norm=True`, `rmse` (`epsilon`) defaults `root=True`, `sampled_rmse` (`epsilon`) defaults `sampled=True, epsilon=1e-08` | `ASTGCNN`, `AttentionLSTM`, `BayesRUL`, `BayesianLSTM`, `CBHRL`, `CNN`, `CNNAutoencoder`, `CVAE`, `DVGTformer`, `FCSTGNN`, `GCUTransformer`, `GRUCM`, `HAGCN`, `HierCorrPool`, `KIDM`, `KoopmanVAE`, `LOGO`, `LSTM`, `RBM`, `RGCNU`, `RVAE`, `SAMSVAE`, `SRGAN`, `SSL`, `STAGNN`, `STConv`, `STFA`, `STGNN`, `StatisticalPseudoLabels`, `USL` |
| [`standard_kl_scale`](docs/losses/pretraining/standard_kl_scale.rst) | [`rulforge/losses/regularization/gaussian.py`](rulforge/losses/regularization/gaussian.py) | scale kl. `standard_kl_scale` | `KoopmanVAE` |
| [`supcr_loss`](docs/losses/pretraining/supcr.rst) | [`rulforge/losses/pretraining/contrastive.py`](rulforge/losses/pretraining/contrastive.py) | supcr. `supcr` (`tau, normalize, squared`) | `CBHRL` |
| [`TemporalDisplacementCRPSLoss`](docs/losses/pretraining/temporal_displacement_crps.rst) | [`rulforge/losses/pretraining/temporal.py`](rulforge/losses/pretraining/temporal.py) | diffusion. `temporal_displacement_crps` (`latent_dim, eps, lambda_reg`) | Standalone objective |
| [`variational_mse`](docs/losses/pretraining/variational_mse.rst) | [`rulforge/losses/pretraining/variational.py`](rulforge/losses/pretraining/variational.py) | variational. `variational_mse` (`kl_weight, kl_dim`) | `CVAE`, `RVE` |
| [`weibull_nll`](docs/losses/regression/weibull_nll.rst) | [`rulforge/losses/survival/weibull.py`](rulforge/losses/survival/weibull.py) | survival. `weibull_nll` (`step`) | `DiscreteWeibullRUL`, `WeibullRUL` |

## Execution flow

```mermaid
flowchart LR
  A[External windows or trajectories] --> B[Construct estimator and call fit]
  B --> C[Align windows, labels and metadata]
  C --> D[Direct or joint objective]
  C --> E[Representation or teacher stage]
  C --> F[Event-time survival trainer]
  E --> G[Transfer, refine or fit the RUL readout]
  D --> H[Predict with fitted state]
  G --> H
  F --> H
  H --> I[Compare with aligned observations through Evaluator]
```

Direct regression fits a point readout and its feature pipeline jointly. Some variational methods fit latent and prediction objectives together. CVAE transfers and freezes its labelled encoder before the point stage. CNN pretraining methods transfer weights or reuse the fitted representation. CBHRL fits a separate head after contrastive training. StatisticalPseudoLabels fits a teacher before student distillation. GAN training alternates active networks. KIDM fits its least-squares readout from labelled reference observables, and Similarity retains reference health trajectories for matching. Survival methods use durations, event indicators and model-specific likelihoods, with cohort-aware prediction and censoring-aware evaluation.

### Training strategies

The public estimators use 20 learning protocols and share 10 documented parameter-selection or optimization classes. The protocol registry also contains internal plan implementations with no current public estimator using them: `diffusion_pretraining`, `window_reconstruction`.

- Parameter selection: `Frozen`, `Joint`, `ParameterSelection`, `Progressive`, `ReadoutAfterContrastive`, `ScheduledReadout`.
- Optimizer updates: `Alternating`, `Coordinated`, `OptimizerSequence`, `Standard`.

### Evaluation metrics

- **Deterministic**. [`rmse`](docs/metrics/rmse.rst), [`mse`](docs/metrics/mse.rst), [`mae`](docs/metrics/mae.rst), [`nasa_tolerance_accuracy`](docs/metrics/nasa_tolerance_accuracy.rst), [`nasa_score`](docs/metrics/nasa_score.rst), [`log_nasa_score`](docs/metrics/log_nasa_score.rst), [`phm2012_score`](docs/metrics/phm2012_score.rst).
- **Probabilistic**. [`rmsce`](docs/metrics/rmsce.rst), [`sharpness`](docs/metrics/sharpness.rst), [`bayesrul_nll`](docs/metrics/bayesrul_nll.rst), [`crps`](docs/metrics/crps.rst), [`nll`](docs/metrics/nll.rst), [`picp`](docs/metrics/picp.rst), [`mpiw`](docs/metrics/mpiw.rst), [`nmpiw`](docs/metrics/nmpiw.rst), [`reliability_score`](docs/metrics/reliability_score.rst), [`min_predictive_std`](docs/metrics/min_predictive_std.rst).
- **Event-time**. [`survival_concordance`](docs/metrics/survival_concordance.rst), [`integrated_brier_score`](docs/metrics/integrated_brier_score.rst).
- **Representation**. [`kruskal_stress`](docs/metrics/kruskal_stress.rst), [`temporal_reference_stress`](docs/metrics/temporal_reference_stress.rst), [`concordance_index`](docs/metrics/concordance_index.rst), [`trustworthiness`](docs/metrics/trustworthiness.rst), [`triplet_accuracy`](docs/metrics/triplet_accuracy.rst).

## External functionality

- [`benchmarks/datasets/`](benchmarks/datasets) loads benchmark data and applies dataset presets, splits and censoring. Its readers include C-MAPSS, N-CMAPSS, FEMTO, XJTU-SY and milling datasets.
- [`rul.py`](rul.py), [`tools/`](tools) and the benchmark scripts in [`scripts/`](scripts) run comparisons, profile feature extraction and check benchmark or reference implementations.
- [`experiments/quantum_rul/`](experiments/quantum_rul) holds experimental benchmark configurations, research code and results.
- [`docs/getting-started.rst`](docs/getting-started.rst) and the model pages contain user examples. [`scripts/_documentation_examples.py`](scripts/_documentation_examples.py) supplies generated examples.
- [`scripts/generate_model_catalog.py`](scripts/generate_model_catalog.py) builds the documentation inventory from the live API and reads maintained scientific text from [`docs/_science/`](docs/_science). Sphinx builds HTML with [`docs/conf.py`](docs/conf.py). [`scripts/validate_documentation.py`](scripts/validate_documentation.py) checks examples and the generated site.
- [`tests/`](tests) covers model, architecture, objective, training, input and evaluation behavior. [`setup.py`](setup.py) installs only the `rulforge` package tree and its declared JSON data.

## Code statistics

| Measure | Count | Counting convention |
| --- | ---: | --- |
| Python source files | 417 | Every `.py` under `rulforge/`, including package initializers. |
| Packages | 106 | Directories with an `__init__.py`, including `rulforge`. |
| Classes | 302 | AST class statements, including private and nested classes. Re-exports, imports and generated types add zero. |
| Public scientific methods | 40 | Estimator classes exported by `rulforge.models.__all__`. Constructor variants add zero. |
| Public architectural components | 49 | Distinct concrete catalogue classes and explicit reconstruction exports, including PyTorch Linear. Base contracts and selection profiles add zero. |
| Canonical losses | 31 | Distinct documented families across 35 objective settings, including PyTorch BCE-with-logits. |
| Training strategies | 10 | 6 parameter-selection and 4 optimizer update classes. |
| Learning protocols | 20 | Distinct protocols used by public estimators, out of 22 implemented. |
| Evaluation metrics | 24 | Names accepted by the evaluation registry. |
| Python source lines | 29930 | Physical lines in the Python files above, including docstrings, comments and blanks. |

## Reproducibility

- Generation date (UTC) **2026-11-30**.
- Git HEAD `594f6670bebf0e1c730bfcf8a3df72acfd042dbb`. The working tree was modified at generation.
- Python source SHA-256 `06059418590eb7def1a13d715fee942ce75f510b285c503192c3988d4fdcb1d0`. Hash input is the sorted repository-relative path, a NUL byte, the raw file bytes and a trailing NUL byte for each Python file.
- Generator environment Python `3.7.12`, PyTorch `1.0.1`.
- HTML toolchain declared by [`docs/requirements.txt`](docs/requirements.txt) `Sphinx==8.2.3`, `sphinx-lumina-theme==2.19.1`. Lumina is the default theme.
- Regenerate with `python scripts/generate_model_catalog.py` and build from `docs/` using `python -m sphinx`.
