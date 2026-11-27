Training protocols
==================

Select a modular protocol explicitly or use a predefined model for its specialized stage plan. Stages are listed in execution order. The loss slots and fine-tuning policy for a preset appear on its model page.

.. list-table:: Protocol comparison
   :header-rows: 1

   * - Protocol
     - Input data
     - Ordered stages
     - Selection
   * - :ref:`supervised <protocol-supervised>`
     - Train, validation and test windows
     - ``regression``
     - Modular or preset
   * - :ref:`window_reconstruction <protocol-window_reconstruction>`
     - Input-only pretraining windows plus labelled train, validation and test windows
     - ``reconstruction`` → ``regression``
     - Modular
   * - :ref:`graph_regression <protocol-graph_regression>`
     - Segments and optional sensor adjacency
     - ``regression``
     - Preset
   * - :ref:`multitask_supervised <protocol-multitask_supervised>`
     - Labelled windows and event thresholds
     - ``regression``
     - Preset
   * - :ref:`supervised_distillation <protocol-supervised_distillation>`
     - Labelled windows
     - ``teacher`` → ``distillation``
     - Preset
   * - :ref:`variational_readout <protocol-variational_readout>`
     - Labelled windows
     - ``regression``
     - Preset
   * - :ref:`weight_posterior_regression <protocol-weight_posterior_regression>`
     - Labelled windows
     - ``regression``
     - Preset
   * - :ref:`conditional_gaussian_regression <protocol-conditional_gaussian_regression>`
     - Labelled windows
     - ``deterministic_pretraining (optional)`` → ``gaussian_regression or member_*``
     - Preset
   * - :ref:`joint_variational_reconstruction <protocol-joint_variational_reconstruction>`
     - Observed and optionally censored windows
     - ``joint_reconstruction``
     - Preset
   * - :ref:`variational_reconstruction_transfer <protocol-variational_reconstruction_transfer>`
     - Complete and censored engine histories
     - ``reconstruction`` → ``regression``
     - Preset
   * - :ref:`sequential_variational <protocol-sequential_variational>`
     - Labelled and optional unlabelled sequences
     - ``sequential_elbo``
     - Preset
   * - :ref:`health_indicator_reconstruction <protocol-health_indicator_reconstruction>`
     - Padded histories and degradation references
     - ``health_indicator``
     - Preset
   * - :ref:`paired_window_reconstruction <protocol-paired_window_reconstruction>`
     - Paired and labelled windows
     - ``reconstruction`` → ``regression``
     - Preset
   * - :ref:`pair_distance_pretraining <protocol-pair_distance_pretraining>`
     - Paired and labelled windows
     - ``pair_distance`` → ``regression``
     - Preset
   * - :ref:`contrastive_divergence <protocol-contrastive_divergence>`
     - Paired and labelled windows
     - ``contrastive_divergence`` → ``regression``
     - Preset
   * - :ref:`paired_regression <protocol-paired_regression>`
     - Labelled windows and paired histories
     - ``paired_regression``
     - Preset
   * - :ref:`target_distance_contrastive <protocol-target_distance_contrastive>`
     - Paired views and labelled windows
     - ``contrastive_views`` → ``regression``
     - Preset
   * - :ref:`anchor_pair_refinement <protocol-anchor_pair_refinement>`
     - Labelled anchors and paired windows
     - ``anchor_regression`` → ``pair_refinement``
     - Preset
   * - :ref:`paired_temporal_pretraining <protocol-paired_temporal_pretraining>`
     - Trajectory pairs and labelled windows
     - ``temporal_pairs`` → ``regression``
     - Preset
   * - :ref:`diffusion_pretraining <protocol-diffusion_pretraining>`
     - Trajectory pairs and labelled windows
     - ``stochastic_temporal`` → ``probabilistic_readout``
     - Preset
   * - :ref:`ordinal_pretraining <protocol-ordinal_pretraining>`
     - Labelled windows and trajectory tuplets
     - ``initial_regression`` → ``ordinal_pretraining`` → ``fine_tuning``
     - Preset
   * - :ref:`adversarial_censoring <protocol-adversarial_censoring>`
     - Observed and optionally censored histories
     - ``adversarial``
     - Preset
   * - :ref:`conditioned_dynamics_reconstruction <protocol-conditioned_dynamics_reconstruction>`
     - Window sequences over a fixed horizon
     - ``reconstruction``
     - Preset
   * - :ref:`variational_latent_dynamics <protocol-variational_latent_dynamics>`
     - Paired trajectory windows
     - ``latent_transition``
     - Preset

.. _protocol-supervised:

supervised
----------

:Components: Encoder and scalar point or Gaussian readout, or a preset predictor
:Data: Train, validation and test windows
:Labels: Observed RUL
:Censoring: Modular uses observed labels only. Presets can filter to complete runs.
:Batches: Labelled window batches
:Ordered stages: ``regression``
:Objectives: Configured RUL objective and validation criterion
:Updated parameters: Predictor or selected downstream parameters
:Weight transfer: Single stage
:Prediction: Point RUL or a single conditional Gaussian with compatible readout and loss.
:Public models: :ref:`CNLSTM <model-CNLSTM>`, :ref:`InceptionTime <model-InceptionTime>`, :ref:`MSWRLRCN <model-MSWRLRCN>`, :ref:`MVCNN <model-MVCNN>`, :ref:`MultiScaleConvolutional <model-MultiScaleConvolutional>`, :ref:`XCM <model-XCM>`, :ref:`XiangQiangJianQiao <model-XiangQiangJianQiao>`, :ref:`cnn-regression <model-cnn-regression>`, :ref:`gcu-transformer <model-gcu-transformer>`, :ref:`lstm-attention <model-lstm-attention>`, :ref:`stacked-lstm-mlp <model-stacked-lstm-mlp>`

.. _protocol-window_reconstruction:

window_reconstruction
---------------------

:Components: Vector encoder, sensor-window decoder and scalar point or Gaussian readout
:Data: Input-only pretraining windows plus labelled train, validation and test windows
:Labels: Reconstruction targets are the prepared inputs. Regression uses observed RUL.
:Censoring: Unlabelled windows may come from truncated runs. Regression uses observed labels.
:Batches: Independent shuffled unlabelled and labelled window batches
:Ordered stages: ``reconstruction`` → ``regression``
:Objectives: Window reconstruction loss, then configured RUL objective
:Updated parameters: Encoder and decoder, then predictor or readout according to fine-tuning policy
:Weight transfer: Downstream uses the exact same encoder instance
:Prediction: Point RUL or a single conditional Gaussian. The shared encoder and head predict.

.. _protocol-graph_regression:

graph_regression
----------------

:Components: Graph methodology with integrated feature extractor and readout
:Data: Segments and optional sensor adjacency
:Labels: Observed RUL
:Censoring: No censor-aware objective
:Batches: Graph batches
:Ordered stages: ``regression``
:Objectives: Point loss with optional graph penalties
:Updated parameters: Graph predictor and readout
:Weight transfer: Single stage
:Prediction: point RUL.
:Public models: :ref:`ASTGCNN <model-ASTGCNN>`, :ref:`DVGTformer <model-DVGTformer>`, :ref:`FC_STGNN <model-FC_STGNN>`, :ref:`GRU_CM <model-GRU_CM>`, :ref:`HAGCN <model-HAGCN>`, :ref:`HierCorrPool <model-HierCorrPool>`, :ref:`LOGO <model-LOGO>`, :ref:`RGCNU <model-RGCNU>`, :ref:`STAGNN <model-STAGNN>`, :ref:`STFA <model-STFA>`, :ref:`STGNN <model-STGNN>`, :ref:`ST_Conv <model-ST_Conv>`

.. _protocol-multitask_supervised:

multitask_supervised
--------------------

:Components: Shared encoder and RUL/failure readouts
:Data: Labelled windows and event thresholds
:Labels: Observed RUL and derived failure-window labels
:Censoring: No censor-aware objective
:Batches: Labelled windows
:Ordered stages: ``regression``
:Objectives: RUL error and weighted binary error
:Updated parameters: Encoder and both readouts
:Weight transfer: Single stage
:Prediction: point RUL and failure-window probabilities.
:Public models: :ref:`MultiTaskRUL <model-MultiTaskRUL>`

.. _protocol-supervised_distillation:

supervised_distillation
-----------------------

:Components: Teacher and separate student
:Data: Labelled windows
:Labels: Observed RUL and teacher predictions
:Censoring: Complete-run sampler
:Batches: Labelled windows
:Ordered stages: ``teacher`` → ``distillation``
:Objectives: Teacher RUL error, then weighted hard and soft errors
:Updated parameters: Teacher, then newly initialized student
:Weight transfer: Teacher supplies predictions, with independent student weights
:Prediction: point RUL.
:Public models: :ref:`statistical-pseudo-labels <model-statistical-pseudo-labels>`

.. _protocol-variational_readout:

variational_readout
-------------------

:Components: Masked recurrent encoder and sampled latent readout
:Data: Labelled windows
:Labels: Observed RUL
:Censoring: Complete-run sampler
:Batches: Labelled windows with optional sentinel padding
:Ordered stages: ``regression``
:Objectives: RUL MSE and latent Gaussian KL
:Updated parameters: Encoder and readout
:Weight transfer: Single stage
:Prediction: empirical RUL draws.
:Public models: :ref:`rvae:latent-kl-readout <model-rvae:latent-kl-readout>`

.. _protocol-weight_posterior_regression:

weight_posterior_regression
---------------------------

:Components: Flipout encoder and Gaussian head
:Data: Labelled windows
:Labels: Observed RUL
:Censoring: Complete-run sampler
:Batches: Labelled windows and sampled weights
:Ordered stages: ``regression``
:Objectives: Gaussian regression and weight KL
:Updated parameters: Encoder and head
:Weight transfer: Single stage
:Prediction: Gaussian mixture from Flipout weight draws.
:Public models: :ref:`bayesian_lstm <model-bayesian_lstm>`

.. _protocol-conditional_gaussian_regression:

conditional_gaussian_regression
-------------------------------

:Components: Gaussian readout with optional dropout, posterior weights or independent ensemble
:Data: Labelled windows
:Labels: Observed RUL
:Censoring: No censor-aware objective
:Batches: Labelled windows and posterior draws as configured
:Ordered stages: ``deterministic_pretraining (optional)`` → ``gaussian_regression or member_*``
:Objectives: Optional mean MSE followed by Gaussian NLL or weight ELBO
:Updated parameters: Mean-path weights followed by predictive model weights. Ensemble members fit independently.
:Weight transfer: Optional mean fit retains weights. Ensemble members initialize independently.
:Prediction: Gaussian mixture RUL with uncertainty decomposition. single Gaussian RUL.
:Public models: :ref:`bayesrul:heteroscedastic <model-bayesrul:heteroscedastic>`, :ref:`bayesrul:mc-dropout <model-bayesrul:mc-dropout>`, :ref:`bayesrul:deep-ensemble <model-bayesrul:deep-ensemble>`, :ref:`bayesrul:local-reparameterization <model-bayesrul:local-reparameterization>`, :ref:`bayesrul:flipout <model-bayesrul:flipout>`, :ref:`bayesrul:radial <model-bayesrul:radial>`

.. _protocol-joint_variational_reconstruction:

joint_variational_reconstruction
--------------------------------

:Components: Latent Gaussian encoder, decoder and sampled point readout
:Data: Observed and optionally censored windows
:Labels: Observed RUL for regression and sensor targets for reconstruction
:Censoring: Masks unobserved RUL
:Batches: Windows, target and censor mask
:Ordered stages: ``joint_reconstruction``
:Objectives: Empirical CRPS, window reconstruction and sampled KL
:Updated parameters: Encoder, decoder and head
:Weight transfer: Single joint stage
:Prediction: empirical RUL draws.
:Public models: :ref:`rvae:joint-reconstruction <model-rvae:joint-reconstruction>`

.. _protocol-variational_reconstruction_transfer:

variational_reconstruction_transfer
-----------------------------------

:Components: Independent dense variational branches, decoder and recurrent head
:Data: Complete and censored engine histories
:Labels: Unlabelled reconstruction and observed RUL for regression
:Censoring: Censored windows form the unlabelled training pool
:Batches: Separate labelled and unlabelled batches
:Ordered stages: ``reconstruction`` → ``regression``
:Objectives: Reconstruction MSE plus KL, then point regression
:Updated parameters: Unlabelled encoder and decoder, then selected labelled branch parameters
:Weight transfer: Copies unlabelled encoder weights into the labelled encoder before regression
:Prediction: point RUL.
:Public models: :ref:`cvae:feature-gru-frozen <model-cvae:feature-gru-frozen>`, :ref:`cvae:latent-mean-lstm <model-cvae:latent-mean-lstm>`

.. _protocol-sequential_variational:

sequential_variational
----------------------

:Components: Sensor and label recurrent encoders, latent prior/posterior and Gaussian decoder/readout
:Data: Labelled and optional unlabelled sequences
:Labels: Observed RUL on labelled path
:Censoring: Optional censored auxiliary sequences
:Batches: Padded sequence batches
:Ordered stages: ``sequential_elbo``
:Objectives: Supervised sequential ELBO plus weighted unlabelled ELBO
:Updated parameters: Joint model
:Weight transfer: Single joint stage
:Prediction: Gaussian RUL at the terminal sequence step.
:Public models: :ref:`sam_svae <model-sam_svae>`

.. _protocol-health_indicator_reconstruction:

health_indicator_reconstruction
-------------------------------

:Components: Attention encoder/decoder and health readout
:Data: Padded histories and degradation references
:Labels: Health targets generated by preprocessing
:Censoring: Uses masked histories and estimates RUL by similarity matching
:Batches: Window sequences and validity masks
:Ordered stages: ``health_indicator``
:Objectives: Masked reconstruction and health error
:Updated parameters: Encoder, decoder and health readout
:Weight transfer: Prediction matches learned health trajectories to training references
:Prediction: point RUL from health-trajectory matching.
:Public models: :ref:`similarity <model-similarity>`

.. _protocol-paired_window_reconstruction:

paired_window_reconstruction
----------------------------

:Components: CNN encoder/decoder, optional domain head and CNN readout
:Data: Paired and labelled windows
:Labels: Window targets and observed downstream RUL
:Censoring: Sampler uses complete and censored windows for preparation
:Batches: Pair and domain batches, then labelled windows
:Ordered stages: ``reconstruction`` → ``regression``
:Objectives: Reconstruction with optional domain BCE, then point regression
:Updated parameters: Reconstruction model, then predictor
:Weight transfer: Copies pretrained encoder weights
:Prediction: point RUL.
:Public models: :ref:`cnn_autoencoder <model-cnn_autoencoder>`

.. _protocol-pair_distance_pretraining:

pair_distance_pretraining
-------------------------

:Components: Shared CNN encoder and point readout
:Data: Paired and labelled windows
:Labels: Temporal distance for preparation and observed downstream RUL
:Censoring: Sampler can use truncated histories for pairs
:Batches: Window pairs with relative target gap
:Ordered stages: ``pair_distance`` → ``regression``
:Objectives: Pair-distance loss, then point regression
:Updated parameters: Encoder, then predictor
:Weight transfer: Shares encoder weights
:Prediction: point RUL.
:Public models: :ref:`ssl <model-ssl>`

.. _protocol-contrastive_divergence:

contrastive_divergence
----------------------

:Components: Convolutional RBM and CNN predictor
:Data: Paired and labelled windows
:Labels: Observed RUL for regression
:Censoring: Preparation uses paired windows
:Batches: Window pairs, then labelled windows
:Ordered stages: ``contrastive_divergence`` → ``regression``
:Objectives: RBM phase contrast, then point loss
:Updated parameters: RBM, then CNN predictor
:Weight transfer: Copies RBM convolutional filters and hidden biases
:Prediction: point RUL.
:Public models: :ref:`rbm <model-rbm>`

.. _protocol-paired_regression:

paired_regression
-----------------

:Components: Shared convolutional encoder and point head
:Data: Labelled windows and paired histories
:Labels: Point RUL and temporal gap
:Censoring: Uses censored histories for relative time gaps
:Batches: Paired examples with labelled regression targets
:Ordered stages: ``paired_regression``
:Objectives: Siamese MAE with gap penalty
:Updated parameters: Shared encoder and head
:Weight transfer: Single stage
:Prediction: point RUL.
:Public models: :ref:`siamese <model-siamese>`

.. _protocol-target_distance_contrastive:

target_distance_contrastive
---------------------------

:Components: Recurrent encoder, projection, point head
:Data: Paired views and labelled windows
:Labels: Target distance in contrastive batches and observed downstream RUL
:Censoring: Uses label or temporal pairing as prepared by the sampler
:Batches: Same-trajectory view pairs and labelled windows
:Ordered stages: ``contrastive_views`` → ``regression``
:Objectives: SupCR, then point loss
:Updated parameters: Encoder and projection, then staged readout
:Weight transfer: Shares encoder and rebuilds regression head
:Prediction: point RUL.
:Public models: :ref:`contrastive-loss <model-contrastive-loss>`

.. _protocol-anchor_pair_refinement:

anchor_pair_refinement
----------------------

:Components: Encoder and point head
:Data: Labelled anchors and paired windows
:Labels: Point RUL, time gap and anchor targets
:Censoring: Pair refinement includes truncated histories
:Batches: Anchor, reference and paired endpoint batches
:Ordered stages: ``anchor_regression`` → ``pair_refinement``
:Objectives: Point loss, then pair loss with EWC and regression
:Updated parameters: Predictor in both stages
:Weight transfer: Retains weights and estimates Fisher/reference parameters
:Prediction: point RUL.
:Public models: :ref:`contrastive-enhanced <model-contrastive-enhanced>`

.. _protocol-paired_temporal_pretraining:

paired_temporal_pretraining
---------------------------

:Components: Sequence-capable encoder and pooling point readout
:Data: Trajectory pairs and labelled windows
:Labels: Temporal gap, then observed RUL
:Censoring: Temporal gaps can be computed for truncated runs
:Batches: Paired endpoints and labelled windows
:Ordered stages: ``temporal_pairs`` → ``regression``
:Objectives: Temporal pairwise CRPS, then point regression
:Updated parameters: Encoder, then selected downstream parameters
:Weight transfer: Shared encoder is frozen downstream
:Prediction: Point RUL from a pooled temporal representation.

.. _protocol-diffusion_pretraining:

diffusion_pretraining
---------------------

:Components: Location/diffusion encoder and Gaussian readout
:Data: Trajectory pairs and labelled windows
:Labels: Temporal gap, then observed RUL
:Censoring: Temporal pairs can use truncated runs
:Batches: Same-trajectory temporal indices and labelled windows
:Ordered stages: ``stochastic_temporal`` → ``probabilistic_readout``
:Objectives: Temporal displacement CRPS plus scale penalty, then Gaussian loss
:Updated parameters: Encoder, then scheduled head and encoder optimizers
:Weight transfer: Shared encoder
:Prediction: Gaussian RUL with positive predictive standard deviation.

.. _protocol-ordinal_pretraining:

ordinal_pretraining
-------------------

:Components: Ranking encoder, ranking head and point head
:Data: Labelled windows and trajectory tuplets
:Labels: Observed RUL and ordering/temporal coordinates
:Censoring: Tuplets include censoring context
:Batches: Regression batches, tuplets and transport reference
:Ordered stages: ``initial_regression`` → ``ordinal_pretraining`` → ``fine_tuning``
:Objectives: Point loss, ranking and optional transport, then point fine-tuning
:Updated parameters: Predictor, ranking module, then progressively unfrozen predictor
:Weight transfer: Shares encoder
:Prediction: Point RUL. Ranking scores are training auxiliaries.

.. _protocol-adversarial_censoring:

adversarial_censoring
---------------------

:Components: Discriminator/readout and optional conditional generator
:Data: Observed and optionally censored histories
:Labels: Observed RUL, censoring times and neighbour labels
:Censoring: Explicit censor-aware objective
:Batches: Labelled batches and neighbour-matched censored batches
:Ordered stages: ``adversarial``
:Objectives: Point/evidential regression, censoring/matching and generator objectives
:Updated parameters: Discriminator and optional generator alternate
:Weight transfer: Single stage
:Prediction: point RUL.
:Public models: :ref:`gan <model-gan>`

.. _protocol-conditioned_dynamics_reconstruction:

conditioned_dynamics_reconstruction
-----------------------------------

:Components: Encoder, conditioned operator and decoder
:Data: Window sequences over a fixed horizon
:Labels: Sensor reconstruction targets and observed RUL for the fitted latent readout
:Censoring: Readout uses the labelled reference stream
:Batches: Ordered horizon batches
:Ordered stages: ``reconstruction``
:Objectives: Reconstruction for gradients and rolled-out signals and observables for validation
:Updated parameters: Parameters reached by reconstruction
:Weight transfer: Fits a latent least-squares readout at prediction
:Prediction: point RUL from a fitted latent readout.
:Public models: :ref:`koopman <model-koopman>`

.. _protocol-variational_latent_dynamics:

variational_latent_dynamics
---------------------------

:Components: Gaussian encoder, projection, transition operator and RUL head
:Data: Paired trajectory windows
:Labels: Observed RUL for CRPS and paired future windows for dynamics
:Censoring: Masks unobserved RUL
:Batches: Ordered pairs with censor masks
:Ordered stages: ``latent_transition``
:Objectives: Empirical CRPS, transition consistency and KL
:Updated parameters: Joint model
:Weight transfer: Single joint stage
:Prediction: empirical RUL draws.
:Public models: :ref:`koopman_vae <model-koopman_vae>`
