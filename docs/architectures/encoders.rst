Encoders
========

Input shapes describe the callable component. Preset wrappers may transpose or extract features before encoding.

.. list-table:: Encoders
   :header-rows: 1

   * - Mechanism
     - Identifier
     - Input
     - Output
     - Key parameters
     - Compatible protocols
     - Reference
   * - Dense
     - :ref:`bayesrul_linear <encoder-bayesrul_linear>`
     - Sensor windows (B, T, C)
     - (B, output_size)
     - ``input_shape``, ``activation``, ``dropout``, ``bias``
     - :ref:`supervised <protocol-supervised>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
     - :ref:`Bayesrul <reference-bayesrul>`
   * - Recurrent
     - :ref:`catalog_lstm <encoder-catalog_lstm>`
     - Sensor windows (B, T, C)
     - (B, output_size)
     - ``input_shape``, ``layers_lstm``, ``layers_dense``, ``recurrent_dropout``, ``fallback_width``
     - :ref:`multitask_supervised <protocol-multitask_supervised>`, :ref:`supervised <protocol-supervised>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
     - :ref:`Ceruleo <reference-ceruleo>`
   * - Recurrent
     - :ref:`last_state_lstm <encoder-last_state_lstm>`
     - Sensor windows (B, T, C)
     - (B, output_size)
     - ``input_dim``, ``hidden_dim``, ``num_layers``, ``feature_extractor``
     - :ref:`supervised <protocol-supervised>`, :ref:`supervised_distillation <protocol-supervised_distillation>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
     - :ref:`Lstm <reference-lstm>`
   * - Recurrent
     - :ref:`stacked_lstm <encoder-stacked_lstm>`
     - Sensor windows (B, T, C)
     - (B, output_size)
     - ``input_dim``, ``hidden_sizes``, ``dropout``, ``feature_extractor``, ``normalize``
     - :ref:`adversarial_censoring <protocol-adversarial_censoring>`, :ref:`anchor_pair_refinement <protocol-anchor_pair_refinement>`, :ref:`supervised <protocol-supervised>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
     - :ref:`Lstm <reference-lstm>`
   * - Recurrent
     - :ref:`bidirectional_lstm <encoder-bidirectional_lstm>`
     - Sensor windows (B, T, C)
     - (B, output_size)
     - ``input_dim``, ``hidden_dim``, ``num_layers``, ``dropout``, ``feature_extractor``
     - :ref:`supervised <protocol-supervised>`, :ref:`target_distance_contrastive <protocol-target_distance_contrastive>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
     - :ref:`Lstm <reference-lstm>`
   * - Recurrent
     - :ref:`seq2seq_lstm <encoder-seq2seq_lstm>`
     - Sensor windows (B, T, C)
     - (B, T, D), ((layers, B, D), (layers, B, D))
     - ``input_size``, ``num_layers``, ``num_hiddem``
     - :ref:`supervised <protocol-supervised>`
     - :ref:`Lstm <reference-lstm>`
   * - Recurrent
     - :ref:`sam_bigru <encoder-sam_bigru>`
     - Prepared sensor windows (B, T, C) or label sequences (B, T, 1) in the SAM label branch
     - Two (B, T, hidden_dim) sequences
     - ``input_dim``, ``hidden_dim``
     - :ref:`sequential_variational <protocol-sequential_variational>`
     - :ref:`Gru <reference-gru>`
   * - Recurrent
     - :ref:`bayesian_lstm <encoder-bayesian_lstm>`
     - Sensor windows (B, T, C)
     - (B, T, hidden_dim) per weight draw
     - ``input_dim``, ``hidden_dim``, ``flipout``
     - :ref:`weight_posterior_regression <protocol-weight_posterior_regression>`
     - :ref:`Flipout <reference-flipout>`
   * - Convolutional and convolutional–recurrent
     - :ref:`bayesrul_conv <encoder-bayesrul_conv>`
     - Sensor windows (B, T, C)
     - (B, output_size)
     - ``input_shape``, ``activation``, ``dropout``, ``bias``
     - :ref:`supervised <protocol-supervised>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
     - :ref:`Bayesrul <reference-bayesrul>`
   * - Convolutional and convolutional–recurrent
     - :ref:`bayesrul_conv2 <encoder-bayesrul_conv2>`
     - Sensor windows (B, T, C)
     - (B, output_size)
     - ``input_shape``, ``activation``, ``dropout``, ``bias``
     - :ref:`supervised <protocol-supervised>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
     - :ref:`Bayesrul <reference-bayesrul>`
   * - Convolutional and convolutional–recurrent
     - :ref:`bayesrul_inception <encoder-bayesrul_inception>`
     - Sensor windows (B, T, C)
     - (B, output_size)
     - ``input_shape``, ``activation``, ``dropout``, ``bias``, ``require_18_sensors``
     - :ref:`conditional_gaussian_regression <protocol-conditional_gaussian_regression>`, :ref:`supervised <protocol-supervised>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
     - :ref:`Bayesrul <reference-bayesrul>`
   * - Convolutional and convolutional–recurrent
     - :ref:`conv_projected_lstm <encoder-conv_projected_lstm>`
     - Sensor windows (B, T, C)
     - (B, output_size)
     - ``input_shape``, ``n_conv_layers``, ``initial_convolutional_size``, ``layers_recurrent``, ``hidden_size``
     - :ref:`supervised <protocol-supervised>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
     - :ref:`Ceruleo <reference-ceruleo>`
   * - Convolutional and convolutional–recurrent
     - :ref:`inception_time <encoder-inception_time>`
     - Sensor windows (B, T, C)
     - (B, output_size)
     - ``input_shape``, ``nb_filters``, ``use_residual``, ``use_bottleneck``, ``depth``
     - :ref:`supervised <protocol-supervised>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
     - :ref:`Inception time <reference-inception-time>`
   * - Convolutional and convolutional–recurrent
     - :ref:`residual_shrinkage_lstm <encoder-residual_shrinkage_lstm>`
     - Sensor windows (B, T, C)
     - (B, output_size)
     - ``input_shape``, ``convolutional_kernels``, ``recurrent_width``, ``dense_dimension``, ``dense_activation``
     - :ref:`supervised <protocol-supervised>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
     - :ref:`Ceruleo <reference-ceruleo>`
   * - Convolutional and convolutional–recurrent
     - :ref:`multiview_cnn <encoder-multiview_cnn>`
     - Sensor windows (B, T, C)
     - (B, output_size)
     - ``input_shape``, ``view_kernels``, ``projection``
     - :ref:`supervised <protocol-supervised>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
     - :ref:`Ceruleo <reference-ceruleo>`
   * - Convolutional and convolutional–recurrent
     - :ref:`multiscale_conv <encoder-multiscale_conv>`
     - Sensor windows (B, T, C)
     - (B, output_size)
     - ``input_shape``, ``n_msblocks``, ``scales``, ``n_hidden``, ``l2``
     - :ref:`supervised <protocol-supervised>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
     - :ref:`Ceruleo <reference-ceruleo>`
   * - Convolutional and convolutional–recurrent
     - :ref:`xcm <encoder-xcm>`
     - Sensor windows (B, T, C)
     - (B, output_size)
     - ``input_shape``, ``n_filters``, ``filter_window``, ``dense_activation``
     - :ref:`supervised <protocol-supervised>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
     - :ref:`Ceruleo <reference-ceruleo>`
   * - Convolutional and convolutional–recurrent
     - :ref:`temporal_conv <encoder-temporal_conv>`
     - Sensor windows (B, T, C)
     - (B, output_size)
     - ``input_shape``, ``convolutional_layers``, ``dropout``, ``dense_dimension``, ``convolutional_activation``
     - :ref:`supervised <protocol-supervised>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
     - :ref:`Ceruleo <reference-ceruleo>`
   * - Convolutional and convolutional–recurrent
     - :ref:`pooled_conv <encoder-pooled_conv>`
     - Sensor windows (B, T, C)
     - (B, output_size)
     - ``input_dim``, ``embed_dim``, ``kernel_size``, ``feature_extractor``
     - :ref:`paired_regression <protocol-paired_regression>`, :ref:`supervised <protocol-supervised>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
     - —
   * - Convolutional and convolutional–recurrent
     - :ref:`convolutional <encoder-convolutional>`
     - Sensor windows (B, C, T) in direct calls
     - (B, output_size)
     - ``in_channels``, ``base_filters``, ``kernel_size``, ``num_layers``, ``latent_dim``
     - :ref:`contrastive_divergence <protocol-contrastive_divergence>`, :ref:`pair_distance_pretraining <protocol-pair_distance_pretraining>`, :ref:`paired_window_reconstruction <protocol-paired_window_reconstruction>`, :ref:`supervised <protocol-supervised>`
     - —
   * - Attention and Transformer
     - :ref:`gated_transformer <encoder-gated_transformer>`
     - Sensor windows (B, T, C)
     - (B, head_output)
     - ``seq_size``, ``patch_size``, ``in_chans``, ``embed_dim``, ``depth``
     - :ref:`supervised <protocol-supervised>`
     - :ref:`Transformer <reference-transformer>`
   * - Attention and Transformer
     - :ref:`ranking_lstm <encoder-ranking_lstm>`
     - Sensor windows (B, T, C)
     - (B, T, D) and (B, D)
     - ``input_dim``, ``seq_len``, ``embbedded_dim``, ``hidden_size1``, ``hidden_size2``
     - :ref:`ordinal_pretraining <protocol-ordinal_pretraining>`
     - :ref:`Lstm <reference-lstm>`
   * - Attention and Transformer
     - :ref:`similarity_attention <encoder-similarity_attention>`
     - Sensor windows (B, T, C)
     - (B, T, hidden_dims[-1])
     - ``input_dim``, ``hidden_dims``, ``num_heads``, ``dropout``
     - :ref:`health_indicator_reconstruction <protocol-health_indicator_reconstruction>`
     - :ref:`Transformer <reference-transformer>`
   * - Variational and stochastic
     - :ref:`masked_variational_lstm <encoder-masked_variational_lstm>`
     - Sensor windows (B, T, C)
     - Two (B, latent_dim) tensors
     - ``input_dim``, ``hidden_dim``, ``latent_dim``
     - :ref:`variational_readout <protocol-variational_readout>`
     - :ref:`Variational <reference-variational>`
   * - Variational and stochastic
     - :ref:`gaussian_lstm <encoder-gaussian_lstm>`
     - Sensor windows (B, T, C)
     - Two (B, num_hidden2_lstm) tensors
     - ``input_dim``, ``seq_len``, ``num_layers_1_lstm``, ``num_hidden_1_lstm``, ``num_hidden2_lstm``
     - :ref:`joint_variational_reconstruction <protocol-joint_variational_reconstruction>`, :ref:`variational_latent_dynamics <protocol-variational_latent_dynamics>`
     - :ref:`Variational <reference-variational>`
   * - Variational and stochastic
     - :ref:`cvae_features <encoder-cvae_features>`
     - Sensor windows (B, T, C)
     - Two (B, T, latent_dim) tensors, mean and log variance
     - ``input_dim``, ``latent_dim``, ``encoder_hidden_dim``, ``feature_dim``, ``dropout``
     - :ref:`variational_reconstruction_transfer <protocol-variational_reconstruction_transfer>`
     - :ref:`Variational <reference-variational>`
   * - Variational and stochastic
     - :ref:`corrected_cvae <encoder-corrected_cvae>`
     - Sensor windows (B, T, C)
     - Two (B, T, latent_dim) tensors, mean and log variance
     - ``input_dim``, ``latent_dim``, ``dropout``, ``hidden_dim``
     - :ref:`variational_reconstruction_transfer <protocol-variational_reconstruction_transfer>`
     - :ref:`Variational <reference-variational>`
   * - Dynamical representations
     - :ref:`koopman_lstm <encoder-koopman_lstm>`
     - Sensor windows (B, T, C)
     - (B, output_size)
     - ``input_dim``, ``output_size``, ``hidden_dim``, ``num_layers``, ``dropout``
     - :ref:`conditioned_dynamics_reconstruction <protocol-conditioned_dynamics_reconstruction>`, :ref:`supervised <protocol-supervised>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
     - :ref:`Koopman <reference-koopman>`
   * - Dynamical representations
     - :ref:`diffusion_lstm <encoder-diffusion_lstm>`
     - Sensor windows (B, T, C)
     - Two (B, num_hidden2_lstm) tensors
     - ``input_dim``, ``seq_len``, ``num_layers_1_lstm``, ``num_hidden_1_lstm``, ``num_hidden2_lstm``
     - :ref:`diffusion_pretraining <protocol-diffusion_pretraining>`
     - —
   * - Energy-based and bottleneck encoders
     - :ref:`convolutional_rbm <encoder-convolutional_rbm>`
     - Sensor windows (B, T, C)
     - (B, filters, T - 2)
     - ``channels``, ``filters``, ``feature_extractor``
     - :ref:`contrastive_divergence <protocol-contrastive_divergence>`
     - :ref:`Rbm <reference-rbm>`
   * - Energy-based and bottleneck encoders
     - :ref:`qdr_temporal <encoder-qdr_temporal>`
     - Sensor windows (B, T, C)
     - (B, output_size)
     - ``input_shape``, ``width``, ``qubits``, ``blocks``, ``bottleneck``
     - :ref:`supervised <protocol-supervised>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
     - —

Dense
-----

.. _encoder-bayesrul_linear:

bayesrul_linear
~~~~~~~~~~~~~~~

Flattens a fixed window and applies a dense projection.

:Input: Sensor windows (B, T, C)
:Representation: ``vector``. (B, output_size)
:Downstream: Matching raw contracts: :ref:`positive_gaussian <regressor-positive_gaussian>`, :ref:`rul_failure <regressor-rul_failure>`, :ref:`gaussian_mlp <regressor-gaussian_mlp>`, :ref:`sigmoid_linear <regressor-sigmoid_linear>`, :ref:`evidential <regressor-evidential>`, :ref:`siamese_mlp <regressor-siamese_mlp>`, :ref:`bayesian_mlp <regressor-bayesian_mlp>`, :ref:`linear <regressor-linear>`, :ref:`mlp <regressor-mlp>`, :ref:`mlp_vector <regressor-mlp_vector>`, :ref:`dense_column <regressor-dense_column>`, :ref:`recurrent_mlp <regressor-recurrent_mlp>`, :ref:`contrastive_mlp <regressor-contrastive_mlp>`, :ref:`affine <regressor-affine>`, :ref:`koopman_mlp <regressor-koopman_mlp>`, :ref:`convolutional_mlp <regressor-convolutional_mlp>`, :ref:`gaussian_mlp <decoder-gaussian_mlp>`, :ref:`koopman_lstm <decoder-koopman_lstm>`, :ref:`recurrent <decoder-recurrent>`, :ref:`convolutional <decoder-convolutional>`.
:Limitations: Flattens the configured fixed input window.

:Module class: ``Linear``
:Implementation: :ref:`Linear <impl-rulforge.architectures.encoders.bayesrul.Linear>`
:Constructor: ``(input_shape, activation='relu', dropout=0.0, bias=True)``
:Protocols: :ref:`supervised <protocol-supervised>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
:Reference: :ref:`Bayesrul <reference-bayesrul>`

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_encoder

   component = build_encoder('bayesrul_linear', input_shape=(11, 18))

Recurrent
---------

.. _encoder-catalog_lstm:

catalog_lstm
~~~~~~~~~~~~

Configurable LSTM and dense stacks with a fallback recurrent width.

:Input: Sensor windows (B, T, C)
:Representation: ``vector``. (B, output_size)
:Downstream: Matching raw contracts: :ref:`positive_gaussian <regressor-positive_gaussian>`, :ref:`rul_failure <regressor-rul_failure>`, :ref:`gaussian_mlp <regressor-gaussian_mlp>`, :ref:`sigmoid_linear <regressor-sigmoid_linear>`, :ref:`evidential <regressor-evidential>`, :ref:`siamese_mlp <regressor-siamese_mlp>`, :ref:`bayesian_mlp <regressor-bayesian_mlp>`, :ref:`linear <regressor-linear>`, :ref:`mlp <regressor-mlp>`, :ref:`mlp_vector <regressor-mlp_vector>`, :ref:`dense_column <regressor-dense_column>`, :ref:`recurrent_mlp <regressor-recurrent_mlp>`, :ref:`contrastive_mlp <regressor-contrastive_mlp>`, :ref:`affine <regressor-affine>`, :ref:`koopman_mlp <regressor-koopman_mlp>`, :ref:`convolutional_mlp <regressor-convolutional_mlp>`, :ref:`gaussian_mlp <decoder-gaussian_mlp>`, :ref:`koopman_lstm <decoder-koopman_lstm>`, :ref:`recurrent <decoder-recurrent>`, :ref:`convolutional <decoder-convolutional>`.
:Limitations: Uses the configured recurrent and dense widths or fallback width.

:Module class: ``torch.nn.Sequential``
:Implementation: :ref:`catalog_lstm <impl-rulforge.architectures.encoders.projected_recurrent.catalog_lstm>`
:Constructor: ``(input_shape, layers_lstm, layers_dense, recurrent_dropout, fallback_width, dense_activation)``
:Protocols: :ref:`multitask_supervised <protocol-multitask_supervised>`, :ref:`supervised <protocol-supervised>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
:Reference: :ref:`Ceruleo <reference-ceruleo>`

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_encoder

   component = build_encoder(
       'catalog_lstm',
       layers_lstm=[15, 15],
       layers_dense=[15],
       recurrent_dropout=0.2,
       input_shape=(8, 4),
       fallback_width=15,
       dense_activation='elu',
   )

.. _encoder-last_state_lstm:

last_state_lstm
~~~~~~~~~~~~~~~

Returns the final state of a stacked LSTM.

:Input: Sensor windows (B, T, C)
:Representation: ``vector``. (B, output_size)
:Downstream: Matching raw contracts: :ref:`positive_gaussian <regressor-positive_gaussian>`, :ref:`rul_failure <regressor-rul_failure>`, :ref:`gaussian_mlp <regressor-gaussian_mlp>`, :ref:`sigmoid_linear <regressor-sigmoid_linear>`, :ref:`evidential <regressor-evidential>`, :ref:`siamese_mlp <regressor-siamese_mlp>`, :ref:`bayesian_mlp <regressor-bayesian_mlp>`, :ref:`linear <regressor-linear>`, :ref:`mlp <regressor-mlp>`, :ref:`mlp_vector <regressor-mlp_vector>`, :ref:`dense_column <regressor-dense_column>`, :ref:`recurrent_mlp <regressor-recurrent_mlp>`, :ref:`contrastive_mlp <regressor-contrastive_mlp>`, :ref:`affine <regressor-affine>`, :ref:`koopman_mlp <regressor-koopman_mlp>`, :ref:`convolutional_mlp <regressor-convolutional_mlp>`, :ref:`gaussian_mlp <decoder-gaussian_mlp>`, :ref:`koopman_lstm <decoder-koopman_lstm>`, :ref:`recurrent <decoder-recurrent>`, :ref:`convolutional <decoder-convolutional>`.
:Limitations: Uses the final recurrent state of the unmasked input.

:Module class: ``LSTMEncoder``
:Implementation: :ref:`last_state_lstm <impl-rulforge.architectures.encoders.recurrent.last_state_lstm>`
:Constructor: ``(input_dim, hidden_dim=32, num_layers=2, feature_extractor=None)``
:Protocols: :ref:`supervised <protocol-supervised>`, :ref:`supervised_distillation <protocol-supervised_distillation>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
:Reference: :ref:`Lstm <reference-lstm>`

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_encoder

   component = build_encoder('last_state_lstm', input_dim=4)

.. _encoder-stacked_lstm:

stacked_lstm
~~~~~~~~~~~~

Uses separate LSTM layers with configurable widths, normalization and dropout.

:Input: Sensor windows (B, T, C)
:Representation: ``vector``. (B, output_size)
:Downstream: Matching raw contracts: :ref:`positive_gaussian <regressor-positive_gaussian>`, :ref:`rul_failure <regressor-rul_failure>`, :ref:`gaussian_mlp <regressor-gaussian_mlp>`, :ref:`sigmoid_linear <regressor-sigmoid_linear>`, :ref:`evidential <regressor-evidential>`, :ref:`siamese_mlp <regressor-siamese_mlp>`, :ref:`bayesian_mlp <regressor-bayesian_mlp>`, :ref:`linear <regressor-linear>`, :ref:`mlp <regressor-mlp>`, :ref:`mlp_vector <regressor-mlp_vector>`, :ref:`dense_column <regressor-dense_column>`, :ref:`recurrent_mlp <regressor-recurrent_mlp>`, :ref:`contrastive_mlp <regressor-contrastive_mlp>`, :ref:`affine <regressor-affine>`, :ref:`koopman_mlp <regressor-koopman_mlp>`, :ref:`convolutional_mlp <regressor-convolutional_mlp>`, :ref:`gaussian_mlp <decoder-gaussian_mlp>`, :ref:`koopman_lstm <decoder-koopman_lstm>`, :ref:`recurrent <decoder-recurrent>`, :ref:`convolutional <decoder-convolutional>`.
:Limitations: Uses the final time step of the last LSTM on unmasked input.

:Module class: ``StackedLSTM``
:Implementation: :ref:`StackedLSTM <impl-rulforge.architectures.encoders.recurrent.StackedLSTM>`
:Constructor: ``(input_dim, hidden_sizes=(32, 64), dropout=0.2, feature_extractor=None, normalize=True, dropout_last=False)``
:Protocols: :ref:`adversarial_censoring <protocol-adversarial_censoring>`, :ref:`anchor_pair_refinement <protocol-anchor_pair_refinement>`, :ref:`supervised <protocol-supervised>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
:Reference: :ref:`Lstm <reference-lstm>`

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_encoder

   component = build_encoder('stacked_lstm', input_dim=4)

.. _encoder-bidirectional_lstm:

bidirectional_lstm
~~~~~~~~~~~~~~~~~~

Concatenates the terminal hidden states from the forward and backward LSTMs.

:Input: Sensor windows (B, T, C)
:Representation: ``vector``. (B, output_size)
:Downstream: Matching raw contracts: :ref:`positive_gaussian <regressor-positive_gaussian>`, :ref:`rul_failure <regressor-rul_failure>`, :ref:`gaussian_mlp <regressor-gaussian_mlp>`, :ref:`sigmoid_linear <regressor-sigmoid_linear>`, :ref:`evidential <regressor-evidential>`, :ref:`siamese_mlp <regressor-siamese_mlp>`, :ref:`bayesian_mlp <regressor-bayesian_mlp>`, :ref:`linear <regressor-linear>`, :ref:`mlp <regressor-mlp>`, :ref:`mlp_vector <regressor-mlp_vector>`, :ref:`dense_column <regressor-dense_column>`, :ref:`recurrent_mlp <regressor-recurrent_mlp>`, :ref:`contrastive_mlp <regressor-contrastive_mlp>`, :ref:`affine <regressor-affine>`, :ref:`koopman_mlp <regressor-koopman_mlp>`, :ref:`convolutional_mlp <regressor-convolutional_mlp>`, :ref:`gaussian_mlp <decoder-gaussian_mlp>`, :ref:`koopman_lstm <decoder-koopman_lstm>`, :ref:`recurrent <decoder-recurrent>`, :ref:`convolutional <decoder-convolutional>`.
:Limitations: The forward pass returns a vector. sequence() exposes the recurrent sequence.

:Module class: ``LSTMEncoder``
:Implementation: :ref:`bidirectional_lstm <impl-rulforge.architectures.encoders.recurrent.bidirectional_lstm>`
:Constructor: ``(input_dim, hidden_dim=24, num_layers=2, dropout=0.1, feature_extractor=None)``
:Protocols: :ref:`supervised <protocol-supervised>`, :ref:`target_distance_contrastive <protocol-target_distance_contrastive>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
:Reference: :ref:`Lstm <reference-lstm>`

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_encoder

   component = build_encoder('bidirectional_lstm', input_dim=4)

.. _encoder-seq2seq_lstm:

seq2seq_lstm
~~~~~~~~~~~~

Preserves the full LSTM sequence and the hidden and cell states for decoder initialization.

:Input: Sensor windows (B, T, C)
:Representation: ``lstm_state``. (B, T, D), ((layers, B, D), (layers, B, D))
:Downstream: Matching raw contracts: :ref:`seq2seq_lstm <decoder-seq2seq_lstm>`.
:Adaptation: The sequence and recurrent state feed the seq2seq decoder along with decoder input.
:Limitations: State and time sequence feed the attention decoder.

:Module class: ``LSTMEncoder``
:Implementation: :ref:`seq2seq_lstm <impl-rulforge.architectures.encoders.recurrent.seq2seq_lstm>`
:Constructor: ``(input_size, num_layers, num_hiddem)``
:Protocols: :ref:`supervised <protocol-supervised>`
:Reference: :ref:`Lstm <reference-lstm>`

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_encoder

   component = build_encoder('seq2seq_lstm', input_size=4, num_layers=2, num_hiddem=4)

.. _encoder-sam_bigru:

sam_bigru
~~~~~~~~~

Computes separate forward and backward GRU sequences in the sensor or label branch.

:Input: Prepared sensor windows (B, T, C) or label sequences (B, T, 1) in the SAM label branch
:Representation: ``bidirectional_sequence``. Two (B, T, hidden_dim) sequences
:Adaptation: SAM combines directional states through prior and posterior networks before Gaussian decoding or RUL regression.
:Limitations: Returns two aligned GRU sequences. The composition selects sensor or label input.

:Module class: ``SAMBiGRU``
:Implementation: :ref:`SAMBiGRU <impl-rulforge.architectures.encoders.sequential.SAMBiGRU>`
:Constructor: ``(input_dim, hidden_dim=128)``
:Protocols: :ref:`sequential_variational <protocol-sequential_variational>`
:Reference: :ref:`Gru <reference-gru>`

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_encoder

   component = build_encoder('sam_bigru', input_dim=4)

.. _encoder-bayesian_lstm:

bayesian_lstm
~~~~~~~~~~~~~

Unrolls an LSTM with Flipout affine gates and exposes weight KL.

:Input: Sensor windows (B, T, C)
:Representation: ``sampled_sequence``. (B, T, hidden_dim) per weight draw
:Adaptation: The Bayesian recurrent predictor selects the final step per weight draw for its Gaussian head.
:Distribution: Flipout Gaussian weight posterior with KL available through kl_loss
:Limitations: Unrolls across the window. The enclosing predictor aggregates posterior draws.

:Module class: ``BayesianLSTM``
:Implementation: :ref:`BayesianLSTM <impl-rulforge.architectures.encoders.bayesian_lstm.BayesianLSTM>`
:Constructor: ``(input_dim, hidden_dim=32, flipout=None, **legacy_flipout)``
:Protocols: :ref:`weight_posterior_regression <protocol-weight_posterior_regression>`
:Reference: :ref:`Flipout <reference-flipout>`

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_encoder

   component = build_encoder('bayesian_lstm', input_dim=4)

Convolutional and convolutional–recurrent
-----------------------------------------

.. _encoder-bayesrul_conv:

bayesrul_conv
~~~~~~~~~~~~~

Applies unpadded two-dimensional convolutions over time and sensor axes before projection.

:Input: Sensor windows (B, T, C)
:Representation: ``vector``. (B, output_size)
:Downstream: Matching raw contracts: :ref:`positive_gaussian <regressor-positive_gaussian>`, :ref:`rul_failure <regressor-rul_failure>`, :ref:`gaussian_mlp <regressor-gaussian_mlp>`, :ref:`sigmoid_linear <regressor-sigmoid_linear>`, :ref:`evidential <regressor-evidential>`, :ref:`siamese_mlp <regressor-siamese_mlp>`, :ref:`bayesian_mlp <regressor-bayesian_mlp>`, :ref:`linear <regressor-linear>`, :ref:`mlp <regressor-mlp>`, :ref:`mlp_vector <regressor-mlp_vector>`, :ref:`dense_column <regressor-dense_column>`, :ref:`recurrent_mlp <regressor-recurrent_mlp>`, :ref:`contrastive_mlp <regressor-contrastive_mlp>`, :ref:`affine <regressor-affine>`, :ref:`koopman_mlp <regressor-koopman_mlp>`, :ref:`convolutional_mlp <regressor-convolutional_mlp>`, :ref:`gaussian_mlp <decoder-gaussian_mlp>`, :ref:`koopman_lstm <decoder-koopman_lstm>`, :ref:`recurrent <decoder-recurrent>`, :ref:`convolutional <decoder-convolutional>`.
:Limitations: Unpadded kernels require enough time steps and sensor channels.

:Module class: ``Conv``
:Implementation: :ref:`Conv <impl-rulforge.architectures.encoders.bayesrul.Conv>`
:Constructor: ``(input_shape, activation='relu', dropout=0.0, bias=True)``
:Protocols: :ref:`supervised <protocol-supervised>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
:Reference: :ref:`Bayesrul <reference-bayesrul>`

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_encoder

   component = build_encoder('bayesrul_conv', input_shape=(11, 18))

.. _encoder-bayesrul_conv2:

bayesrul_conv2
~~~~~~~~~~~~~~

Uses the alternate fixed-window convolutional geometry from the uncertainty benchmark.

:Input: Sensor windows (B, T, C)
:Representation: ``vector``. (B, output_size)
:Downstream: Matching raw contracts: :ref:`positive_gaussian <regressor-positive_gaussian>`, :ref:`rul_failure <regressor-rul_failure>`, :ref:`gaussian_mlp <regressor-gaussian_mlp>`, :ref:`sigmoid_linear <regressor-sigmoid_linear>`, :ref:`evidential <regressor-evidential>`, :ref:`siamese_mlp <regressor-siamese_mlp>`, :ref:`bayesian_mlp <regressor-bayesian_mlp>`, :ref:`linear <regressor-linear>`, :ref:`mlp <regressor-mlp>`, :ref:`mlp_vector <regressor-mlp_vector>`, :ref:`dense_column <regressor-dense_column>`, :ref:`recurrent_mlp <regressor-recurrent_mlp>`, :ref:`contrastive_mlp <regressor-contrastive_mlp>`, :ref:`affine <regressor-affine>`, :ref:`koopman_mlp <regressor-koopman_mlp>`, :ref:`convolutional_mlp <regressor-convolutional_mlp>`, :ref:`gaussian_mlp <decoder-gaussian_mlp>`, :ref:`koopman_lstm <decoder-koopman_lstm>`, :ref:`recurrent <decoder-recurrent>`, :ref:`convolutional <decoder-convolutional>`.
:Limitations: Configured fixed window with a special 10-by-18 architecture path.

:Module class: ``Conv2``
:Implementation: :ref:`Conv2 <impl-rulforge.architectures.encoders.bayesrul.Conv2>`
:Constructor: ``(input_shape, activation='relu', dropout=0.0, bias=True)``
:Protocols: :ref:`supervised <protocol-supervised>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
:Reference: :ref:`Bayesrul <reference-bayesrul>`

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_encoder

   component = build_encoder('bayesrul_conv2', input_shape=(11, 18))

.. _encoder-bayesrul_inception:

bayesrul_inception
~~~~~~~~~~~~~~~~~~

Combines parallel convolution and pooling paths in an Inception-style backbone.

:Input: Sensor windows (B, T, C)
:Representation: ``vector``. (B, output_size)
:Downstream: Matching raw contracts: :ref:`positive_gaussian <regressor-positive_gaussian>`, :ref:`rul_failure <regressor-rul_failure>`, :ref:`gaussian_mlp <regressor-gaussian_mlp>`, :ref:`sigmoid_linear <regressor-sigmoid_linear>`, :ref:`evidential <regressor-evidential>`, :ref:`siamese_mlp <regressor-siamese_mlp>`, :ref:`bayesian_mlp <regressor-bayesian_mlp>`, :ref:`linear <regressor-linear>`, :ref:`mlp <regressor-mlp>`, :ref:`mlp_vector <regressor-mlp_vector>`, :ref:`dense_column <regressor-dense_column>`, :ref:`recurrent_mlp <regressor-recurrent_mlp>`, :ref:`contrastive_mlp <regressor-contrastive_mlp>`, :ref:`affine <regressor-affine>`, :ref:`koopman_mlp <regressor-koopman_mlp>`, :ref:`convolutional_mlp <regressor-convolutional_mlp>`, :ref:`gaussian_mlp <decoder-gaussian_mlp>`, :ref:`koopman_lstm <decoder-koopman_lstm>`, :ref:`recurrent <decoder-recurrent>`, :ref:`convolutional <decoder-convolutional>`.
:Limitations: Fixed window with 18 sensors under the default benchmark guard.

:Module class: ``Inception``
:Implementation: :ref:`Inception <impl-rulforge.architectures.encoders.bayesrul.Inception>`
:Constructor: ``(input_shape, activation='relu', dropout=0.0, bias=True, require_18_sensors=True)``
:Protocols: :ref:`conditional_gaussian_regression <protocol-conditional_gaussian_regression>`, :ref:`supervised <protocol-supervised>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
:Reference: :ref:`Bayesrul <reference-bayesrul>`

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_encoder

   component = build_encoder('bayesrul_inception', input_shape=(11, 18))

.. _encoder-conv_projected_lstm:

conv_projected_lstm
~~~~~~~~~~~~~~~~~~~

Convolves and pools the time axis before recurrent and dense projection.

:Input: Sensor windows (B, T, C)
:Representation: ``vector``. (B, output_size)
:Downstream: Matching raw contracts: :ref:`positive_gaussian <regressor-positive_gaussian>`, :ref:`rul_failure <regressor-rul_failure>`, :ref:`gaussian_mlp <regressor-gaussian_mlp>`, :ref:`sigmoid_linear <regressor-sigmoid_linear>`, :ref:`evidential <regressor-evidential>`, :ref:`siamese_mlp <regressor-siamese_mlp>`, :ref:`bayesian_mlp <regressor-bayesian_mlp>`, :ref:`linear <regressor-linear>`, :ref:`mlp <regressor-mlp>`, :ref:`mlp_vector <regressor-mlp_vector>`, :ref:`dense_column <regressor-dense_column>`, :ref:`recurrent_mlp <regressor-recurrent_mlp>`, :ref:`contrastive_mlp <regressor-contrastive_mlp>`, :ref:`affine <regressor-affine>`, :ref:`koopman_mlp <regressor-koopman_mlp>`, :ref:`convolutional_mlp <regressor-convolutional_mlp>`, :ref:`gaussian_mlp <decoder-gaussian_mlp>`, :ref:`koopman_lstm <decoder-koopman_lstm>`, :ref:`recurrent <decoder-recurrent>`, :ref:`convolutional <decoder-convolutional>`.
:Limitations: Kernel and pooling geometry must leave a usable time axis.

:Module class: ``torch.nn.Sequential``
:Implementation: :ref:`conv_projected_lstm <impl-rulforge.architectures.encoders.projected_recurrent.conv_projected_lstm>`
:Constructor: ``(input_shape, n_conv_layers, initial_convolutional_size, layers_recurrent, hidden_size, dense_layer_size, dropout, kernel_size, pool_size, dense_activation)``
:Protocols: :ref:`supervised <protocol-supervised>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
:Reference: :ref:`Ceruleo <reference-ceruleo>`

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_encoder

   component = build_encoder(
       'conv_projected_lstm',
       n_conv_layers=3,
       initial_convolutional_size=64,
       layers_recurrent=[32, 32],
       hidden_size=[10, 15],
       dense_layer_size=50,
       dropout=0.1,
       input_shape=(8, 4),
       kernel_size=2,
       pool_size=2,
       dense_activation='relu',
   )

.. _encoder-inception_time:

inception_time
~~~~~~~~~~~~~~

Stacks multiscale temporal inception modules with optional bottlenecks and residual connections.

:Input: Sensor windows (B, T, C)
:Representation: ``vector``. (B, output_size)
:Downstream: Matching raw contracts: :ref:`positive_gaussian <regressor-positive_gaussian>`, :ref:`rul_failure <regressor-rul_failure>`, :ref:`gaussian_mlp <regressor-gaussian_mlp>`, :ref:`sigmoid_linear <regressor-sigmoid_linear>`, :ref:`evidential <regressor-evidential>`, :ref:`siamese_mlp <regressor-siamese_mlp>`, :ref:`bayesian_mlp <regressor-bayesian_mlp>`, :ref:`linear <regressor-linear>`, :ref:`mlp <regressor-mlp>`, :ref:`mlp_vector <regressor-mlp_vector>`, :ref:`dense_column <regressor-dense_column>`, :ref:`recurrent_mlp <regressor-recurrent_mlp>`, :ref:`contrastive_mlp <regressor-contrastive_mlp>`, :ref:`affine <regressor-affine>`, :ref:`koopman_mlp <regressor-koopman_mlp>`, :ref:`convolutional_mlp <regressor-convolutional_mlp>`, :ref:`gaussian_mlp <decoder-gaussian_mlp>`, :ref:`koopman_lstm <decoder-koopman_lstm>`, :ref:`recurrent <decoder-recurrent>`, :ref:`convolutional <decoder-convolutional>`.
:Limitations: Fixed input geometry and stacked Inception blocks.

:Module class: ``torch.nn.Sequential``
:Implementation: :ref:`inception_time <impl-rulforge.architectures.encoders.temporal_convolution.inception_time>`
:Constructor: ``(input_shape, nb_filters, use_residual, use_bottleneck, depth, kernel_size, bottleneck_size, inception_number)``
:Protocols: :ref:`supervised <protocol-supervised>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
:Reference: :ref:`Inception time <reference-inception-time>`

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_encoder

   component = build_encoder(
       'inception_time',
       nb_filters=32,
       use_residual=True,
       use_bottleneck=True,
       depth=6,
       kernel_size=41,
       bottleneck_size=32,
       inception_number=3,
       input_shape=(8, 4),
   )

.. _encoder-residual_shrinkage_lstm:

residual_shrinkage_lstm
~~~~~~~~~~~~~~~~~~~~~~~

Fuses residual shrinkage convolutional features with a recurrent branch.

:Input: Sensor windows (B, T, C)
:Representation: ``vector``. (B, output_size)
:Downstream: Matching raw contracts: :ref:`positive_gaussian <regressor-positive_gaussian>`, :ref:`rul_failure <regressor-rul_failure>`, :ref:`gaussian_mlp <regressor-gaussian_mlp>`, :ref:`sigmoid_linear <regressor-sigmoid_linear>`, :ref:`evidential <regressor-evidential>`, :ref:`siamese_mlp <regressor-siamese_mlp>`, :ref:`bayesian_mlp <regressor-bayesian_mlp>`, :ref:`linear <regressor-linear>`, :ref:`mlp <regressor-mlp>`, :ref:`mlp_vector <regressor-mlp_vector>`, :ref:`dense_column <regressor-dense_column>`, :ref:`recurrent_mlp <regressor-recurrent_mlp>`, :ref:`contrastive_mlp <regressor-contrastive_mlp>`, :ref:`affine <regressor-affine>`, :ref:`koopman_mlp <regressor-koopman_mlp>`, :ref:`convolutional_mlp <regressor-convolutional_mlp>`, :ref:`gaussian_mlp <decoder-gaussian_mlp>`, :ref:`koopman_lstm <decoder-koopman_lstm>`, :ref:`recurrent <decoder-recurrent>`, :ref:`convolutional <decoder-convolutional>`.
:Limitations: Fixed input geometry for the convolutional and recurrent branches.

:Module class: ``ResidualShrinkageLSTM``
:Implementation: :ref:`ResidualShrinkageLSTM <impl-rulforge.architectures.encoders.projected_recurrent.ResidualShrinkageLSTM>`
:Constructor: ``(input_shape, convolutional_kernels, recurrent_width, dense_dimension, dense_activation, l2)``
:Protocols: :ref:`supervised <protocol-supervised>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
:Reference: :ref:`Ceruleo <reference-ceruleo>`

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_encoder

   component = build_encoder(
       'residual_shrinkage_lstm',
       input_shape=(8, 4),
       convolutional_kernels=[16, 32],
       recurrent_width=20,
       dense_dimension=64,
       dense_activation='relu',
       l2=0.0001,
   )

.. _encoder-multiview_cnn:

multiview_cnn
~~~~~~~~~~~~~

Flattens features from convolutional views with different temporal kernels.

:Input: Sensor windows (B, T, C)
:Representation: ``vector``. (B, output_size)
:Downstream: Matching raw contracts: :ref:`positive_gaussian <regressor-positive_gaussian>`, :ref:`rul_failure <regressor-rul_failure>`, :ref:`gaussian_mlp <regressor-gaussian_mlp>`, :ref:`sigmoid_linear <regressor-sigmoid_linear>`, :ref:`evidential <regressor-evidential>`, :ref:`siamese_mlp <regressor-siamese_mlp>`, :ref:`bayesian_mlp <regressor-bayesian_mlp>`, :ref:`linear <regressor-linear>`, :ref:`mlp <regressor-mlp>`, :ref:`mlp_vector <regressor-mlp_vector>`, :ref:`dense_column <regressor-dense_column>`, :ref:`recurrent_mlp <regressor-recurrent_mlp>`, :ref:`contrastive_mlp <regressor-contrastive_mlp>`, :ref:`affine <regressor-affine>`, :ref:`koopman_mlp <regressor-koopman_mlp>`, :ref:`convolutional_mlp <regressor-convolutional_mlp>`, :ref:`gaussian_mlp <decoder-gaussian_mlp>`, :ref:`koopman_lstm <decoder-koopman_lstm>`, :ref:`recurrent <decoder-recurrent>`, :ref:`convolutional <decoder-convolutional>`.
:Limitations: The fixed window length and view kernels determine the flattened width.

:Module class: ``torch.nn.Sequential``
:Implementation: :ref:`multiview_cnn <impl-rulforge.architectures.encoders.temporal_convolution.multiview_cnn>`
:Constructor: ``(input_shape, view_kernels, projection=())``
:Protocols: :ref:`supervised <protocol-supervised>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
:Reference: :ref:`Ceruleo <reference-ceruleo>`

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_encoder

   component = build_encoder('multiview_cnn', input_shape=(8, 4), view_kernels=[2, 3, 5])

.. _encoder-multiscale_conv:

multiscale_conv
~~~~~~~~~~~~~~~

Combines configurable parallel temporal scales before further convolutions and dense projection.

:Input: Sensor windows (B, T, C)
:Representation: ``vector``. (B, output_size)
:Downstream: Matching raw contracts: :ref:`positive_gaussian <regressor-positive_gaussian>`, :ref:`rul_failure <regressor-rul_failure>`, :ref:`gaussian_mlp <regressor-gaussian_mlp>`, :ref:`sigmoid_linear <regressor-sigmoid_linear>`, :ref:`evidential <regressor-evidential>`, :ref:`siamese_mlp <regressor-siamese_mlp>`, :ref:`bayesian_mlp <regressor-bayesian_mlp>`, :ref:`linear <regressor-linear>`, :ref:`mlp <regressor-mlp>`, :ref:`mlp_vector <regressor-mlp_vector>`, :ref:`dense_column <regressor-dense_column>`, :ref:`recurrent_mlp <regressor-recurrent_mlp>`, :ref:`contrastive_mlp <regressor-contrastive_mlp>`, :ref:`affine <regressor-affine>`, :ref:`koopman_mlp <regressor-koopman_mlp>`, :ref:`convolutional_mlp <regressor-convolutional_mlp>`, :ref:`gaussian_mlp <decoder-gaussian_mlp>`, :ref:`koopman_lstm <decoder-koopman_lstm>`, :ref:`recurrent <decoder-recurrent>`, :ref:`convolutional <decoder-convolutional>`.
:Limitations: Temporal kernels must fit the progressively reduced time axis.

:Module class: ``torch.nn.Sequential``
:Implementation: :ref:`multiscale_conv <impl-rulforge.architectures.encoders.temporal_convolution.multiscale_conv>`
:Constructor: ``(input_shape, n_msblocks, scales, n_hidden, l2, dropout, activation, convolutional_layers, output_kernel, dense_dimension, dense_activation)``
:Protocols: :ref:`supervised <protocol-supervised>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
:Reference: :ref:`Ceruleo <reference-ceruleo>`

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_encoder

   component = build_encoder(
       'multiscale_conv',
       n_msblocks=1,
       scales=[2, 3],
       n_hidden=5,
       l2=0.5,
       dropout=0.5,
       activation='relu',
       input_shape=(8, 4),
       convolutional_layers=[[10, 10]],
       output_kernel=3,
       dense_dimension=64,
       dense_activation='tanh',
   )

.. _encoder-xcm:

xcm
~~~

Fuses a sensor-wise spatial branch and a temporal convolutional branch.

:Input: Sensor windows (B, T, C)
:Representation: ``vector``. (B, output_size)
:Downstream: Matching raw contracts: :ref:`positive_gaussian <regressor-positive_gaussian>`, :ref:`rul_failure <regressor-rul_failure>`, :ref:`gaussian_mlp <regressor-gaussian_mlp>`, :ref:`sigmoid_linear <regressor-sigmoid_linear>`, :ref:`evidential <regressor-evidential>`, :ref:`siamese_mlp <regressor-siamese_mlp>`, :ref:`bayesian_mlp <regressor-bayesian_mlp>`, :ref:`linear <regressor-linear>`, :ref:`mlp <regressor-mlp>`, :ref:`mlp_vector <regressor-mlp_vector>`, :ref:`dense_column <regressor-dense_column>`, :ref:`recurrent_mlp <regressor-recurrent_mlp>`, :ref:`contrastive_mlp <regressor-contrastive_mlp>`, :ref:`affine <regressor-affine>`, :ref:`koopman_mlp <regressor-koopman_mlp>`, :ref:`convolutional_mlp <regressor-convolutional_mlp>`, :ref:`gaussian_mlp <decoder-gaussian_mlp>`, :ref:`koopman_lstm <decoder-koopman_lstm>`, :ref:`recurrent <decoder-recurrent>`, :ref:`convolutional <decoder-convolutional>`.
:Limitations: Fixed geometry for the spatial and temporal branches. The XCM preset exposes explanations.

:Module class: ``XCMEncoder``
:Implementation: :ref:`XCMEncoder <impl-rulforge.architectures.encoders.temporal_convolution.XCMEncoder>`
:Constructor: ``(input_shape, n_filters, filter_window, dense_activation)``
:Protocols: :ref:`supervised <protocol-supervised>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
:Reference: :ref:`Ceruleo <reference-ceruleo>`

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_encoder

   component = build_encoder(
       'xcm',
       n_filters=128,
       filter_window=7,
       input_shape=(8, 4),
       dense_activation='relu',
   )

.. _encoder-temporal_conv:

temporal_conv
~~~~~~~~~~~~~

Reduces the time axis through valid convolutions and projects the final features.

:Input: Sensor windows (B, T, C)
:Representation: ``vector``. (B, output_size)
:Downstream: Matching raw contracts: :ref:`positive_gaussian <regressor-positive_gaussian>`, :ref:`rul_failure <regressor-rul_failure>`, :ref:`gaussian_mlp <regressor-gaussian_mlp>`, :ref:`sigmoid_linear <regressor-sigmoid_linear>`, :ref:`evidential <regressor-evidential>`, :ref:`siamese_mlp <regressor-siamese_mlp>`, :ref:`bayesian_mlp <regressor-bayesian_mlp>`, :ref:`linear <regressor-linear>`, :ref:`mlp <regressor-mlp>`, :ref:`mlp_vector <regressor-mlp_vector>`, :ref:`dense_column <regressor-dense_column>`, :ref:`recurrent_mlp <regressor-recurrent_mlp>`, :ref:`contrastive_mlp <regressor-contrastive_mlp>`, :ref:`affine <regressor-affine>`, :ref:`koopman_mlp <regressor-koopman_mlp>`, :ref:`convolutional_mlp <regressor-convolutional_mlp>`, :ref:`gaussian_mlp <decoder-gaussian_mlp>`, :ref:`koopman_lstm <decoder-koopman_lstm>`, :ref:`recurrent <decoder-recurrent>`, :ref:`convolutional <decoder-convolutional>`.
:Limitations: Valid kernels must fit the progressively reduced time axis.

:Module class: ``torch.nn.Sequential``
:Implementation: :ref:`temporal_conv <impl-rulforge.architectures.encoders.temporal_convolution.temporal_conv>`
:Constructor: ``(input_shape, convolutional_layers, dropout, dense_dimension, convolutional_activation, output_kernel)``
:Protocols: :ref:`supervised <protocol-supervised>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
:Reference: :ref:`Ceruleo <reference-ceruleo>`

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_encoder

   component = build_encoder(
       'temporal_conv',
       convolutional_layers=[[10, 10], [10, 10], [10, 10]],
       dropout=0.5,
       dense_dimension=100,
       convolutional_activation='tanh',
       input_shape=(8, 4),
       output_kernel=3,
   )

.. _encoder-pooled_conv:

pooled_conv
~~~~~~~~~~~

Projects with a temporal convolution and averages the feature map over time.

:Input: Sensor windows (B, T, C)
:Representation: ``vector``. (B, output_size)
:Downstream: Matching raw contracts: :ref:`positive_gaussian <regressor-positive_gaussian>`, :ref:`rul_failure <regressor-rul_failure>`, :ref:`gaussian_mlp <regressor-gaussian_mlp>`, :ref:`sigmoid_linear <regressor-sigmoid_linear>`, :ref:`evidential <regressor-evidential>`, :ref:`siamese_mlp <regressor-siamese_mlp>`, :ref:`bayesian_mlp <regressor-bayesian_mlp>`, :ref:`linear <regressor-linear>`, :ref:`mlp <regressor-mlp>`, :ref:`mlp_vector <regressor-mlp_vector>`, :ref:`dense_column <regressor-dense_column>`, :ref:`recurrent_mlp <regressor-recurrent_mlp>`, :ref:`contrastive_mlp <regressor-contrastive_mlp>`, :ref:`affine <regressor-affine>`, :ref:`koopman_mlp <regressor-koopman_mlp>`, :ref:`convolutional_mlp <regressor-convolutional_mlp>`, :ref:`gaussian_mlp <decoder-gaussian_mlp>`, :ref:`koopman_lstm <decoder-koopman_lstm>`, :ref:`recurrent <decoder-recurrent>`, :ref:`convolutional <decoder-convolutional>`.
:Limitations: Global average pooling collapses the convolution time axis.

:Module class: ``PooledConv``
:Implementation: :ref:`PooledConv <impl-rulforge.architectures.encoders.siamese.PooledConv>`
:Constructor: ``(input_dim, embed_dim=128, kernel_size=10, feature_extractor=None)``
:Protocols: :ref:`paired_regression <protocol-paired_regression>`, :ref:`supervised <protocol-supervised>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
:Reference: Local construction or standard operation. A specific reference is unassigned.

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_encoder

   component = build_encoder('pooled_conv', input_dim=4)

.. _encoder-convolutional:

convolutional
~~~~~~~~~~~~~

Stacks temporal convolutions with alternating padding, then flattens and projects the maps.

:Input: Sensor windows (B, C, T) in direct calls
:Representation: ``vector``. (B, output_size)
:Downstream: Matching raw contracts: :ref:`positive_gaussian <regressor-positive_gaussian>`, :ref:`rul_failure <regressor-rul_failure>`, :ref:`gaussian_mlp <regressor-gaussian_mlp>`, :ref:`sigmoid_linear <regressor-sigmoid_linear>`, :ref:`evidential <regressor-evidential>`, :ref:`siamese_mlp <regressor-siamese_mlp>`, :ref:`bayesian_mlp <regressor-bayesian_mlp>`, :ref:`linear <regressor-linear>`, :ref:`mlp <regressor-mlp>`, :ref:`mlp_vector <regressor-mlp_vector>`, :ref:`dense_column <regressor-dense_column>`, :ref:`recurrent_mlp <regressor-recurrent_mlp>`, :ref:`contrastive_mlp <regressor-contrastive_mlp>`, :ref:`affine <regressor-affine>`, :ref:`koopman_mlp <regressor-koopman_mlp>`, :ref:`convolutional_mlp <regressor-convolutional_mlp>`, :ref:`gaussian_mlp <decoder-gaussian_mlp>`, :ref:`koopman_lstm <decoder-koopman_lstm>`, :ref:`recurrent <decoder-recurrent>`, :ref:`convolutional <decoder-convolutional>`.
:Limitations: Alternating convolutions constrain usable window length. Use a preset with a channel-first adapter, or supply a custom adapted encoder.

:Module class: ``Encoder``
:Implementation: :ref:`Encoder <impl-rulforge.architectures.encoders.convolutional.Encoder>`
:Constructor: ``(in_channels, base_filters, kernel_size, num_layers, latent_dim, seq_len, dropout, norm_outputs)``
:Protocols: :ref:`contrastive_divergence <protocol-contrastive_divergence>`, :ref:`pair_distance_pretraining <protocol-pair_distance_pretraining>`, :ref:`paired_window_reconstruction <protocol-paired_window_reconstruction>`, :ref:`supervised <protocol-supervised>`
:Reference: Local construction or standard operation. A specific reference is unassigned.

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_encoder

   component = build_encoder(
       'convolutional',
       in_channels=4,
       base_filters=4,
       kernel_size=3,
       num_layers=2,
       latent_dim=4,
       seq_len=8,
       dropout=0.1,
       norm_outputs=True,
   )

Attention and Transformer
-------------------------

.. _encoder-gated_transformer:

gated_transformer
~~~~~~~~~~~~~~~~~

Embeds patches and uses gated Transformer blocks for a fixed-geometry vector. The preset combines two branches.

:Input: Sensor windows (B, T, C)
:Representation: ``transformer_vector``. (B, head_output)
:Adaptation: The dual-stream Transformer concatenates branch vectors before its linear head.
:Limitations: Fixed input length and channels. The preset fuses time and sensor branches.

:Module class: ``GatedTransformerEncoder``
:Implementation: :ref:`GatedTransformerEncoder <impl-rulforge.architectures.encoders.gated_transformer.GatedTransformerEncoder>`
:Constructor: ``(seq_size=50, patch_size=10, in_chans=14, embed_dim=128, depth=2, num_heads=4, decoder_embed_dim=50, decoder_depth=8, decoder_num_heads=4, norm_layer=<class 'torch.nn.modules.normalization.LayerNorm'>, batch_size=20, feature_extractor=None, head_hidden=50, head_output=10, dropout=0.1, max_positions=1024, gating_kernel=3)``
:Protocols: :ref:`supervised <protocol-supervised>`
:Reference: :ref:`Transformer <reference-transformer>`

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_encoder

   component = build_encoder(
       'gated_transformer',
       seq_size=8,
       in_chans=4,
       embed_dim=8,
       head_output=4,
       depth=1,
       num_heads=2,
   )

.. _encoder-ranking_lstm:

ranking_lstm
~~~~~~~~~~~~

Applies time and feature attention around recurrent layers and returns the sequence and a summary.

:Input: Sensor windows (B, T, C)
:Representation: ``ranking_sequence``. (B, T, D) and (B, D)
:Adaptation: The ordinal composition pools or selects a summary before its point heads.
:Limitations: Ordinal training uses tuplets. The ranking composition can reuse extracted inputs.

:Module class: ``RankingAttentionEncoder``
:Implementation: :ref:`RankingAttentionEncoder <impl-rulforge.architectures.encoders.ranking.RankingAttentionEncoder>`
:Constructor: ``(input_dim: int, seq_len, embbedded_dim=32, hidden_size1: int = 64, hidden_size2: int = 32, att_time_size: int = 32, att_feat_size: int = 4, dropout: float = 0.1, feature_extractor=None)``
:Protocols: :ref:`ordinal_pretraining <protocol-ordinal_pretraining>`
:Reference: :ref:`Lstm <reference-lstm>`

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_encoder

   component = build_encoder(
       'ranking_lstm',
       input_dim=4,
       seq_len=8,
       embbedded_dim=4,
       hidden_size2=4,
   )

.. _encoder-similarity_attention:

similarity_attention
~~~~~~~~~~~~~~~~~~~~

Uses stacked attention blocks on padded sensor histories with an optional validity mask.

:Input: Sensor windows (B, T, C)
:Representation: ``masked_sequence``. (B, T, hidden_dims[-1])
:Mask: Optional Boolean validity mask (B, T)
:Downstream: Matching raw contracts: :ref:`health_indicator <regressor-health_indicator>`, :ref:`similarity_attention <decoder-similarity_attention>`.
:Limitations: Attention uses an optional validity mask for padded histories.

:Module class: ``SimilarityEncoder``
:Implementation: :ref:`SimilarityEncoder <impl-rulforge.architectures.encoders.similarity.SimilarityEncoder>`
:Constructor: ``(input_dim, hidden_dims, num_heads, dropout=0.2)``
:Protocols: :ref:`health_indicator_reconstruction <protocol-health_indicator_reconstruction>`
:Reference: :ref:`Transformer <reference-transformer>`

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_encoder

   component = build_encoder(
       'similarity_attention',
       input_dim=4,
       hidden_dims=[6, 4],
       num_heads=2,
   )

Variational and stochastic
--------------------------

.. _encoder-masked_variational_lstm:

masked_variational_lstm
~~~~~~~~~~~~~~~~~~~~~~~

Uses a masked bidirectional LSTM and projects its output to Gaussian mean and log variance.

:Input: Sensor windows (B, T, C)
:Representation: ``logvar_vector``. Two (B, latent_dim) tensors
:Mask: Implicit mask for all-channel -99 at a time step
:Adaptation: The masked variational readout samples a vector before its dense head.
:Distribution: Diagonal Gaussian mean and log variance
:Limitations: Masks a time step when every channel equals -99.

:Module class: ``MaskedVariationalLSTM``
:Implementation: :ref:`MaskedVariationalLSTM <impl-rulforge.architectures.encoders.nahuel_rvae.MaskedVariationalLSTM>`
:Constructor: ``(input_dim, hidden_dim=300, latent_dim=2)``
:Protocols: :ref:`variational_readout <protocol-variational_readout>`
:Reference: :ref:`Variational <reference-variational>`

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_encoder

   component = build_encoder(
       'masked_variational_lstm',
       input_dim=4,
       hidden_dim=6,
       latent_dim=4,
   )

.. _encoder-gaussian_lstm:

gaussian_lstm
~~~~~~~~~~~~~

Uses recurrent features with optional attention to parameterize a diagonal Gaussian latent.

:Input: Sensor windows (B, T, C)
:Representation: ``normal``. Two (B, num_hidden2_lstm) tensors
:Adaptation: The variational compositions sample vectors for recurrent reconstruction and RUL readouts.
:Distribution: Diagonal Gaussian location and positive scale
:Limitations: Optional prepared-input return is used by the reconstruction plan.

:Module class: ``ProbabilisticLSTM``
:Implementation: :ref:`gaussian_lstm <impl-rulforge.architectures.encoders.probabilistic_lstm.gaussian_lstm>`
:Constructor: ``(input_dim, seq_len, num_layers_1_lstm=3, num_hidden_1_lstm=32, num_hidden2_lstm=32, num_layers2_lstm=1, attention_size=4, dropout=0.2, precomputed_features=False, patch_size=64, feature_extractor=None, attention=False)``
:Protocols: :ref:`joint_variational_reconstruction <protocol-joint_variational_reconstruction>`, :ref:`variational_latent_dynamics <protocol-variational_latent_dynamics>`
:Reference: :ref:`Variational <reference-variational>`

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_encoder

   component = build_encoder(
       'gaussian_lstm',
       input_dim=4,
       seq_len=8,
       num_hidden2_lstm=4,
       attention=True,
   )

.. _encoder-cvae_features:

cvae_features
~~~~~~~~~~~~~

Applies a dense network at each time step and produces Gaussian parameters. Its intermediate features feed the frozen GRU preset.

:Input: Sensor windows (B, T, C)
:Representation: ``feature_logvar_sequence``. Two (B, T, latent_dim) tensors, mean and log variance
:Adaptation: The reconstruction path samples Gaussian parameters. Downstream regression calls the encoder's intermediate feature path and supplies a sequence to the GRU.
:Distribution: Diagonal Gaussian mean and log variance. The GRU preset reads intermediate features.
:Limitations: Per-time-step dense encoder used in independent labelled and unlabelled branches.

:Module class: ``DenseVariationalEncoder``
:Implementation: :ref:`cvae_features <impl-rulforge.architectures.encoders.variational_dense.cvae_features>`
:Constructor: ``(input_dim, latent_dim=7, encoder_hidden_dim=10, feature_dim=7, dropout=0.5)``
:Protocols: :ref:`variational_reconstruction_transfer <protocol-variational_reconstruction_transfer>`
:Reference: :ref:`Variational <reference-variational>`

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_encoder

   component = build_encoder('cvae_features', input_dim=4)

.. _encoder-corrected_cvae:

corrected_cvae
~~~~~~~~~~~~~~

Uses a revised time-distributed dense network whose latent means feed the downstream LSTM.

:Input: Sensor windows (B, T, C)
:Representation: ``logvar_sequence``. Two (B, T, latent_dim) tensors, mean and log variance
:Adaptation: The reconstruction path samples Gaussian parameters. The downstream LSTM receives the latent mean sequence.
:Distribution: Diagonal Gaussian mean and log variance
:Limitations: Per-time-step dense encoder used in independent labelled and unlabelled branches.

:Module class: ``DenseVariationalEncoder``
:Implementation: :ref:`corrected_cvae <impl-rulforge.architectures.encoders.variational_dense.corrected_cvae>`
:Constructor: ``(input_dim, latent_dim=7, dropout=0.5, hidden_dim=10)``
:Protocols: :ref:`variational_reconstruction_transfer <protocol-variational_reconstruction_transfer>`
:Reference: :ref:`Variational <reference-variational>`

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_encoder

   component = build_encoder('corrected_cvae', input_dim=4)

Dynamical representations
-------------------------

.. _encoder-koopman_lstm:

koopman_lstm
~~~~~~~~~~~~

Projects the final LSTM state into observables advanced by a separate dynamics operator.

:Input: Sensor windows (B, T, C)
:Representation: ``vector``. (B, output_size)
:Downstream: Matching raw contracts: :ref:`positive_gaussian <regressor-positive_gaussian>`, :ref:`rul_failure <regressor-rul_failure>`, :ref:`gaussian_mlp <regressor-gaussian_mlp>`, :ref:`sigmoid_linear <regressor-sigmoid_linear>`, :ref:`evidential <regressor-evidential>`, :ref:`siamese_mlp <regressor-siamese_mlp>`, :ref:`bayesian_mlp <regressor-bayesian_mlp>`, :ref:`linear <regressor-linear>`, :ref:`mlp <regressor-mlp>`, :ref:`mlp_vector <regressor-mlp_vector>`, :ref:`dense_column <regressor-dense_column>`, :ref:`recurrent_mlp <regressor-recurrent_mlp>`, :ref:`contrastive_mlp <regressor-contrastive_mlp>`, :ref:`affine <regressor-affine>`, :ref:`koopman_mlp <regressor-koopman_mlp>`, :ref:`convolutional_mlp <regressor-convolutional_mlp>`, :ref:`gaussian_mlp <decoder-gaussian_mlp>`, :ref:`koopman_lstm <decoder-koopman_lstm>`, :ref:`recurrent <decoder-recurrent>`, :ref:`convolutional <decoder-convolutional>`.
:Limitations: Projects the last recurrent state to the configured observable width.

:Module class: ``LSTMEncoder``
:Implementation: :ref:`koopman_lstm <impl-rulforge.architectures.encoders.recurrent.koopman_lstm>`
:Constructor: ``(input_dim, output_size=32, hidden_dim=128, num_layers=2, dropout=0.1)``
:Protocols: :ref:`conditioned_dynamics_reconstruction <protocol-conditioned_dynamics_reconstruction>`, :ref:`supervised <protocol-supervised>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
:Reference: :ref:`Koopman <reference-koopman>`

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_encoder

   component = build_encoder('koopman_lstm', input_dim=4)

.. _encoder-diffusion_lstm:

diffusion_lstm
~~~~~~~~~~~~~~

Produces latent locations and positive diffusion coefficients for time-gap-scaled displacement.

:Input: Sensor windows (B, T, C)
:Representation: ``diffusion``. Two (B, num_hidden2_lstm) tensors
:Downstream: Matching raw contracts: :ref:`gaussian_linear <regressor-gaussian_linear>`.
:Distribution: Location and positive diffusion coefficient
:Limitations: Variance of displacement depends on the time gap, supplied by the temporal plan.

:Module class: ``ProbabilisticLSTM``
:Implementation: :ref:`diffusion_lstm <impl-rulforge.architectures.encoders.probabilistic_lstm.diffusion_lstm>`
:Constructor: ``(input_dim, seq_len, num_layers_1_lstm=3, num_hidden_1_lstm=64, num_hidden2_lstm=4, num_layers2_lstm=1, attention_size=4, dropout=0.1, precomputed_features=False, patch_size=64, feature_extractor=None)``
:Protocols: :ref:`diffusion_pretraining <protocol-diffusion_pretraining>`
:Reference: Local construction or standard operation. A specific reference is unassigned.

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_encoder

   component = build_encoder('diffusion_lstm', input_dim=4, seq_len=8)

Energy-based and bottleneck encoders
------------------------------------

.. _encoder-convolutional_rbm:

convolutional_rbm
~~~~~~~~~~~~~~~~~

Computes a convolutional hidden map and exposes visible and hidden phases for contrastive divergence.

:Input: Sensor windows (B, T, C)
:Representation: ``feature_map``. (B, filters, T - 2)
:Adaptation: Contrastive divergence transfers trained filters and hidden biases to a CNN. Its predictor has a separate vector encoder.
:Distribution: RBM phase sampling is separate from the feature map
:Limitations: Convolutional hidden map. Contrastive divergence also uses phase statistics.

:Module class: ``ConvolutionalRBM``
:Implementation: :ref:`ConvolutionalRBM <impl-rulforge.architectures.encoders.rbm.ConvolutionalRBM>`
:Constructor: ``(channels, filters, feature_extractor=None)``
:Protocols: :ref:`contrastive_divergence <protocol-contrastive_divergence>`
:Reference: :ref:`Rbm <reference-rbm>`

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_encoder

   component = build_encoder('convolutional_rbm', channels=4, filters=5)

.. _encoder-qdr_temporal:

qdr_temporal
~~~~~~~~~~~~

Pools temporal convolutions into a quantum or classical bottleneck of width equal to the qubit count.

:Input: Sensor windows (B, T, C)
:Representation: ``vector``. (B, output_size)
:Downstream: Matching raw contracts: :ref:`positive_gaussian <regressor-positive_gaussian>`, :ref:`rul_failure <regressor-rul_failure>`, :ref:`gaussian_mlp <regressor-gaussian_mlp>`, :ref:`sigmoid_linear <regressor-sigmoid_linear>`, :ref:`evidential <regressor-evidential>`, :ref:`siamese_mlp <regressor-siamese_mlp>`, :ref:`bayesian_mlp <regressor-bayesian_mlp>`, :ref:`linear <regressor-linear>`, :ref:`mlp <regressor-mlp>`, :ref:`mlp_vector <regressor-mlp_vector>`, :ref:`dense_column <regressor-dense_column>`, :ref:`recurrent_mlp <regressor-recurrent_mlp>`, :ref:`contrastive_mlp <regressor-contrastive_mlp>`, :ref:`affine <regressor-affine>`, :ref:`koopman_mlp <regressor-koopman_mlp>`, :ref:`convolutional_mlp <regressor-convolutional_mlp>`, :ref:`gaussian_mlp <decoder-gaussian_mlp>`, :ref:`koopman_lstm <decoder-koopman_lstm>`, :ref:`recurrent <decoder-recurrent>`, :ref:`convolutional <decoder-convolutional>`.
:Limitations: Output width equals qubits. The quantum bottleneck requires TorchQuantum. Classical controls share the front end.

:Module class: ``CompactTemporalEncoder``
:Implementation: :ref:`CompactTemporalEncoder <impl-rulforge.architectures.encoders.qdr.CompactTemporalEncoder>`
:Constructor: ``(input_shape, width=8, qubits=4, blocks=2, bottleneck='quantum', hidden=16, dropout=0.0, entangle=True, reupload=True)``
:Protocols: :ref:`supervised <protocol-supervised>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
:Reference: Local construction or standard operation. A specific reference is unassigned.

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_encoder

   component = build_encoder('qdr_temporal', input_shape=(8, 4), bottleneck='mlp')

Graph-based feature extraction
------------------------------

Graph feature extractors are integrated with graph prediction models and are available through the selectors below. Model input after graph preparation is (B, nodes, T). These backbones use the shared graph regression protocol.

.. list-table:: Integrated graph backbones
   :header-rows: 1

   * - Model
     - Implementation
     - Regression head
   * - :ref:`ASTGCNN <model-ASTGCNN>`
     - :ref:`ASTGCNN <impl-rulforge.architectures.graph.astgcnn.ASTGCNN>`
     - :ref:`linear <regressor-linear>`
   * - :ref:`DVGTformer <model-DVGTformer>`
     - :ref:`DVGTformer <impl-rulforge.architectures.graph.dvgtformer.DVGTformer>`
     - :ref:`dense_column <regressor-dense_column>`
   * - :ref:`FC_STGNN <model-FC_STGNN>`
     - :ref:`FCSTGNN <impl-rulforge.architectures.graph.fc_stgnn.FCSTGNN>`
     - :ref:`dense_column <regressor-dense_column>`
   * - :ref:`GRU_CM <model-GRU_CM>`
     - :ref:`GRUCM <impl-rulforge.architectures.graph.gru_cm.GRUCM>`
     - :ref:`linear <regressor-linear>`
   * - :ref:`HAGCN <model-HAGCN>`
     - :ref:`HAGCN <impl-rulforge.architectures.graph.hagcn.HAGCN>`
     - :ref:`dense_column <regressor-dense_column>`
   * - :ref:`HierCorrPool <model-HierCorrPool>`
     - :ref:`HierCorrPool <impl-rulforge.architectures.graph.hiercorrpool.HierCorrPool>`
     - :ref:`linear <regressor-linear>`
   * - :ref:`LOGO <model-LOGO>`
     - :ref:`LOGO <impl-rulforge.architectures.graph.logo.LOGO>`
     - :ref:`linear <regressor-linear>`
   * - :ref:`RGCNU <model-RGCNU>`
     - :ref:`RGCNU <impl-rulforge.architectures.graph.rgcnu.RGCNU>`
     - :ref:`linear <regressor-linear>`
   * - :ref:`STAGNN <model-STAGNN>`
     - :ref:`STAGNN <impl-rulforge.architectures.graph.stagnn.STAGNN>`
     - :ref:`linear <regressor-linear>`
   * - :ref:`STFA <model-STFA>`
     - :ref:`STFA <impl-rulforge.architectures.graph.stfa.STFA>`
     - :ref:`linear <regressor-linear>`
   * - :ref:`STGNN <model-STGNN>`
     - :ref:`STGNN <impl-rulforge.architectures.graph.stgnn.STGNN>`
     - :ref:`linear <regressor-linear>`
   * - :ref:`ST_Conv <model-ST_Conv>`
     - :ref:`STConv <impl-rulforge.architectures.graph.st_conv.STConv>`
     - :ref:`linear <regressor-linear>`
