Decoders
========

Window reconstruction accepts the recurrent and Koopman LSTM decoders. Specialized protocols connect other decoders through their own adapters.

.. list-table:: Decoders
   :header-rows: 1

   * - Mechanism
     - Identifier
     - Input
     - Output
     - Key parameters
     - Compatible protocols
     - Reference
   * - Window and history reconstruction
     - :ref:`recurrent <decoder-recurrent>`
     - (B, D)
     - Sensor sequence (B, seq_len, output_dim)
     - ``latent_dim``, ``seq_len``, ``output_dim``, ``num_layers_lstm``, ``num_hidden_lstm``
     - :ref:`joint_variational_reconstruction <protocol-joint_variational_reconstruction>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
     - :ref:`Lstm <reference-lstm>`
   * - Window and history reconstruction
     - :ref:`koopman_lstm <decoder-koopman_lstm>`
     - (B, D)
     - Sensor sequence (B, seq_len, output_dim)
     - ``latent_dim``, ``seq_len``, ``output_dim``, ``hidden_dim``, ``num_layers``
     - :ref:`conditioned_dynamics_reconstruction <protocol-conditioned_dynamics_reconstruction>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
     - :ref:`Koopman <reference-koopman>`
   * - Window and history reconstruction
     - :ref:`convolutional <decoder-convolutional>`
     - (B, D)
     - Channels-first sensor sequence (B, in_channels, reconstructed time)
     - ``in_channels``, ``base_filters``, ``kernel_size``, ``num_layers``, ``latent_dim``
     - :ref:`paired_window_reconstruction <protocol-paired_window_reconstruction>`
     - —
   * - Window and history reconstruction
     - :ref:`similarity_attention <decoder-similarity_attention>`
     - (B, T, D) with optional (B, T) mask
     - Sensor sequence (B, T, output_dim)
     - ``latent_dim``, ``output_dim``, ``hidden_dims``, ``num_heads``, ``dropout``
     - :ref:`health_indicator_reconstruction <protocol-health_indicator_reconstruction>`
     - :ref:`Transformer <reference-transformer>`
   * - Variational decoding
     - :ref:`gaussian_mlp <decoder-gaussian_mlp>`
     - (B, D)
     - Gaussian mean and positive scale, each (..., output_dim)
     - ``input_dim``, ``output_dim``, ``hidden_dim``
     - :ref:`sequential_variational <protocol-sequential_variational>`
     - :ref:`Variational <reference-variational>`
   * - Variational decoding
     - :ref:`cvae_mlp <decoder-cvae_mlp>`
     - (B, T, D)
     - Sensor sequence (B, T, output_dim)
     - ``latent_dim``, ``output_dim``, ``decoder_dims``, ``dropout``
     - :ref:`variational_reconstruction_transfer <protocol-variational_reconstruction_transfer>`
     - :ref:`Variational <reference-variational>`
   * - Variational decoding
     - :ref:`corrected_cvae_mlp <decoder-corrected_cvae_mlp>`
     - (B, T, D)
     - Sensor sequence (B, T, output_dim)
     - ``latent_dim``, ``output_dim``, ``dropout``, ``hidden_dim``
     - :ref:`variational_reconstruction_transfer <protocol-variational_reconstruction_transfer>`
     - :ref:`Variational <reference-variational>`
   * - Conditioned generation and sequence readout
     - :ref:`conditional_generator <decoder-conditional_generator>`
     - (B, noise_dim) plus RUL (B,) or (B, 1)
     - Synthetic sensor windows (B, T, C) or (B, C, T) according to output layout
     - ``n_features``, ``seq_len``, ``noise_dim``, ``hidden_sizes``, ``channels_first``
     - :ref:`adversarial_censoring <protocol-adversarial_censoring>`
     - —
   * - Conditioned generation and sequence readout
     - :ref:`seq2seq_lstm <decoder-seq2seq_lstm>`
     - Decoder input (B, steps, C), encoder sequence (B, T, D) and two (layers, B, D) states
     - Point RUL (B, 1) and temporal attention weights (B, T)
     - ``input_size``, ``num_layers``, ``num_hidden``, ``seq_len``, ``attention_size``
     - :ref:`supervised <protocol-supervised>`
     - :ref:`Attention <reference-attention>`

Window and history reconstruction
---------------------------------

.. _decoder-recurrent:

recurrent
~~~~~~~~~

Recurrent attention decoder expanding a latent vector to an entire sensor window.

:Input: (B, D)
:Conditioning: Vector input or an explicit draw from a Gaussian latent
:Output: Sensor sequence (B, seq_len, output_dim)
:Inference: The RUL inference path can run without this decoder.

:Module class: ``AttentionDecoder``
:Implementation: :ref:`AttentionDecoder <impl-rulforge.architectures.decoders.recurrent.AttentionDecoder>`
:Constructor: ``(latent_dim, seq_len, output_dim, num_layers_lstm=3, num_hidden_lstm=32, dropout=0.2)``
:Protocols: :ref:`joint_variational_reconstruction <protocol-joint_variational_reconstruction>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
:Reference: :ref:`Lstm <reference-lstm>`

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_decoder

   component = build_decoder('recurrent', latent_dim=4, seq_len=8, output_dim=4)

.. _decoder-koopman_lstm:

koopman_lstm
~~~~~~~~~~~~

LSTM window reconstruction from an observable, including rolled-out observables during dynamics validation.

:Input: (B, D)
:Conditioning: Latent vector, optionally advanced by a dynamics operator
:Output: Sensor sequence (B, seq_len, output_dim)
:Inference: The RUL inference path can run without this decoder.

:Module class: ``KoopmanDecoder``
:Implementation: :ref:`KoopmanDecoder <impl-rulforge.architectures.decoders.recurrent.KoopmanDecoder>`
:Constructor: ``(latent_dim, seq_len, output_dim, hidden_dim=128, num_layers=2, dropout=0.1)``
:Protocols: :ref:`conditioned_dynamics_reconstruction <protocol-conditioned_dynamics_reconstruction>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
:Reference: :ref:`Koopman <reference-koopman>`

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_decoder

   component = build_decoder('koopman_lstm', latent_dim=4, seq_len=8, output_dim=4)

.. _decoder-convolutional:

convolutional
~~~~~~~~~~~~~

Convolutional reconstruction starting from a dense expansion of the latent vector.

:Input: (B, D)
:Conditioning: Convolution geometry; paired plan aligns input and reconstruction lengths
:Output: Channels-first sensor sequence (B, in_channels, reconstructed time)
:Inference: The RUL inference path can run without this decoder.

:Module class: ``Decoder``
:Implementation: :ref:`Decoder <impl-rulforge.architectures.decoders.convolutional.Decoder>`
:Constructor: ``(in_channels, base_filters, kernel_size, num_layers, latent_dim, seq_len, dropout)``
:Protocols: :ref:`paired_window_reconstruction <protocol-paired_window_reconstruction>`
:Reference: Local construction or standard operation. A specific reference is unassigned.

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_decoder

   component = build_decoder(
       'convolutional',
       in_channels=4,
       base_filters=4,
       kernel_size=3,
       num_layers=2,
       latent_dim=4,
       seq_len=8,
       dropout=0.1,
   )

.. _decoder-similarity_attention:

similarity_attention
~~~~~~~~~~~~~~~~~~~~

Attention blocks reconstruct valid steps of a padded history.

:Input: (B, T, D) with optional (B, T) mask
:Conditioning: Optional Boolean validity mask (B, T)
:Output: Sensor sequence (B, T, output_dim)
:Inference: The current predictor calls the full autoencoder to extract health curves. It discards the reconstructed signal but still runs the decoder.

:Module class: ``SimilarityDecoder``
:Implementation: :ref:`SimilarityDecoder <impl-rulforge.architectures.decoders.similarity.SimilarityDecoder>`
:Constructor: ``(latent_dim, output_dim, hidden_dims, num_heads, dropout=0.2)``
:Protocols: :ref:`health_indicator_reconstruction <protocol-health_indicator_reconstruction>`
:Reference: :ref:`Transformer <reference-transformer>`

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_decoder

   component = build_decoder(
       'similarity_attention',
       latent_dim=4,
       output_dim=4,
       hidden_dims=[4, 6],
       num_heads=2,
   )

Variational decoding
--------------------

.. _decoder-gaussian_mlp:

gaussian_mlp
~~~~~~~~~~~~

Dense Gaussian observation model. The SAM reconstruction and RUL branches configure separate output widths.

:Input: (B, D)
:Conditioning: Sequential VAE supplies sampled latent coordinates
:Output: Gaussian mean and positive scale, each (..., output_dim)
:Inference: The separate Gaussian RUL readout is used at inference. The sensor reconstruction branch is training-only.

:Module class: ``GaussianNet``
:Implementation: :ref:`GaussianNet <impl-rulforge.architectures.regressors.gaussian.GaussianNet>`
:Constructor: ``(input_dim, output_dim, hidden_dim=128)``
:Protocols: :ref:`sequential_variational <protocol-sequential_variational>`
:Reference: :ref:`Variational <reference-variational>`

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_decoder

   component = build_decoder('gaussian_mlp', input_dim=4, output_dim=4)

.. _decoder-cvae_mlp:

cvae_mlp
~~~~~~~~

Time-distributed dense decoder acting on samples from the original CVAE branches.

:Input: (B, T, D)
:Conditioning: Reparameterized Gaussian samples
:Output: Sensor sequence (B, T, output_dim)
:Inference: The RUL inference path can run without this decoder.

:Module class: ``torch.nn.Sequential``
:Implementation: :ref:`cvae_mlp <impl-rulforge.architectures.decoders.variational_dense.cvae_mlp>`
:Constructor: ``(latent_dim, output_dim, decoder_dims=(20, 28), dropout=0.5)``
:Protocols: :ref:`variational_reconstruction_transfer <protocol-variational_reconstruction_transfer>`
:Reference: :ref:`Variational <reference-variational>`

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_decoder

   component = build_decoder('cvae_mlp', latent_dim=4, output_dim=4)

.. _decoder-corrected_cvae_mlp:

corrected_cvae_mlp
~~~~~~~~~~~~~~~~~~

Time-distributed dense decoder sized for the revised CVAE branches.

:Input: (B, T, D)
:Conditioning: Reparameterized Gaussian samples
:Output: Sensor sequence (B, T, output_dim)
:Inference: The RUL inference path can run without this decoder.

:Module class: ``torch.nn.Sequential``
:Implementation: :ref:`corrected_cvae_mlp <impl-rulforge.architectures.decoders.variational_dense.corrected_cvae_mlp>`
:Constructor: ``(latent_dim=7, output_dim=28, dropout=0.5, hidden_dim=20)``
:Protocols: :ref:`variational_reconstruction_transfer <protocol-variational_reconstruction_transfer>`
:Reference: :ref:`Variational <reference-variational>`

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_decoder

   component = build_decoder('corrected_cvae_mlp', latent_dim=4, output_dim=4)

Conditioned generation and sequence readout
-------------------------------------------

.. _decoder-conditional_generator:

conditional_generator
~~~~~~~~~~~~~~~~~~~~~

Decodes noise and conditioned RUL into a synthetic window for adversarial training.

:Input: (B, noise_dim) plus RUL (B,) or (B, 1)
:Conditioning: Noise (B, noise_dim) and conditioning RUL (B, 1)
:Output: Synthetic sensor windows (B, T, C) or (B, C, T) according to output layout
:Inference: The RUL inference path can run without this decoder.

:Module class: ``ConditionalGenerator``
:Implementation: :ref:`ConditionalGenerator <impl-rulforge.architectures.decoders.conditional.ConditionalGenerator>`
:Constructor: ``(n_features, seq_len, noise_dim=200, hidden_sizes=(200, 100), channels_first=True)``
:Protocols: :ref:`adversarial_censoring <protocol-adversarial_censoring>`
:Reference: Local construction or standard operation. A specific reference is unassigned.

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_decoder

   component = build_decoder('conditional_generator', n_features=4, seq_len=8, noise_dim=4)

.. _decoder-seq2seq_lstm:

seq2seq_lstm
~~~~~~~~~~~~

Attends to the encoder sequence using the decoder state, then returns a point forecast and attention weights.

:Input: Decoder input (B, steps, C), encoder sequence (B, T, D) and two (layers, B, D) states
:Conditioning: Decoder input window, encoder sequence and (hidden, cell) state
:Output: Point RUL (B, 1) and temporal attention weights (B, T)
:Inference: Required for the attention-based point forecast.

:Module class: ``Seq2SeqDecoder``
:Implementation: :ref:`Seq2SeqDecoder <impl-rulforge.architectures.decoders.recurrent.Seq2SeqDecoder>`
:Constructor: ``(input_size, num_layers, num_hidden, seq_len, attention_size, regressor=None)``
:Protocols: :ref:`supervised <protocol-supervised>`
:Reference: :ref:`Attention <reference-attention>`

Construction with illustrative dimensions.

.. code-block:: python

   from rulforge.architectures import build_decoder

   component = build_decoder(
       'seq2seq_lstm',
       input_size=4,
       num_layers=2,
       num_hidden=4,
       seq_len=8,
       attention_size=4,
   )
