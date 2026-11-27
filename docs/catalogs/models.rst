Predefined Models
=================

40 public model families provide 47 selectable configurations. Choose a selector below for a fitting example, its components and resolved defaults. The family name selects the default variant. Use ``variant=`` or ``family:variant`` for another variant. Historical identifiers remain valid for experiments and checkpoint restoration.

.. list-table:: Public configurations
   :header-rows: 1

   * - Selector
     - Model
     - Encoder
     - Regressor
     - Protocol
     - Prediction
     - Example dataset
   * - :ref:`ASTGCNN <model-ASTGCNN>`
     - ASTGCNN
     - :ref:`ASTGCNN <impl-rulforge.architectures.graph.astgcnn.ASTGCNN>` (integrated)
     - :ref:`linear <regressor-linear>`
     - :ref:`graph_regression <protocol-graph_regression>`
     - point RUL
     - FD001
   * - :ref:`CNLSTM <model-CNLSTM>`
     - CNLSTM
     - :ref:`conv_projected_lstm <encoder-conv_projected_lstm>`
     - :ref:`linear <regressor-linear>`
     - :ref:`supervised <protocol-supervised>`
     - point RUL
     - FD001
   * - :ref:`DVGTformer <model-DVGTformer>`
     - DVGTformer
     - :ref:`DVGTformer <impl-rulforge.architectures.graph.dvgtformer.DVGTformer>` (integrated)
     - :ref:`dense_column <regressor-dense_column>`
     - :ref:`graph_regression <protocol-graph_regression>`
     - point RUL
     - FD001
   * - :ref:`FC_STGNN <model-FC_STGNN>`
     - FC_STGNN
     - :ref:`FC_STGNN <impl-rulforge.architectures.graph.fc_stgnn.FCSTGNN>` (integrated)
     - :ref:`dense_column <regressor-dense_column>`
     - :ref:`graph_regression <protocol-graph_regression>`
     - point RUL
     - FD001
   * - :ref:`GRU_CM <model-GRU_CM>`
     - GRU_CM
     - :ref:`GRU_CM <impl-rulforge.architectures.graph.gru_cm.GRUCM>` (integrated)
     - :ref:`linear <regressor-linear>`
     - :ref:`graph_regression <protocol-graph_regression>`
     - point RUL
     - FD001
   * - :ref:`HAGCN <model-HAGCN>`
     - HAGCN
     - :ref:`HAGCN <impl-rulforge.architectures.graph.hagcn.HAGCN>` (integrated)
     - :ref:`dense_column <regressor-dense_column>`
     - :ref:`graph_regression <protocol-graph_regression>`
     - point RUL
     - FD001
   * - :ref:`HierCorrPool <model-HierCorrPool>`
     - HierCorrPool
     - :ref:`HierCorrPool <impl-rulforge.architectures.graph.hiercorrpool.HierCorrPool>` (integrated)
     - :ref:`linear <regressor-linear>`
     - :ref:`graph_regression <protocol-graph_regression>`
     - point RUL
     - FD001
   * - :ref:`InceptionTime <model-InceptionTime>`
     - InceptionTime
     - :ref:`inception_time <encoder-inception_time>`
     - :ref:`linear <regressor-linear>`
     - :ref:`supervised <protocol-supervised>`
     - point RUL
     - FD001
   * - :ref:`LOGO <model-LOGO>`
     - LOGO
     - :ref:`LOGO <impl-rulforge.architectures.graph.logo.LOGO>` (integrated)
     - :ref:`linear <regressor-linear>`
     - :ref:`graph_regression <protocol-graph_regression>`
     - point RUL
     - FD001
   * - :ref:`MSWRLRCN <model-MSWRLRCN>`
     - MSWRLRCN
     - :ref:`residual_shrinkage_lstm <encoder-residual_shrinkage_lstm>`
     - :ref:`linear <regressor-linear>`
     - :ref:`supervised <protocol-supervised>`
     - point RUL
     - FD001
   * - :ref:`MVCNN <model-MVCNN>`
     - MVCNN
     - :ref:`multiview_cnn <encoder-multiview_cnn>`
     - :ref:`mlp <regressor-mlp>`
     - :ref:`supervised <protocol-supervised>`
     - point RUL
     - FD001
   * - :ref:`MultiScaleConvolutional <model-MultiScaleConvolutional>`
     - MultiScaleConvolutional
     - :ref:`multiscale_conv <encoder-multiscale_conv>`
     - :ref:`linear <regressor-linear>`
     - :ref:`supervised <protocol-supervised>`
     - point RUL
     - FD001
   * - :ref:`MultiTaskRUL <model-MultiTaskRUL>`
     - MultiTaskRUL
     - :ref:`catalog_lstm <encoder-catalog_lstm>`
     - :ref:`rul_failure <regressor-rul_failure>`
     - :ref:`multitask_supervised <protocol-multitask_supervised>`
     - point RUL and failure-window probabilities
     - FD001
   * - :ref:`RGCNU <model-RGCNU>`
     - RGCNU
     - :ref:`RGCNU <impl-rulforge.architectures.graph.rgcnu.RGCNU>` (integrated)
     - :ref:`linear <regressor-linear>`
     - :ref:`graph_regression <protocol-graph_regression>`
     - point RUL
     - FD001
   * - :ref:`STAGNN <model-STAGNN>`
     - STAGNN
     - :ref:`STAGNN <impl-rulforge.architectures.graph.stagnn.STAGNN>` (integrated)
     - :ref:`linear <regressor-linear>`
     - :ref:`graph_regression <protocol-graph_regression>`
     - point RUL
     - FD001
   * - :ref:`STFA <model-STFA>`
     - STFA
     - :ref:`STFA <impl-rulforge.architectures.graph.stfa.STFA>` (integrated)
     - :ref:`linear <regressor-linear>`
     - :ref:`graph_regression <protocol-graph_regression>`
     - point RUL
     - FD001
   * - :ref:`STGNN <model-STGNN>`
     - STGNN
     - :ref:`STGNN <impl-rulforge.architectures.graph.stgnn.STGNN>` (integrated)
     - :ref:`linear <regressor-linear>`
     - :ref:`graph_regression <protocol-graph_regression>`
     - point RUL
     - FD001
   * - :ref:`ST_Conv <model-ST_Conv>`
     - ST_Conv
     - :ref:`ST_Conv <impl-rulforge.architectures.graph.st_conv.STConv>` (integrated)
     - :ref:`linear <regressor-linear>`
     - :ref:`graph_regression <protocol-graph_regression>`
     - point RUL
     - FD001
   * - :ref:`XCM <model-XCM>`
     - XCM
     - :ref:`xcm <encoder-xcm>`
     - :ref:`linear <regressor-linear>`
     - :ref:`supervised <protocol-supervised>`
     - point RUL
     - FD001
   * - :ref:`XiangQiangJianQiao <model-XiangQiangJianQiao>`
     - XiangQiangJianQiao
     - :ref:`temporal_conv <encoder-temporal_conv>`
     - :ref:`linear <regressor-linear>`
     - :ref:`supervised <protocol-supervised>`
     - point RUL
     - FD001
   * - :ref:`bayesian_lstm <model-bayesian_lstm>`
     - Bayesian LSTM
     - :ref:`bayesian_lstm <encoder-bayesian_lstm>`
     - :ref:`bayesian_mlp <regressor-bayesian_mlp>`
     - :ref:`weight_posterior_regression <protocol-weight_posterior_regression>`
     - Gaussian mixture from Flipout weight draws
     - FD001
   * - :ref:`bayesrul:heteroscedastic <model-bayesrul:heteroscedastic>`
     - BayesRUL
     - :ref:`bayesrul_inception <encoder-bayesrul_inception>`
     - :ref:`positive_gaussian <regressor-positive_gaussian>`
     - :ref:`conditional_gaussian_regression <protocol-conditional_gaussian_regression>`
     - single Gaussian RUL
     - NCMAPSS
   * - :ref:`bayesrul:mc-dropout <model-bayesrul:mc-dropout>`
     - BayesRUL
     - :ref:`bayesrul_inception <encoder-bayesrul_inception>`
     - :ref:`positive_gaussian <regressor-positive_gaussian>`
     - :ref:`conditional_gaussian_regression <protocol-conditional_gaussian_regression>`
     - Gaussian mixture RUL with uncertainty decomposition
     - NCMAPSS
   * - :ref:`bayesrul:deep-ensemble <model-bayesrul:deep-ensemble>`
     - BayesRUL
     - :ref:`bayesrul_inception <encoder-bayesrul_inception>`
     - :ref:`positive_gaussian <regressor-positive_gaussian>`
     - :ref:`conditional_gaussian_regression <protocol-conditional_gaussian_regression>`
     - Gaussian mixture RUL with uncertainty decomposition
     - NCMAPSS
   * - :ref:`bayesrul:local-reparameterization <model-bayesrul:local-reparameterization>`
     - BayesRUL
     - :ref:`bayesrul_inception <encoder-bayesrul_inception>`
     - :ref:`positive_gaussian <regressor-positive_gaussian>`
     - :ref:`conditional_gaussian_regression <protocol-conditional_gaussian_regression>`
     - Gaussian mixture RUL with uncertainty decomposition
     - NCMAPSS
   * - :ref:`bayesrul:flipout <model-bayesrul:flipout>`
     - BayesRUL
     - :ref:`bayesrul_inception <encoder-bayesrul_inception>`
     - :ref:`positive_gaussian <regressor-positive_gaussian>`
     - :ref:`conditional_gaussian_regression <protocol-conditional_gaussian_regression>`
     - Gaussian mixture RUL with uncertainty decomposition
     - NCMAPSS
   * - :ref:`bayesrul:radial <model-bayesrul:radial>`
     - BayesRUL
     - :ref:`bayesrul_inception <encoder-bayesrul_inception>`
     - :ref:`positive_gaussian <regressor-positive_gaussian>`
     - :ref:`conditional_gaussian_regression <protocol-conditional_gaussian_regression>`
     - Gaussian mixture RUL with uncertainty decomposition
     - NCMAPSS
   * - :ref:`cnn-regression <model-cnn-regression>`
     - Deterministic CNN regressor
     - :ref:`convolutional <encoder-convolutional>`
     - :ref:`convolutional_mlp <regressor-convolutional_mlp>`
     - :ref:`supervised <protocol-supervised>`
     - point RUL
     - FD001
   * - :ref:`cnn_autoencoder <model-cnn_autoencoder>`
     - CNN reconstruction pretraining
     - :ref:`convolutional <encoder-convolutional>`
     - :ref:`convolutional_mlp <regressor-convolutional_mlp>`
     - :ref:`paired_window_reconstruction <protocol-paired_window_reconstruction>`
     - point RUL
     - FD001
   * - :ref:`contrastive-enhanced <model-contrastive-enhanced>`
     - Anchor and pair refinement
     - :ref:`stacked_lstm <encoder-stacked_lstm>`
     - :ref:`recurrent_mlp <regressor-recurrent_mlp>`
     - :ref:`anchor_pair_refinement <protocol-anchor_pair_refinement>`
     - point RUL
     - FD001
   * - :ref:`contrastive-loss <model-contrastive-loss>`
     - Contrastive BiLSTM (SupCR)
     - :ref:`bidirectional_lstm <encoder-bidirectional_lstm>`
     - :ref:`contrastive_mlp <regressor-contrastive_mlp>`
     - :ref:`target_distance_contrastive <protocol-target_distance_contrastive>`
     - point RUL
     - FD001
   * - :ref:`cvae:feature-gru-frozen <model-cvae:feature-gru-frozen>`
     - CVAE
     - :ref:`cvae_features <encoder-cvae_features>`
     - :ref:`gru <regressor-gru>`
     - :ref:`variational_reconstruction_transfer <protocol-variational_reconstruction_transfer>`
     - point RUL
     - FD001
   * - :ref:`cvae:latent-mean-lstm <model-cvae:latent-mean-lstm>`
     - CVAE
     - :ref:`corrected_cvae <encoder-corrected_cvae>`
     - :ref:`corrected_cvae_lstm <regressor-corrected_cvae_lstm>`
     - :ref:`variational_reconstruction_transfer <protocol-variational_reconstruction_transfer>`
     - point RUL
     - FD001
   * - :ref:`gan <model-gan>`
     - Censored adversarial RUL (SRGAN)
     - :ref:`stacked_lstm <encoder-stacked_lstm>`
     - :ref:`sigmoid_linear <regressor-sigmoid_linear>`
     - :ref:`adversarial_censoring <protocol-adversarial_censoring>`
     - point RUL
     - FD001
   * - :ref:`gcu-transformer <model-gcu-transformer>`
     - GCU-Transformer
     - :ref:`gated_transformer <encoder-gated_transformer>`
     - :ref:`linear <regressor-linear>`
     - :ref:`supervised <protocol-supervised>`
     - point RUL
     - FD001
   * - :ref:`koopman <model-koopman>`
     - Conditioned Koopman dynamics
     - :ref:`koopman_lstm <encoder-koopman_lstm>`
     - —
     - :ref:`conditioned_dynamics_reconstruction <protocol-conditioned_dynamics_reconstruction>`
     - point RUL from a fitted latent readout
     - FD001
   * - :ref:`koopman_vae <model-koopman_vae>`
     - Variational Koopman dynamics
     - :ref:`gaussian_lstm <encoder-gaussian_lstm>`
     - :ref:`koopman_mlp <regressor-koopman_mlp>`
     - :ref:`variational_latent_dynamics <protocol-variational_latent_dynamics>`
     - empirical RUL draws
     - FD001
   * - :ref:`lstm-attention <model-lstm-attention>`
     - LSTM encoder-decoder with attention
     - :ref:`seq2seq_lstm <encoder-seq2seq_lstm>`
     - :ref:`linear <regressor-linear>`
     - :ref:`supervised <protocol-supervised>`
     - point RUL
     - FD001
   * - :ref:`rbm <model-rbm>`
     - Convolutional RBM pretraining
     - :ref:`convolutional <encoder-convolutional>`
     - :ref:`convolutional_mlp <regressor-convolutional_mlp>`
     - :ref:`contrastive_divergence <protocol-contrastive_divergence>`
     - point RUL
     - FD001
   * - :ref:`rvae:joint-reconstruction <model-rvae:joint-reconstruction>`
     - RVAE
     - :ref:`gaussian_lstm <encoder-gaussian_lstm>`
     - :ref:`affine <regressor-affine>`
     - :ref:`joint_variational_reconstruction <protocol-joint_variational_reconstruction>`
     - empirical RUL draws
     - FD001
   * - :ref:`rvae:latent-kl-readout <model-rvae:latent-kl-readout>`
     - RVAE
     - :ref:`masked_variational_lstm <encoder-masked_variational_lstm>`
     - :ref:`dense_column <regressor-dense_column>`
     - :ref:`variational_readout <protocol-variational_readout>`
     - empirical RUL draws
     - FD001
   * - :ref:`sam_svae <model-sam_svae>`
     - SAM-SVAE
     - :ref:`sam_bigru <encoder-sam_bigru>`
     - :ref:`gaussian_mlp <regressor-gaussian_mlp>`
     - :ref:`sequential_variational <protocol-sequential_variational>`
     - Gaussian RUL at the terminal sequence step
     - FD001
   * - :ref:`siamese <model-siamese>`
     - Siamese convolutional RUL
     - :ref:`pooled_conv <encoder-pooled_conv>`
     - :ref:`siamese_mlp <regressor-siamese_mlp>`
     - :ref:`paired_regression <protocol-paired_regression>`
     - point RUL
     - FD001
   * - :ref:`similarity <model-similarity>`
     - Health trajectory similarity
     - :ref:`similarity_attention <encoder-similarity_attention>`
     - :ref:`health_indicator <regressor-health_indicator>`
     - :ref:`health_indicator_reconstruction <protocol-health_indicator_reconstruction>`
     - point RUL from health-trajectory matching
     - FD001
   * - :ref:`ssl <model-ssl>`
     - Paired CNN self-supervision
     - :ref:`convolutional <encoder-convolutional>`
     - :ref:`convolutional_mlp <regressor-convolutional_mlp>`
     - :ref:`pair_distance_pretraining <protocol-pair_distance_pretraining>`
     - point RUL
     - FD001
   * - :ref:`stacked-lstm-mlp <model-stacked-lstm-mlp>`
     - Stacked LSTM with MLP regressor
     - :ref:`stacked_lstm <encoder-stacked_lstm>`
     - :ref:`recurrent_mlp <regressor-recurrent_mlp>`
     - :ref:`supervised <protocol-supervised>`
     - point RUL
     - FD001
   * - :ref:`statistical-pseudo-labels <model-statistical-pseudo-labels>`
     - Statistical pseudo-label distillation
     - :ref:`last_state_lstm <encoder-last_state_lstm>`
     - :ref:`linear <regressor-linear>`
     - :ref:`supervised_distillation <protocol-supervised_distillation>`
     - point RUL
     - FD001

Historical aliases
------------------

.. list-table:: Public alias mapping
   :header-rows: 1

   * - Historical identifier
     - Canonical selector
   * - ``attention``
     - :ref:`lstm-attention <model-lstm-attention>`
   * - ``bayesrul_de``
     - :ref:`bayesrul:deep-ensemble <model-bayesrul:deep-ensemble>`
   * - ``bayesrul_fo``
     - :ref:`bayesrul:flipout <model-bayesrul:flipout>`
   * - ``bayesrul_hnn``
     - :ref:`bayesrul:heteroscedastic <model-bayesrul:heteroscedastic>`
   * - ``bayesrul_lrt``
     - :ref:`bayesrul:local-reparameterization <model-bayesrul:local-reparameterization>`
   * - ``bayesrul_mcd``
     - :ref:`bayesrul:mc-dropout <model-bayesrul:mc-dropout>`
   * - ``bayesrul_rad``
     - :ref:`bayesrul:radial <model-bayesrul:radial>`
   * - ``cvae``
     - :ref:`cvae:feature-gru-frozen <model-cvae:feature-gru-frozen>`
   * - ``cvae_corrected``
     - :ref:`cvae:latent-mean-lstm <model-cvae:latent-mean-lstm>`
   * - ``lstm``
     - :ref:`stacked-lstm-mlp <model-stacked-lstm-mlp>`
   * - ``rvae``
     - :ref:`rvae:joint-reconstruction <model-rvae:joint-reconstruction>`
   * - ``rvae_nahuel``
     - :ref:`rvae:latent-kl-readout <model-rvae:latent-kl-readout>`
   * - ``transformer``
     - :ref:`gcu-transformer <model-gcu-transformer>`
   * - ``vae``
     - :ref:`cnn-regression <model-cnn-regression>`

.. toctree::
   :hidden:
   :maxdepth: 1

   models/ASTGCNN
   models/CNLSTM
   models/DVGTformer
   models/FC_STGNN
   models/GRU_CM
   models/HAGCN
   models/HierCorrPool
   models/InceptionTime
   models/LOGO
   models/MSWRLRCN
   models/MVCNN
   models/MultiScaleConvolutional
   models/MultiTaskRUL
   models/RGCNU
   models/STAGNN
   models/STFA
   models/STGNN
   models/ST_Conv
   models/XCM
   models/XiangQiangJianQiao
   models/bayesian_lstm
   models/bayesrul
   models/cnn-regression
   models/cnn_autoencoder
   models/contrastive-enhanced
   models/contrastive-loss
   models/cvae
   models/gan
   models/gcu-transformer
   models/koopman
   models/koopman_vae
   models/lstm-attention
   models/rbm
   models/rvae
   models/sam_svae
   models/siamese
   models/similarity
   models/ssl
   models/stacked-lstm-mlp
   models/statistical-pseudo-labels
