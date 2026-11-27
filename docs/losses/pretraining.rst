Pretraining losses
==================

.. list-table:: Registered objectives
   :header-rows: 1

   * - Identifier
     - Family
     - Operands
     - Labels
   * - :ref:`bce_logits <loss-bce_logits>`
     - Classification and multitask
     - ``input``, ``target``
     - Binary domain targets
   * - :ref:`koopman_consistency <loss-koopman_consistency>`
     - Structured objectives and penalties
     - ``target``, ``prediction``
     - Future observed encoder output
   * - :ref:`mae <loss-mae>`
     - Reconstruction and point errors
     - ``prediction``, ``target``
     - Point target or observed sensor signal
   * - :ref:`mse <loss-mse>`
     - Reconstruction and point errors
     - ``prediction``, ``target``
     - Point target or observed sensor signal
   * - :ref:`norm_rmse <loss-norm_rmse>`
     - Reconstruction and point errors
     - ``prediction``, ``target``
     - Point target or observed sensor signal
   * - :ref:`pair_gap <loss-pair_gap>`
     - Pairing, contrast and time
     - ``change``, ``gap``
     - Relative temporal gaps
   * - :ref:`proposal_ranking <loss-proposal_ranking>`
     - Pairing, contrast and time
     - ``scores``, ``cycle``, ``tuplets``, ``rul``, ``fail_ids``, ``reference``, ``sinkhorn``
     - Relative time and observed RUL for applicable transport terms
   * - :ref:`rbm_contrastive_divergence <loss-rbm_contrastive_divergence>`
     - Structured objectives and penalties
     - ``positive``, ``negative``
     - No labels
   * - :ref:`rmse <loss-rmse>`
     - Reconstruction and point errors
     - ``prediction``, ``target``
     - Point target or observed sensor signal
   * - :ref:`sampled_kl <loss-sampled_kl>`
     - Variational and Bayesian objectives
     - ``samples``
     - No labels
   * - :ref:`sequential_elbo <loss-sequential_elbo>`
     - Variational and Bayesian objectives
     - ``output``, ``target``
     - Observed RUL or reconstruction input according to branch
   * - :ref:`similarity_reconstruction <loss-similarity_reconstruction>`
     - Structured objectives and penalties
     - ``reconstruction``, ``signal``, ``prediction``, ``target``, ``mask``
     - Sensor signal and health indicator targets
   * - :ref:`sinkhorn <loss-sinkhorn>`
     - Pairing, contrast and time
     - ``x``, ``y``
     - Label information supplied by the calling plan
   * - :ref:`smooth_l1 <loss-smooth_l1>`
     - Reconstruction and point errors
     - ``prediction``, ``target``
     - Point target or observed sensor signal
   * - :ref:`standard_kl_scale <loss-standard_kl_scale>`
     - Variational and Bayesian objectives
     - ``mean``, ``std``
     - No labels
   * - :ref:`supcr <loss-supcr>`
     - Pairing, contrast and time
     - ``z1``, ``z2``, ``y``
     - Continuous targets determine relative distances
   * - :ref:`temporal_displacement_crps <loss-temporal_displacement_crps>`
     - Pairing, contrast and time
     - ``mu``, ``beta``, ``i``, ``j``, ``delta_t``
     - Relative time gaps
   * - :ref:`temporal_pairwise_crps <loss-temporal_pairwise_crps>`
     - Pairing, contrast and time
     - ``z1``, ``z2``, ``y``
     - Paired temporal displacement
   * - :ref:`variational_mse <loss-variational_mse>`
     - Variational and Bayesian objectives
     - ``prediction``, ``target``, ``mean``, ``logvar``
     - Sensor signal or observed RUL
