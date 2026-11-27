Regression losses
=================

Censor-aware and evidential objectives are available in specialized workflows. The registry has no standalone survival likelihood.

.. list-table:: Registered objectives
   :header-rows: 1

   * - Identifier
     - Family
     - Operands
     - Labels
   * - :ref:`bayesian_gaussian <loss-bayesian_gaussian>`
     - Variational and Bayesian objectives
     - ``mean``, ``std``, ``target``, ``kl``
     - Observed RUL
   * - :ref:`empirical_crps <loss-empirical_crps>`
     - Probabilistic scoring and evidence
     - ``samples``, ``target``
     - Observed RUL
   * - :ref:`evidential_nll <loss-evidential_nll>`
     - Probabilistic scoring and evidence
     - ``params``, ``y``
     - Observed RUL
   * - :ref:`ewc <loss-ewc>`
     - Structured objectives and penalties
     - ``parameters``, ``fisher``, ``reference``, ``weight``
     - Labels used to estimate Fisher in the plan
   * - :ref:`gan_censored <loss-gan_censored>`
     - Structured objectives and penalties
     - ``prediction``, ``time``, ``censor_time``, ``scale``, ``real_features``, ``neighbor_features``, ``generated_features``
     - Observed neighbour RUL and censoring time
   * - :ref:`gaussian_crps <loss-gaussian_crps>`
     - Probabilistic scoring and evidence
     - ``mean``, ``std``, ``target``
     - Observed RUL
   * - :ref:`gaussian_nll <loss-gaussian_nll>`
     - Probabilistic scoring and evidence
     - ``mean``, ``std``, ``target``
     - Observed RUL
   * - :ref:`graph_smoothness <loss-graph_smoothness>`
     - Structured objectives and penalties
     - ``features``, ``adjacency``
     - No labels for the penalty
   * - :ref:`kl_div <loss-kl_div>`
     - Structured objectives and penalties
     - ``log_prior``, ``score``
     - No labels for the penalty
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
   * - :ref:`negative_weight_elbo <loss-negative_weight_elbo>`
     - Variational and Bayesian objectives
     - ``mean_nll``, ``kl``
     - Observed RUL for conditional NLL
   * - :ref:`norm_rmse <loss-norm_rmse>`
     - Reconstruction and point errors
     - ``prediction``, ``target``
     - Point target or observed sensor signal
   * - :ref:`rgcnu_mean_std <loss-rgcnu_mean_std>`
     - Probabilistic scoring and evidence
     - ``prediction``, ``target``, ``log_variance``
     - Observed RUL
   * - :ref:`rmse <loss-rmse>`
     - Reconstruction and point errors
     - ``prediction``, ``target``
     - Point target or observed sensor signal
   * - :ref:`rul_failure <loss-rul_failure>`
     - Classification and multitask
     - ``prediction``, ``target``
     - Observed RUL and derived failure labels
   * - :ref:`sampled_kl <loss-sampled_kl>`
     - Variational and Bayesian objectives
     - ``samples``
     - No labels
   * - :ref:`sampled_rmse <loss-sampled_rmse>`
     - Probabilistic scoring and evidence
     - ``samples``, ``target``
     - Observed RUL
   * - :ref:`sequential_elbo <loss-sequential_elbo>`
     - Variational and Bayesian objectives
     - ``output``, ``target``
     - Observed RUL or reconstruction input according to branch
   * - :ref:`siamese_mae <loss-siamese_mae>`
     - Pairing, contrast and time
     - ``first``, ``second``, ``gap``, ``target_first``, ``target_second``
     - Observed endpoint RULs and relative gap
   * - :ref:`similarity_reconstruction <loss-similarity_reconstruction>`
     - Structured objectives and penalties
     - ``reconstruction``, ``signal``, ``prediction``, ``target``, ``mask``
     - Sensor signal and health indicator targets
   * - :ref:`smooth_l1 <loss-smooth_l1>`
     - Reconstruction and point errors
     - ``prediction``, ``target``
     - Point target or observed sensor signal
   * - :ref:`standard_kl_scale <loss-standard_kl_scale>`
     - Variational and Bayesian objectives
     - ``mean``, ``std``
     - No labels
   * - :ref:`variational_mse <loss-variational_mse>`
     - Variational and Bayesian objectives
     - ``prediction``, ``target``, ``mean``, ``logvar``
     - Sensor signal or observed RUL
