Deterministic prediction metrics
--------------------------------

.. list-table:: Deterministic prediction metrics
   :header-rows: 1

   * - Metric
     - Aggregation
     - Inputs and eligibility
     - Options
   * - .. _metric-rmse:
       
       ``rmse``
     - Root of mean squared error across observations
     - Point forecast or available predictive mean Observed RUL
     - 
   * - .. _metric-mse:
       
       ``mse``
     - Mean squared error across observations
     - Point forecast or available predictive mean Observed RUL
     - 
   * - .. _metric-mae:
       
       ``mae``
     - Mean absolute error across observations
     - Point forecast or available predictive mean Observed RUL
     - 
   * - .. _metric-nasa_tolerance_accuracy:
       
       ``nasa_tolerance_accuracy``
     - Fraction within inclusive NASA tolerance
     - Point forecast or available predictive mean Observed RUL Dataset scoring protocol: ``nasa``.
     - 
   * - .. _metric-nasa_score:
       
       ``nasa_score``
     - Sum of asymmetric exponentiated residual penalties
     - Point forecast or available predictive mean Observed RUL Dataset scoring protocol: ``nasa``.
     - 
   * - .. _metric-log_nasa_score:
       
       ``log_nasa_score``
     - Natural log of the summed NASA score
     - Point forecast or available predictive mean Observed RUL Dataset scoring protocol: ``nasa``.
     - 
   * - .. _metric-phm2012_score:
       
       ``phm2012_score``
     - Mean asymmetric percentage-error score
     - Point forecast or available predictive mean Strictly positive observed RUL Dataset scoring protocol: ``phm2012``.
     - 

Probabilistic prediction metrics
--------------------------------

.. list-table:: Probabilistic prediction metrics
   :header-rows: 1

   * - Metric
     - Aggregation
     - Inputs and eligibility
     - Options
   * - .. _metric-sharpness:
       
       ``sharpness``
     - Root mean predictive variance over observations
     - Predictive distribution Evaluator requires aligned y_true for row alignment Distribution: ``gaussian``, ``samples``, ``gaussian_mixture``.
     - 
   * - .. _metric-bayesrul_nll:
       
       ``bayesrul_nll``
     - Mean BayesRUL Gaussian NLL convention
     - Predictive distribution Observed RUL Distribution: ``gaussian``, ``one-component gaussian_mixture``.
     - 
   * - .. _metric-crps:
       
       ``crps``
     - Mean per-observation CRPS. Quantiles require levels 0 and 1.
     - Predictive distribution Observed RUL Distribution: ``gaussian``, ``samples``, ``quantiles``, ``gaussian_mixture``.
     - 
   * - .. _metric-nll:
       
       ``nll``
     - Mean negative log predictive density
     - Predictive distribution Observed RUL Distribution: ``gaussian``, ``gaussian_mixture``.
     - 
   * - .. _metric-min_predictive_std:
       
       ``min_predictive_std``
     - Minimum predictive standard deviation over observations
     - Predictive distribution Evaluator requires aligned y_true for row alignment Distribution: ``gaussian``, ``samples``, ``gaussian_mixture``.
     - 

Interval and calibration metrics
--------------------------------

.. list-table:: Interval and calibration metrics
   :header-rows: 1

   * - Metric
     - Aggregation
     - Inputs and eligibility
     - Options
   * - .. _metric-rmsce:
       
       ``rmsce``
     - Root mean square coverage error over calibration levels
     - Predictive distribution Observed RUL Distribution: ``gaussian``, ``gaussian_mixture``.
     - ``calibration_bins=100``, ``calibration_type='interval'``
   * - .. _metric-picp:
       
       ``picp``
     - Fraction of observations inside their interval
     - Central prediction interval Observed RUL Distribution: ``gaussian``, ``gaussian_mixture``, ``samples``, ``quantiles``, ``interval``.
     - ``confidence=0.9``
   * - .. _metric-mpiw:
       
       ``mpiw``
     - Mean prediction interval width
     - Central prediction interval Evaluator requires aligned y_true for row alignment Distribution: ``gaussian``, ``gaussian_mixture``, ``samples``, ``quantiles``, ``interval``.
     - ``confidence=0.9``
   * - .. _metric-nmpiw:
       
       ``nmpiw``
     - Mean interval width divided by the positive observed RUL range
     - Central prediction interval Observed RUL Distribution: ``gaussian``, ``gaussian_mixture``, ``samples``, ``quantiles``, ``interval``.
     - ``confidence=0.9``
   * - .. _metric-reliability_score:
       
       ``reliability_score``
     - Absolute difference between coverage and requested confidence
     - Central prediction interval Observed RUL Distribution: ``gaussian``, ``gaussian_mixture``, ``samples``, ``quantiles``, ``interval``.
     - ``confidence=0.9``

Representation metrics
----------------------

.. list-table:: Representation metrics
   :header-rows: 1

   * - Metric
     - Aggregation
     - Inputs and eligibility
     - Options
   * - .. _metric-kruskal_stress:
       
       ``kruskal_stress``
     - Normalized stress over eligible pairs after fitting reference distances
     - Aligned RUL or timestamps for distances. Censored rows are excluded. Trajectory IDs for intra/inter pairing with optional timestamps and censoring mask
     - ``pair_mode='all'``, ``nonmetric=False``, ``eps=1e-12``, ``max_pairs=40000``, ``rep_seed=0``
   * - .. _metric-temporal_reference_stress:
       
       ``temporal_reference_stress``
     - Normalized stress over eligible pairs against temporal distances
     - Aligned RUL or timestamps for distances. Censored rows are excluded. Trajectory IDs for intra/inter pairing with optional timestamps and censoring mask
     - ``pair_mode='all'``, ``eps=1e-12``, ``max_pairs=40000``, ``rep_seed=0``
   * - .. _metric-concordance_index:
       
       ``concordance_index``
     - Fraction of comparable pairs ordered consistently, with half credit for ties
     - Aligned RUL or timestamps for distances. Censored rows are excluded. Trajectory IDs for intra/inter pairing with optional timestamps and censoring mask
     - ``pair_mode='all'``, ``max_pairs=40000``, ``rep_seed=0``
   * - .. _metric-trustworthiness:
       
       ``trustworthiness``
     - Neighbour-rank trustworthiness. Within-run scores are weighted by eligible run size.
     - Aligned RUL or timestamps for distances. Censored rows are excluded. Optional timestamps and censoring mask. Use trajectory IDs for within-run neighbourhoods.
     - ``pair_mode='all'``, ``n_neighbors=5``
   * - .. _metric-triplet_accuracy:
       
       ``triplet_accuracy``
     - Fraction of sampled eligible triplets ordered correctly
     - Aligned RUL or timestamps for distances. Censored rows are excluded. Trajectory IDs for intra/inter pairing with optional timestamps and censoring mask
     - ``pair_mode='all'``, ``n_triplets=100000``, ``min_ttf_margin=0.25``, ``prediction_tolerance=1e-12``, ``rep_seed=0``

