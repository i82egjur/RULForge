.. meta::
   :description: Prepare trajectory partitions and score point, probabilistic and survival forecasts.

Data and Evaluation
===================

Partition assets before generating windows or fitting preprocessing.
Fit shared normalization statistics on training observations and apply that
same transformation to validation and test. Use held-out validation for
model selection and hold the final test cohort for evaluation.

For an observed failure, the residual time is the failure time minus the
landmark. With right censoring, supply the last confirmed observation time
and event indicator zero. The resulting duration is a lower bound on
remaining life.

Prediction outputs
------------------

Let ``M`` be the number of predictions after window alignment and any
terminal selection. Point estimators return ``y_pred`` with shape ``(M,)``
in the target units. A Gaussian forecast adds ``distribution`` with
``mean`` and ``std`` vectors of shape ``(M,)``. Gaussian mixtures
instead provide component ``loc`` and ``scale`` matrices with shape
``(components, M)``.

The conditional Gaussian estimators report aleatoric variance as the mean
within-component variance. Epistemic variance comes from variation in
component means across ensemble members, dropout draws or variational weight
draws. A single conditional component contributes zero between-component
variance. Both variance terms use squared target units, and their sum gives
the reported total variance. Empirical forecasts such as RVE return draws
with shape ``(draws, M)``.

A survival forecast exposes a distribution object. Querying it at
``K`` times yields curves of shape ``(M, K)``. Check the fitted horizon
before interpreting curves, quantiles or restricted mean lifetime.

- :doc:`Sensor preparation <getting-started/notebooks>`
- :doc:`Censored trajectories <models/survival/index>`
- :ref:`Prediction schemas and metrics <evaluate-models>`
