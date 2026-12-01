.. _prediction-distributions:

Prediction distributions
------------------------

``predict(X)`` returns a mapping in the units of the training targets.
Point methods provide ``y_pred``. Probabilistic readouts provide a
``distribution`` mapping. The conditional Gaussian recipes also supply their mean as ``y_pred``. Pass observed ``y`` to also collect
``y_true`` for evaluation.

.. dropdown:: Predictive distributions

   * ``samples`` contains an array of shape ``(draws, observations)``.
   * ``gaussian`` contains one-dimensional ``mean`` and ``std`` arrays.
   * ``gaussian_mixture`` contains ``loc`` and ``scale`` arrays with
     shape ``(components, observations)``.

.. dropdown:: Additional model outputs

   The ``representations`` field contains the latent features when the
   model exposes them. SAM-SVAE and health trajectory similarity report one
   result per asset. Most other methods report a result per eligible window.

Conditional and marginal uncertainty
------------------------------------

A conditional Gaussian has mean :math:`\mu` and standard deviation
:math:`\sigma>0`. In a mixture with equally weighted realizations
:math:`s=1,\dots,S`, the marginal variance is

.. math::

   \operatorname{Var}(Y \mid x)=E_s[\sigma_s^2]+\operatorname{Var}_s(\mu_s).

The conditional Gaussian recipes report these terms separately. Its optional sample convention
applies Bessel's correction to the between-component variance. The
finite-mixture distribution itself retains equal weights. The empirical
draw models use samples directly, and the evaluator can estimate moments
or intervals from those draws.

Configurable forecasting
------------------------

``MCDropoutRegression(draws=...)`` uses explicit dropout at prediction time
while normalization remains in evaluation mode. The reusable context is
``rulforge.components.generic.inference.mc_dropout.dropout_inference``.
The variational recipes use their own weight or latent sampling procedures.
``DeepEnsembleRegression(ensemble_size=...)`` collects independent members'
conditional predictions. These procedures share batch collection in
``rulforge.core.inference``.

The distribution helpers in
``rulforge.components.generic.inference.distributions`` provide Gaussian
mixture moments and central prediction intervals. Interval construction
uses the native distribution, including empirical samples or a supplied
quantile grid. Survival methods use ``SurvivalDistribution`` with the
fitted censoring and time support. Similarity estimates one point per
trajectory from its reference matches.

Evaluation
----------

For an observed test set, collect ``y_true`` with ``predict(X_test, y_test)``.
Pass the whole prediction mapping to ``evaluate_predictions`` with
``metrics=["crps"]``. Gaussian-mixture NLL scores the marginal density, and
its reduction differs from a mean of per-component training NLLs. See
:doc:`CRPSLoss </components/losses/probabilistic/CRPSLoss>` and
:doc:`NLLLoss </components/losses/probabilistic/NLLLoss>` for score definitions.
