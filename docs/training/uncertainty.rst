Inference and Uncertainty
=========================

``predict(X)`` returns a mapping in the units of the training targets.
Point methods provide ``y_pred``. Probabilistic readouts provide a
``distribution`` mapping. BayesRUL also supplies its mean as ``y_pred``. Pass observed ``y`` to also collect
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

BayesRUL reports these terms separately. Its optional sample convention
applies Bessel's correction to the between-component variance. The
finite-mixture distribution itself retains equal weights. The empirical
draw models use samples directly, and the evaluator can estimate moments
or intervals from those draws.

.. toctree::
   :maxdepth: 1

   ../survival
