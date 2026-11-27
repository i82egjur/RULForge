Uncertainty quantification
==========================

A conditional Gaussian head predicts a mean and a positive standard
deviation per observation. In the uncertainty benchmark, a stochastic
predictor or ensemble can produce several such conditional distributions.
Each draw or member contributes one component to the predictive mixture.

.. list-table:: Mechanisms
   :header-rows: 1

   * - Mechanism
     - Training
     - Inference
   * - Heteroscedastic network
     - Gaussian NLL fits location and input-dependent observation scale.
     - One conditional Gaussian. Modular Gaussian heads also support this contract.
   * - Deep ensemble
     - Fit independently initialized Gaussian members. Member seeds are derived from the configured ensemble seed.
     - Collect one conditional distribution per member. :ref:`Deep ensemble reference <reference-ensemble>`.
   * - Monte Carlo dropout
     - Fit a Gaussian predictor with dropout.
     - Keep dropout active for repeated conditional forecasts. :ref:`Dropout reference <reference-dropout>`.
   * - Local reparameterization
     - Sample activations using affine means and variances during variational optimization.
     - Collect repeated Gaussian forecasts. :ref:`Local reparameterization reference <reference-lrt>`.
   * - Flipout
     - Use decorrelated per-example perturbations of affine weights in variational training.
     - Collect repeated forecasts. The Bayesian LSTM has a separate recurrent Flipout implementation. :ref:`Flipout reference <reference-flipout>`.
   * - Radial Bayesian network
     - Learn a posterior using a normalized Gaussian direction and a scalar radial draw. Analytic and Monte Carlo radial KL options are available.
     - Draw posterior weights for repeated forecasts. :ref:`Radial posterior reference <reference-radial>`.

The BayesRUL variants resolve from ``bayesrul:<variant>``. The default
Inception geometry requires 18 prepared channels. Alternate compatible
benchmark backbones are documented in :doc:`../architectures/encoders`.
Variational replacement is implemented for supported affine layers, including
dense, 1-D convolution and 2-D convolution layers in the benchmark backbones.
Generic modular Gaussian prediction supports conditional heads. Use the
predefined variants for stochastic weight sampling, inference-time dropout
or ensembles.

For conditional means :math:`\mu_s` and standard deviations :math:`\sigma_s`,
the population convention gives

.. math::

   \bar\mu = \frac{1}{S}\sum_s \mu_s,\qquad
   v_{\rm aleatoric}=\frac1S\sum_s\sigma_s^2,\qquad
   v_{\rm epistemic}=\frac1S\sum_s(\mu_s-\bar\mu)^2,\qquad
   v_{\rm total}=v_{\rm aleatoric}+v_{\rm epistemic}.

The first term measures modelled observation variability. The second
measures variation across fitted members or sampled predictors. A single
conditional Gaussian has only the first contribution. A sample-variance
convention is available for the epistemic summary. The exact finite mixture
continues to use its population moments. ``inference.draws`` controls
repeated forecasts for applicable stochastic models, and
``inference.predictive_samples`` can request additional samples from the
mixture. These samples include observation variability.

RVAE and variational dynamics return empirical RUL draws from stochastic
latents. Applying the Gaussian mixture decomposition to those draws would
require conditional Gaussian moments for each component.
See :doc:`../evaluation` for scoring formats.
