Objective definitions
=====================

Each example uses these small tensors. The loss factory accepts the listed options. Additional operands are supplied when the criterion is called.

.. code-block:: python

   import torch
   from rulforge.losses import build_loss

   p = torch.tensor([0.5, 1.5])
   y = torch.tensor([1.0, 2.0])
   s = torch.ones_like(p)
   z = torch.stack((p, y), dim=1)
   draws = torch.stack((p, p + 0.5))
   q = z.softmax(dim=-1)
   w = torch.nn.Parameter(p.clone())

Reconstruction and point errors
-------------------------------

.. _loss-mse:

mse
~~~

:Registry options: ``reduction``
:Operands: ``prediction``, ``target``
:Required labels: Point target or observed sensor signal
:Reduction: Squared error with mean, sum or no reduction
:Protocols: :ref:`adversarial_censoring <protocol-adversarial_censoring>`, :ref:`anchor_pair_refinement <protocol-anchor_pair_refinement>`, :ref:`conditional_gaussian_regression <protocol-conditional_gaussian_regression>`, :ref:`conditioned_dynamics_reconstruction <protocol-conditioned_dynamics_reconstruction>`, :ref:`contrastive_divergence <protocol-contrastive_divergence>`, :ref:`graph_regression <protocol-graph_regression>`, :ref:`joint_variational_reconstruction <protocol-joint_variational_reconstruction>`, :ref:`pair_distance_pretraining <protocol-pair_distance_pretraining>`, :ref:`paired_window_reconstruction <protocol-paired_window_reconstruction>`, :ref:`supervised <protocol-supervised>`, :ref:`supervised_distillation <protocol-supervised_distillation>`, :ref:`target_distance_contrastive <protocol-target_distance_contrastive>`, :ref:`variational_reconstruction_transfer <protocol-variational_reconstruction_transfer>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
:Reference: Local construction or standard operation. A specific reference is unassigned.

.. autoclass:: rulforge.losses.regression.MSELoss
   :members: forward

.. code-block:: python

   criterion = build_loss('mse')
   value = criterion(p, y)

.. _loss-mae:

mae
~~~

:Registry options: ``reduction``
:Operands: ``prediction``, ``target``
:Required labels: Point target or observed sensor signal
:Reduction: Absolute error with mean, sum or no reduction
:Protocols: :ref:`supervised <protocol-supervised>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
:Reference: Local construction or standard operation. A specific reference is unassigned.

.. autoclass:: rulforge.losses.regression.MAELoss
   :members: forward

.. code-block:: python

   criterion = build_loss('mae')
   value = criterion(p, y)

.. _loss-rmse:

rmse
~~~~

:Registry options: ``epsilon``
:Operands: ``prediction``, ``target``
:Required labels: Point target or observed sensor signal
:Reduction: Square root of mean squared error plus epsilon inside the root
:Protocols: :ref:`adversarial_censoring <protocol-adversarial_censoring>`, :ref:`anchor_pair_refinement <protocol-anchor_pair_refinement>`, :ref:`contrastive_divergence <protocol-contrastive_divergence>`, :ref:`pair_distance_pretraining <protocol-pair_distance_pretraining>`, :ref:`paired_window_reconstruction <protocol-paired_window_reconstruction>`, :ref:`sequential_variational <protocol-sequential_variational>`, :ref:`supervised <protocol-supervised>`, :ref:`target_distance_contrastive <protocol-target_distance_contrastive>`, :ref:`variational_reconstruction_transfer <protocol-variational_reconstruction_transfer>`, :ref:`weight_posterior_regression <protocol-weight_posterior_regression>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
:Reference: Local construction or standard operation. A specific reference is unassigned.

.. autoclass:: rulforge.losses.regression.RMSELoss
   :members: forward

.. code-block:: python

   criterion = build_loss('rmse')
   value = criterion(p, y)

.. _loss-norm_rmse:

norm_rmse
~~~~~~~~~

:Registry options: None
:Operands: ``prediction``, ``target``
:Required labels: Point target or observed sensor signal
:Reduction: L2 norm divided by the square root of the number of elements
:Protocols: :ref:`supervised <protocol-supervised>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
:Reference: Local construction or standard operation. A specific reference is unassigned.

The L2 residual norm is divided by the square root of the number of elements.

.. autoclass:: rulforge.losses.regression.NormRMSELoss
   :members: forward

.. code-block:: python

   criterion = build_loss('norm_rmse')
   value = criterion(p, y)

.. _loss-smooth_l1:

smooth_l1
~~~~~~~~~

:Registry options: ``beta``, ``reduction``
:Operands: ``prediction``, ``target``
:Required labels: Point target or observed sensor signal
:Reduction: Piecewise quadratic/linear error with mean, sum or no reduction
:Protocols: :ref:`anchor_pair_refinement <protocol-anchor_pair_refinement>`, :ref:`supervised <protocol-supervised>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
:Reference: Local construction or standard operation. A specific reference is unassigned.

.. autoclass:: rulforge.losses.regression.SmoothL1Loss
   :members: forward

.. code-block:: python

   criterion = build_loss('smooth_l1')
   value = criterion(p, y)

Classification and multitask
----------------------------

.. _loss-bce_logits:

bce_logits
~~~~~~~~~~

:Registry options: ``reduction``
:Operands: ``input``, ``target``
:Required labels: Binary domain targets
:Reduction: Elementwise BCE with logits and configurable reduction
:Protocols: :ref:`paired_window_reconstruction <protocol-paired_window_reconstruction>`
:Reference: Local construction or standard operation. A specific reference is unassigned.

Use same-shaped logits and binary domain labels. Reduction is over all elements. The paired reconstruction protocol can use this term for domain discrimination.

.. math::

   L_i = -[t_i\log \sigma(x_i) + (1-t_i)\log(1-\sigma(x_i))]

.. code-block:: python

   criterion = build_loss('bce_logits')
   value = criterion(p, torch.ones_like(y))

.. _loss-rul_failure:

rul_failure
~~~~~~~~~~~

:Registry options: ``negative_weight``, ``positive_weight``, ``epsilon``
:Operands: ``prediction``, ``target``
:Required labels: Observed RUL and derived failure labels
:Reduction: Scalar RUL squared error with weighted binary error
:Protocols: :ref:`multitask_supervised <protocol-multitask_supervised>`
:Reference: :ref:`Ceruleo <reference-ceruleo>`

Each operand is (B, 2). The columns contain RUL and the failure probability or event indicator. The probability is clipped to the epsilon bounds and the binary term is averaged over windows, including both classes.

.. math::

   L=\operatorname{MSE}(\hat y,y)-E[w_e(e\log(p_\epsilon+\epsilon)+(1-e)\log(1-p_\epsilon+\epsilon))]

.. autoclass:: rulforge.losses.multitask.RULFailureLoss
   :members: forward

.. code-block:: python

   criterion = build_loss('rul_failure')
   value = criterion(torch.stack((p, p.sigmoid()), 1), torch.stack((y, (y > 1).float()), 1))

Probabilistic scoring and evidence
----------------------------------

.. _loss-gaussian_nll:

gaussian_nll
~~~~~~~~~~~~

:Registry options: ``reduction``, ``min_scale``, ``full``
:Operands: ``mean``, ``std``, ``target``
:Required labels: Observed RUL
:Reduction: Mean, sum or unreduced elementwise scores
:Protocols: :ref:`conditional_gaussian_regression <protocol-conditional_gaussian_regression>`, :ref:`supervised <protocol-supervised>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
:Reference: :ref:`Scoring <reference-scoring>`

.. autofunction:: rulforge.losses.probabilistic.gaussian_nll

.. code-block:: python

   criterion = build_loss('gaussian_nll')
   value = criterion(p, s, y)

.. _loss-gaussian_crps:

gaussian_crps
~~~~~~~~~~~~~

:Registry options: ``reduction``, ``min_scale``
:Operands: ``mean``, ``std``, ``target``
:Required labels: Observed RUL
:Reduction: Mean, sum or unreduced elementwise scores
:Protocols: :ref:`conditional_gaussian_regression <protocol-conditional_gaussian_regression>`, :ref:`diffusion_pretraining <protocol-diffusion_pretraining>`, :ref:`supervised <protocol-supervised>`, :ref:`window_reconstruction <protocol-window_reconstruction>`
:Reference: :ref:`Scoring <reference-scoring>`

.. autofunction:: rulforge.losses.probabilistic.gaussian_crps

.. code-block:: python

   criterion = build_loss('gaussian_crps')
   value = criterion(p, s, y)

.. _loss-empirical_crps:

empirical_crps
~~~~~~~~~~~~~~

:Registry options: ``fair``, ``reduction``
:Operands: ``samples``, ``target``
:Required labels: Observed RUL
:Reduction: Empirical CRPS per observation with mean, sum or no reduction
:Protocols: :ref:`joint_variational_reconstruction <protocol-joint_variational_reconstruction>`, :ref:`variational_latent_dynamics <protocol-variational_latent_dynamics>`
:Reference: :ref:`Scoring <reference-scoring>`

.. autofunction:: rulforge.losses.probabilistic.empirical_crps

.. code-block:: python

   criterion = build_loss('empirical_crps')
   value = criterion(draws, y)

.. _loss-sampled_rmse:

sampled_rmse
~~~~~~~~~~~~

:Registry options: ``epsilon``
:Operands: ``samples``, ``target``
:Required labels: Observed RUL
:Reduction: Mean across draws of each draw's observation-wise RMSE.
:Protocols: :ref:`joint_variational_reconstruction <protocol-joint_variational_reconstruction>`, :ref:`variational_latent_dynamics <protocol-variational_latent_dynamics>`
:Reference: Local construction or standard operation. A specific reference is unassigned.

The implementation computes one RMSE per draw and averages those RMSEs. Use draws shaped (S, B) and observed RUL shaped (B,).

.. math::

   L=\frac1S\sum_{s=1}^S\sqrt{\frac1B\sum_{i=1}^B(\hat y_{si}-y_i)^2+\epsilon}

.. autoclass:: rulforge.losses.probabilistic.SampledRMSELoss
   :members: forward

.. code-block:: python

   criterion = build_loss('sampled_rmse')
   value = criterion(draws, y)

.. _loss-rgcnu_mean_std:

rgcnu_mean_std
~~~~~~~~~~~~~~

:Registry options: ``mix``
:Operands: ``prediction``, ``target``, ``log_variance``
:Required labels: Observed RUL
:Reduction: Mean Gaussian location-scale term mixed with summed dispersion penalty
:Protocols: Standalone objective
:Reference: Local construction or standard operation. A specific reference is unassigned.

Requires an explicit mix and a log-variance tensor. The active RGCNU preset fits point MSE and exposes a point forecast.

.. autofunction:: rulforge.losses.probabilistic.rgcnu_mean_std

.. code-block:: python

   criterion = build_loss('rgcnu_mean_std', mix=0.5)
   value = criterion(p, y, s.log())

.. _loss-evidential_nll:

evidential_nll
~~~~~~~~~~~~~~

:Registry options: ``regularization``, ``eps``
:Operands: ``params``, ``y``
:Required labels: Observed RUL
:Reduction: Batch mean of NLL and evidence penalty
:Protocols: :ref:`adversarial_censoring <protocol-adversarial_censoring>`
:Reference: :ref:`Evidential <reference-evidential>`

.. autofunction:: rulforge.losses.adversarial.evidential_nll

.. code-block:: python

   criterion = build_loss('evidential_nll')
   value = criterion((p, s, 2 * s, s), y)

Variational and Bayesian objectives
-----------------------------------

.. _loss-bayesian_gaussian:

bayesian_gaussian
~~~~~~~~~~~~~~~~~

:Registry options: ``kl_weight``, ``reduction``
:Operands: ``mean``, ``std``, ``target``, ``kl``
:Required labels: Observed RUL
:Reduction: Configured reduction of Gaussian NLL plus weighted KL
:Protocols: :ref:`weight_posterior_regression <protocol-weight_posterior_regression>`
:Reference: :ref:`Bayesrul <reference-bayesrul>`

.. autofunction:: rulforge.losses.variational.bayesian_gaussian

.. code-block:: python

   criterion = build_loss('bayesian_gaussian')
   value = criterion(p, s, y, p.sum())

.. _loss-negative_weight_elbo:

negative_weight_elbo
~~~~~~~~~~~~~~~~~~~~

:Registry options: ``dataset_size``, ``input_elements``
:Operands: ``mean_nll``, ``kl``
:Required labels: Observed RUL for conditional NLL
:Reduction: Scalar NLL plus training-set-normalized KL
:Protocols: :ref:`conditional_gaussian_regression <protocol-conditional_gaussian_regression>`
:Reference: :ref:`Lrt <reference-lrt>`

Pass scalar mean conditional NLL and scalar weight KL. Supply the positive training-set size and optional input-element count when building the loss.

.. math::

   L=\frac{\overline{\mathrm{NLL}}+\mathrm{KL}(q\|p)/N_{\mathrm{train}}}{n_{\mathrm{input}}}

.. autofunction:: rulforge.losses.variational.negative_weight_elbo

.. code-block:: python

   criterion = build_loss('negative_weight_elbo', dataset_size=8)
   value = criterion(p.mean(), s.sum())

.. _loss-variational_mse:

variational_mse
~~~~~~~~~~~~~~~

:Registry options: ``kl_weight``
:Operands: ``prediction``, ``target``, ``mean``, ``logvar``
:Required labels: Sensor signal or observed RUL
:Reduction: Mean squared error plus weighted Gaussian KL
:Protocols: :ref:`variational_readout <protocol-variational_readout>`, :ref:`variational_reconstruction_transfer <protocol-variational_reconstruction_transfer>`
:Reference: :ref:`Variational <reference-variational>`

.. autofunction:: rulforge.losses.variational.variational_mse

.. code-block:: python

   criterion = build_loss('variational_mse')
   value = criterion(p, y, z, torch.zeros_like(z))

.. _loss-standard_kl_scale:

standard_kl_scale
~~~~~~~~~~~~~~~~~

:Registry options: None
:Operands: ``mean``, ``std``
:Required labels: No labels
:Reduction: Sum over latent channels, mean over observations
:Protocols: :ref:`variational_latent_dynamics <protocol-variational_latent_dynamics>`
:Reference: :ref:`Variational <reference-variational>`

.. autofunction:: rulforge.losses.variational.standard_kl_scale

.. code-block:: python

   criterion = build_loss('standard_kl_scale')
   value = criterion(z, torch.ones_like(z))

.. _loss-sampled_kl:

sampled_kl
~~~~~~~~~~

:Registry options: ``epsilon``
:Operands: ``samples``
:Required labels: No labels
:Reduction: Sum over latent channels, mean over observations
:Protocols: :ref:`joint_variational_reconstruction <protocol-joint_variational_reconstruction>`
:Reference: :ref:`Variational <reference-variational>`

.. autofunction:: rulforge.losses.variational.sampled_kl

.. code-block:: python

   criterion = build_loss('sampled_kl')
   value = criterion(torch.stack((z, z + 0.5)))

.. _loss-sequential_elbo:

sequential_elbo
~~~~~~~~~~~~~~~

:Registry options: ``kl_weight``
:Operands: ``output``, ``target``
:Required labels: Observed RUL or reconstruction input according to branch
:Reduction: Sum over feature axes, then mean over batch and time for NLL and KL
:Protocols: :ref:`sequential_variational <protocol-sequential_variational>`
:Reference: :ref:`Variational <reference-variational>`

.. autofunction:: rulforge.losses.variational.sequential_elbo

.. code-block:: python

   criterion = build_loss('sequential_elbo')
   value = criterion(dict(mu=z[None], std=torch.ones_like(z[None]), mu_q=z[None], std_q=torch.ones_like(z[None]), mu_p=z[None], std_p=torch.ones_like(z[None])), z[None])

Pairing, contrast and time
--------------------------

.. _loss-pair_gap:

pair_gap
~~~~~~~~

:Registry options: ``margin``
:Operands: ``change``, ``gap``
:Required labels: Relative temporal gaps
:Reduction: Mean absolute discrepancy above the margin
:Protocols: :ref:`anchor_pair_refinement <protocol-anchor_pair_refinement>`, :ref:`ordinal_pretraining <protocol-ordinal_pretraining>`
:Reference: Local construction or standard operation. A specific reference is unassigned.

The anchor refinement and ordinal procedures use time-gap constraints. Pair-distance pretraining can instead fit an ordinary point loss to its relative-time target.

.. autofunction:: rulforge.losses.transport.pair_gap

.. code-block:: python

   criterion = build_loss('pair_gap')
   value = criterion(p, y)

.. _loss-siamese_mae:

siamese_mae
~~~~~~~~~~~

:Registry options: ``weight``
:Operands: ``first``, ``second``, ``gap``, ``target_first``, ``target_second``
:Required labels: Observed endpoint RULs and relative gap
:Reduction: Mean point MAE terms with weighted gap MAE
:Protocols: :ref:`paired_regression <protocol-paired_regression>`
:Reference: Local construction or standard operation. A specific reference is unassigned.

.. autofunction:: rulforge.losses.structured.siamese_mae

.. code-block:: python

   criterion = build_loss('siamese_mae')
   value = criterion(p, p + 1, -s, y, y + 1)

.. _loss-supcr:

supcr
~~~~~

:Registry options: ``tau``, ``normalize``, ``squared``
:Operands: ``z1``, ``z2``, ``y``
:Required labels: Continuous targets determine relative distances
:Reduction: Mean contrastive log loss over eligible pairs
:Protocols: :ref:`target_distance_contrastive <protocol-target_distance_contrastive>`
:Reference: :ref:`Supcr <reference-supcr>`

.. autofunction:: rulforge.losses.contrastive.supcr_loss

.. code-block:: python

   criterion = build_loss('supcr')
   value = criterion(z, z + 0.1, y)

.. _loss-temporal_pairwise_crps:

temporal_pairwise_crps
~~~~~~~~~~~~~~~~~~~~~~

:Registry options: ``fair``
:Operands: ``z1``, ``z2``, ``y``
:Required labels: Paired temporal displacement
:Reduction: Scalar empirical CRPS of displacement
:Protocols: :ref:`paired_temporal_pretraining <protocol-paired_temporal_pretraining>`
:Reference: :ref:`Scoring <reference-scoring>`

.. autofunction:: rulforge.losses.temporal.temporal_pairwise_loss

.. code-block:: python

   criterion = build_loss('temporal_pairwise_crps')
   value = criterion(z[None], (z + 0.5)[None], y)

.. _loss-temporal_displacement_crps:

temporal_displacement_crps
~~~~~~~~~~~~~~~~~~~~~~~~~~

:Registry options: ``latent_dim``, ``eps``, ``lambda_reg``
:Operands: ``mu``, ``beta``, ``i``, ``j``, ``delta_t``
:Required labels: Relative time gaps
:Reduction: Mean analytical CRPS with projected displacement variance penalty
:Protocols: :ref:`diffusion_pretraining <protocol-diffusion_pretraining>`
:Reference: :ref:`Scoring <reference-scoring>`

.. autoclass:: rulforge.losses.temporal.TemporalDisplacementCRPSLoss
   :members: forward

.. code-block:: python

   criterion = build_loss('temporal_displacement_crps', latent_dim=2)
   value = criterion(z, torch.ones_like(z), torch.tensor([0]), torch.tensor([1]), y[:1])

.. _loss-sinkhorn:

sinkhorn
~~~~~~~~

:Registry options: ``blur``
:Operands: ``x``, ``y``
:Required labels: Label information supplied by the calling plan
:Reduction: Debiased scalar Sinkhorn transport cost
:Protocols: :ref:`ordinal_pretraining <protocol-ordinal_pretraining>`
:Reference: :ref:`Sinkhorn <reference-sinkhorn>`

The transport cost uses squared Euclidean distance divided by two and entropy parameter blur squared. The ordinal protocol can use the divergence inside its transport term.

.. autofunction:: rulforge.losses.transport.sinkhorn_divergence

.. code-block:: python

   criterion = build_loss('sinkhorn')
   value = criterion(z, z + 0.1)

.. _loss-proposal_ranking:

proposal_ranking
~~~~~~~~~~~~~~~~

:Registry options: ``margin``, ``weights``, ``num_points``, ``window_ratio``, ``min_points``
:Operands: ``scores``, ``cycle``, ``tuplets``, ``rul``, ``fail_ids``, ``reference``, ``sinkhorn``
:Required labels: Relative time and observed RUL for applicable transport terms
:Reduction: Weighted scalar combination of ranking and optional distribution terms
:Protocols: :ref:`ordinal_pretraining <protocol-ordinal_pretraining>`
:Reference: :ref:`Sinkhorn <reference-sinkhorn>`

.. autofunction:: rulforge.losses.transport.proposal_ranking

.. code-block:: python

   criterion = build_loss('proposal_ranking')
   value = criterion(p, y, [[0, 1]])

Structured objectives and penalties
-----------------------------------

.. _loss-similarity_reconstruction:

similarity_reconstruction
~~~~~~~~~~~~~~~~~~~~~~~~~

:Registry options: ``reconstruction_weight``, ``supervision_weight``
:Operands: ``reconstruction``, ``signal``, ``prediction``, ``target``, ``mask``
:Required labels: Sensor signal and health indicator targets
:Reduction: Weighted combination of two masked mean squared errors
:Protocols: :ref:`health_indicator_reconstruction <protocol-health_indicator_reconstruction>`
:Reference: Local construction or standard operation. A specific reference is unassigned.

.. autofunction:: rulforge.losses.structured.similarity_reconstruction

.. code-block:: python

   criterion = build_loss('similarity_reconstruction')
   value = criterion(z[None], z[None], p.view(1, 2, 1), y[None], None)

.. _loss-koopman_consistency:

koopman_consistency
~~~~~~~~~~~~~~~~~~~

:Registry options: None
:Operands: ``target``, ``prediction``
:Required labels: Future observed encoder output
:Reduction: Mean squared Euclidean error
:Protocols: :ref:`variational_latent_dynamics <protocol-variational_latent_dynamics>`
:Reference: :ref:`Koopman <reference-koopman>`

.. autofunction:: rulforge.losses.structured.koopman_consistency

.. code-block:: python

   criterion = build_loss('koopman_consistency')
   value = criterion(z, z + 0.1)

.. _loss-rbm_contrastive_divergence:

rbm_contrastive_divergence
~~~~~~~~~~~~~~~~~~~~~~~~~~

:Registry options: None
:Operands: ``positive``, ``negative``
:Required labels: No labels
:Reduction: Negative phase statistic minus positive phase statistic
:Protocols: :ref:`contrastive_divergence <protocol-contrastive_divergence>`
:Reference: :ref:`Rbm <reference-rbm>`

.. autofunction:: rulforge.losses.structured.rbm_contrastive_divergence

.. code-block:: python

   criterion = build_loss('rbm_contrastive_divergence')
   value = criterion(p.sum(), y.sum())

.. _loss-graph_smoothness:

graph_smoothness
~~~~~~~~~~~~~~~~

:Registry options: ``gamma``
:Operands: ``features``, ``adjacency``
:Required labels: No labels for the penalty
:Reduction: Mean adjacency-weighted squared distance plus adjacency norm penalty
:Protocols: :ref:`graph_regression <protocol-graph_regression>`
:Reference: Local construction or standard operation. A specific reference is unassigned.

.. autofunction:: rulforge.losses.regularization.graph_smoothness

.. code-block:: python

   criterion = build_loss('graph_smoothness', gamma=0.1)
   value = criterion(z[None], torch.ones(1, 2, 2))

.. _loss-kl_div:

kl_div
~~~~~~

:Registry options: ``reduction``
:Operands: ``log_prior``, ``score``
:Required labels: No labels for the penalty
:Reduction: KL with configurable reduction and a batchmean default
:Protocols: :ref:`graph_regression <protocol-graph_regression>`
:Reference: :ref:`Variational <reference-variational>`

.. autofunction:: rulforge.losses.variational.pooling_kl

.. code-block:: python

   criterion = build_loss('kl_div')
   value = criterion(q.log(), q)

.. _loss-ewc:

ewc
~~~

:Registry options: None
:Operands: ``parameters``, ``fisher``, ``reference``, ``weight``
:Required labels: Labels used to estimate Fisher in the plan
:Reduction: Half the weighted sum of Fisher-scaled squared deviations
:Protocols: :ref:`anchor_pair_refinement <protocol-anchor_pair_refinement>`
:Reference: :ref:`Ewc <reference-ewc>`

The Fisher diagonal and reference have one tensor of the matching shape for each named parameter being penalized. The weight is a runtime operand.

.. autofunction:: rulforge.losses.regularization.ewc_penalty

.. code-block:: python

   criterion = build_loss('ewc')
   value = criterion([("w", w)], {"w": s}, {"w": y}, 0.5)

.. _loss-gan_censored:

gan_censored
~~~~~~~~~~~~

:Registry options: ``failure_weight``, ``censor_weight``, ``matching_weight``, ``generated_weight``, ``epsilon``
:Operands: ``prediction``, ``time``, ``censor_time``, ``scale``, ``real_features``, ``neighbor_features``, ``generated_features``
:Required labels: Observation times and censoring endpoint. Observed RUL is used by a separate supervised term.
:Reduction: Weighted sum of independently reduced observed, censored and matching terms
:Protocols: :ref:`adversarial_censoring <protocol-adversarial_censoring>`
:Reference: Local construction or standard operation. A specific reference is unassigned.

The censor-aware term takes elapsed times, one scalar censoring endpoint and aligned feature means. The adversarial protocol separately fits observed RUL. This objective is a censoring penalty.

.. autofunction:: rulforge.losses.adversarial.gan_censored

.. code-block:: python

   criterion = build_loss('gan_censored')
   value = criterion(p, y, torch.tensor(3.0), 4.0, z, z + 0.1, z + 0.2)
