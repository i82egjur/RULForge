Landmarks and censoring
-----------------------

A survival forecast estimates the time from a landmark to terminal failure,
conditional on the asset having survived to that landmark. Fit on complete
trajectories and right-censored prefixes using observed follow-up in a common
unit such as cycles. The model returns a point estimate and a
:class:`~rulforge.components.survival.distributions.residual.SurvivalDistribution` in the original units.

Fit external trajectories
~~~~~~~~~~~~~~~~~~~~~~~~~

Each array contains chronological sensor rows. Split by asset before fitting
normalization or building windows. For a censored asset, truncate the sensor
rows first and set the endpoint to the final observed cycle. Supply one target
per trajectory. Use event 1 for observed failure and event 0 for censoring.
For prewindowed input, align one landmark with each window endpoint.

.. code-block:: python

   import numpy as np

   from rulforge import evaluate_predictions
   from rulforge.data import SurvivalTarget
   from rulforge.methods import CoxPH

   # Small example in cycles. Replace these arrays with observed sensor rows.
   rng = np.random.RandomState(4)
   full = rng.normal(size=(8, 3))
   observed_prefix = rng.normal(size=(6, 3))
   data = [full, observed_prefix]
   targets = [
       SurvivalTarget.from_endpoint("A", np.arange(1, 9), endpoint=8, event=1),
       SurvivalTarget.from_endpoint("B", np.arange(1, 7), endpoint=6, event=0),
   ]
   test_run = rng.normal(size=(7, 3))
   test_target = SurvivalTarget.from_endpoint("C", np.arange(1, 8), endpoint=7, event=1)

   model = CoxPH(epochs=2, batch_size=2, lr=0.003, window_size=3)
   model.fit(data, targets, landmark=3)
   forecast = model.predict(test_run, test_target, landmark=3)
   distribution = forecast["distribution"]
   survival = distribution.survival([0, 2, 4])
   interval = distribution.interval(0.9)
   report = evaluate_predictions(**forecast, metrics=["rmse", "nll", "integrated_brier_score"])

   model.save_checkpoint("survival.pt")
   restored = CoxPH(epochs=2, batch_size=2, lr=0.003, window_size=3)
   restored.load_checkpoint("survival.pt")

Use unique asset identifiers across training, validation and test, including
when ID numbers restart in different source files. Pass
``validation_data=(X_val, y_val)`` or ``test_data=(X_test, y_test)`` to ``fit``
to have the method verify disjoint IDs. ``predict(X)`` takes features alone.
For raw trajectories at a common landmark, pass aligned targets and the
landmark to select the correct window, or pass only the preselected windows.

.. dropdown:: Encoder and projector choices

   The default encoder is the registered ``lstm``, with its original readout.
   To use another architecture, pass a registered name, configuration mapping
   or PyTorch module to ``encoder``. The standard ``projector`` argument takes
   ``"original"``, a registered name, an external module, an ordered sequence
   of stages, or ``None`` to bypass the encoder's readout. The head needs
   one vector per window. Supply ``representation_size`` if the final vector
   width is unavailable from component metadata. Use actual, unpadded
   windows. A supplied encoder may implement its own validity handling.

   The Chu, Lee and Yeh survival branch uses ``DiscreteWeibullRUL`` with a
   convolutional recurrent encoder. See the
   :doc:`recurrent projection options </components/encoders/recurrent/recurrent_projection>`
   for its convolution and window geometry. The paper also evaluates an MSE
   regression branch.

.. dropdown:: Landmark cohorts and right censoring

   :math:`t` is the window endpoint, :math:`C` is the observation endpoint,
   and the observed duration is :math:`C-t`. For an uncensored asset,
   :math:`C` is the failure time. CoxPH and DeepHit use one
   window per asset at a common landmark. Cox risk sets include subjects
   with observed duration at least as long as the failure duration. All covariates come from the pre-landmark history.

   Marginal objectives can use multiple windows from each asset. Each
   asset gets the same total weight. This estimates a residual-time
   distribution over the supplied landmark schedule, and windows from the
   same asset are correlated. Use independent, common-landmark cohorts for
   survival concordance and IPCW evaluation. Point and interval summaries
   over multiple windows weight the evaluated windows equally.

.. dropdown:: Likelihoods and time boundaries

   * **WeibullRUL** learns scale :math:`a` and shape :math:`b` with
     :math:`S(t)=\exp[-(t/a)^b]`. A positive-time event contributes
     :math:`\log f(t)`; censoring contributes :math:`\log S(t)`.
   * **DiscreteWeibullRUL** uses integer right endpoints. At cycle
     :math:`j\ge1`, an event contributes :math:`\log[S(j-1)-S(j)]` and
     censoring through cycle :math:`j` contributes :math:`\log S(j)`.
     WTTE interval index zero corresponds to the first interval. The local
     contract coarsens an event recorded at zero into that interval.
     Zero-duration censoring carries zero exposure.
   * **CoxPH** uses event-only partial likelihood with Breslow ties.
     Tied failures and censors enter the risk denominator at that time.
     The training-only Breslow baseline turns the log score into a curve.
     CoxPH fits require observed failures strictly after the landmark.
   * **DeepHit** fits equally spaced intervals from zero to the
     largest observed training duration. An event in :math:`(a,b]` is
     recorded at :math:`b`. Censoring includes only completed intervals,
     so censoring exactly at :math:`b` includes that interval. An event
     recorded at zero enters the first bin. The final event bin and the
     surviving tail are distinct. Supply ``bins`` to set grid resolution.
   * **DeepHit** combines PMF likelihood with exponential ranking on
     cumulative incidence at the earlier failure's grid edge. A comparator
     needs a strictly longer observed duration and must fail in a later bin
     or be observed alive through that edge. Supply ``likelihood_weight``
     and ``sigma``. The model handles one terminal event.

   The mean positive training duration supplies the internal time scale.
   Weibull parameters are converted back to original units. Continuous NLL includes the log-density change of units. A
   continuous Weibull event requires positive duration. A shape below one
   gives an infinite hazard at the origin. All-censored marginal fits have
   no observed failure evidence. Check the training event count before using
   their point or distribution summaries.

.. dropdown:: Point, distribution and evaluation outputs

   ``survival(times)`` returns :math:`P(T>t)` and ``cdf(times)`` returns
   :math:`P(T\le t)`. ``cumulative_hazard(times)`` returns :math:`-\log S(t)`.
   ``hazard(times)`` returns a continuous rate or discrete conditional jump
   probability. ``density(times)`` applies to continuous parametric models.
   ``event_mass`` gives finite event-bin masses and ``tail_mass`` gives the
   surviving probability at the finite horizon. The unrestricted Weibull
   mean is the point output. The discrete Weibull sum uses a tail bound at
   relative tolerance :math:`10^{-9}` and up to 100,000 terms. A sum that
   remains unresolved yields NaN.

   Cox and finite-grid methods return restricted mean survival time (RMST),
   :math:`\int_0^\tau S(t)\,dt`, with :math:`\tau` set to the largest
   observed training duration. Their unrestricted mean is undefined.
   ``median()``, ``quantiles(probabilities)`` and ``interval(confidence)``
   return NaN for levels the curve cannot reach. Curve queries past the
   horizon are undefined. RMST point errors use observed failure durations,
   so the horizon matters when interpreting those errors.

   Pass ``predict(X, y)`` to :func:`rulforge.evaluate_predictions` using
   ``**forecast`` to keep metadata. Point, interval and ordinary CRPS scores
   use observed failures. CRPS requires a fully modeled tail. NLL uses event
   mass/density or the probability of surviving censoring. Cox partial
   likelihood is a training objective and Cox full predictive NLL is
   unavailable here. ``survival_concordance`` uses strictly ordered pairs,
   gives half credit for tied scores, and uses proportional risk or survival
   at the earlier failure time. The existing ``concordance_index`` works
   with latent representation distances.

   ``integrated_brier_score`` uses inverse probability of censoring weights
   fitted on the training common-landmark cohort. Reverse Kaplan–Meier
   removes failures before tied censors. Failures at or before :math:`t`
   use :math:`G(T^-)`; assets followed beyond :math:`t` use :math:`G(t)`.
   Supply ``evaluation_times`` inside positive support or use the default
   65-point grid reported with the score. Undefined metrics yield NaN in
   ``Evaluator.evaluate`` and JSON ``null`` in ``evaluate_predictions``.

Scientific references
---------------------

* `Martinsson, WTTE-RNN (2017) <https://hdl.handle.net/20.500.12380/253611>`_
* `Katzman et al., DeepSurv (2018) <https://doi.org/10.1186/s12874-018-0482-1>`_
* `Lee et al., DeepHit (2018) <https://doi.org/10.1609/AAAI.V32I1.11842>`_
* `Chu, Lee and Yeh, CNN-LSTM for RUL (2020) <https://doi.org/10.1155/2020/8814658>`_
* `Dhada et al., Weibull recurrent neural networks (2023) <https://doi.org/10.1007/s00521-022-07667-7>`_
* `Gerds and Schumacher, IPCW Brier estimation (2006) <https://doi.org/10.1002/bimj.200610301>`_

The implementations were written from the mathematical formulations. Source
revisions, license findings and protocol deviations are recorded in
``reports/survival_rul_integration/SOURCE_AUDIT.md``.


Survival targets
----------------

.. autoclass:: rulforge.data.SurvivalTarget
   :members: from_endpoint
