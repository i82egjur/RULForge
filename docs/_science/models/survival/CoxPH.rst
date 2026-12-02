Overview
--------

Models covariate effects as multiplicative changes to a shared hazard. The risk score becomes an event-time distribution after combining it with the fitted training baseline.

Observed failures contribute event information and right-censored assets contribute known follow-up. The forecast concerns residual time after the window endpoint. See :doc:`Landmarks and censoring </models/survival/index>` for the common landmark and censoring conventions.

Architecture
------------

.. image:: /_static/model-diagrams/cox_ph.svg
   :alt: Sensor window. Scalar log risk → Breslow partial likelihood (fit);Training baseline → Survival curve and RMST
   :class: model-architecture

Mathematical formulation
------------------------

With score :math:`r` and cumulative Breslow baseline :math:`H_0`, :math:`S(t\mid x)=\exp[-H_0(t)e^r]`. Risk sets include tied censorings at each failure time. Fit uses one common landmark.

Objective definitions and reduction conventions are given in :ref:`loss-cox_ph_nll`.

Training strategy
-----------------

Encoder, optional projector and survival head. Censored likelihood and formulation-specific terms. Joint encoder, projector and head. Stores training time grid, censoring fit and Cox baseline.

Input and output
----------------

Supply chronological raw sensor histories or pre-windowed arrays of shape ``(N,T,C)``, with one :class:`~rulforge.data.SurvivalTarget` per asset. Here ``N`` counts windows, ``T`` is window length and ``C`` is sensor count. Targets carry aligned landmarks, follow-up and a binary event indicator. ``predict`` returns ``y_pred`` of shape ``(N,)`` and a :class:`~rulforge.components.survival.distributions.residual.SurvivalDistribution`. Inference uses the original time unit. See :doc:`Landmarks and censoring </models/survival/index>` for domains and tail handling.

Examples
--------

.. code-block:: python

   import numpy as np
   from rulforge.data import SurvivalTarget
   from rulforge.methods import CoxPH

   rng = np.random.RandomState(4)
   X_train = [rng.normal(size=(n, 3)).astype("float32") for n in (8, 6, 9)]
   y_train = [
       SurvivalTarget.from_endpoint(asset, np.arange(1, n + 1), endpoint=n, event=event)
       for asset, n, event in (("A", 8, 1), ("B", 6, 0), ("C", 9, 1))
   ]
   model = CoxPH(epochs=1, batch_size=2, lr=0.003, window_size=3, device="cpu")
   model.fit(X_train, y_train, landmark=3)
   X_test = rng.normal(size=(3, 3)).astype("float32")
   forecast = model.predict([X_test])
   curve = forecast["distribution"].survival([0, 2, 4])

Custom composition
------------------

Use a convolutional encoder whose pooled output supplies the survival head.
Keep the same landmark and censoring contract as in the example above.

.. code-block:: python

   adapted = CoxPH(epochs=1, batch_size=2, lr=0.003, window_size=3, device="cpu",
       encoder={"name": "pooled_conv", "hyperparameters": {"embed_dim": 8, "kernel_size": 3}},
   )
   adapted.fit(X_train, y_train, landmark=3)
   distribution = adapted.predict([X_test])["distribution"]
   assert distribution.survival([0, 2, 4]).shape == (1, 3)

Notes and limitations
---------------------

Fit and evaluate on disjoint assets. The fixed horizon limits point and tail summaries.

Component contracts and configuration
-------------------------------------

- **Default and registered encoders.** :ref:`LSTMEncoder <api-LSTMEncoder>` (``lstm``) with its
  original readout. :ref:`PooledConv <api-PooledConv>` (``pooled_conv``) is another vector
  encoder. Registered or custom :ref:`projector pipelines <api-ProjectorPipeline>`
  must produce one vector per window.
- **Head and custom components.** Use :ref:`SurvivalHead <api-SurvivalHead>` (``survival_head``)
  or supply a compatible head mapping the final vector to one log-risk column. Pass
  ``representation_size`` when a custom encoder or projector cannot
  declare the vector width.
- **Mandatory objective and inference.** Fit the :ref:`CoxLikelihood <api-CoxLikelihood>` partial likelihood at a common landmark. The fitted
  :ref:`SurvivalDistribution <api-SurvivalDistribution>` supplies the residual-time forecast. Training
  accepts ``optimizer="adam"`` or ``"sgd"``.

References
----------

Katzman et al. (2018), DeepSurv. `Publication <https://doi.org/10.1186/s12874-018-0482-1>`_. RULForge uses a sensor-window encoder and constructs a landmark survival curve from the Breslow baseline.
