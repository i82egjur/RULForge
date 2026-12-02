Overview
--------

Assumes continuous Weibull survival at interval boundaries and models the event as occurring inside a cycle interval. This accommodates integer recorded failure durations and right censoring.

Observed failures contribute event information and right-censored assets contribute known follow-up. The forecast concerns residual time after the window endpoint. See :doc:`Landmarks and censoring </models/survival/index>` for the common landmark and censoring conventions.

Architecture
------------

.. image:: /_static/model-diagrams/weibull_discrete.svg
   :alt: Sensor window. Window scale and shape → Cycle masses → Discrete Weibull mean
   :class: model-architecture

Mathematical formulation
------------------------

For observed endpoint :math:`j`, event mass is :math:`S(j-1)-S(j)`, censoring uses :math:`S(j)`. A recorded zero failure enters the first interval. The mean uses a bounded numerical tail sum.

Objective definitions and reduction conventions are given in :ref:`loss-weibull_nll`.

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
   from rulforge.methods import DiscreteWeibullRUL

   rng = np.random.RandomState(4)
   X_train = [rng.normal(size=(n, 3)).astype("float32") for n in (8, 6, 9)]
   y_train = [
       SurvivalTarget.from_endpoint(asset, np.arange(1, n + 1), endpoint=n, event=event)
       for asset, n, event in (("A", 8, 1), ("B", 6, 0), ("C", 9, 1))
   ]
   model = DiscreteWeibullRUL(epochs=1, batch_size=2, lr=0.003, window_size=3, device="cpu")
   model.fit(X_train, y_train, landmark=3)
   X_test = rng.normal(size=(3, 3)).astype("float32")
   forecast = model.predict([X_test])
   curve = forecast["distribution"].survival([0, 2, 4])

Custom composition
------------------

Use a convolutional encoder whose pooled output supplies the survival head.
Keep the same landmark and censoring contract as in the example above.

.. code-block:: python

   adapted = DiscreteWeibullRUL(epochs=1, batch_size=2, lr=0.003, window_size=3, device="cpu",
       encoder={"name": "pooled_conv", "hyperparameters": {"embed_dim": 8, "kernel_size": 3}},
   )
   adapted.fit(X_train, y_train, landmark=3)
   distribution = adapted.predict([X_test])["distribution"]
   assert distribution.survival([0, 2, 4]).shape == (1, 3)

Notes and limitations
---------------------

Fit and evaluate on disjoint assets. Calibration depends on the Weibull hazard shape.

Component contracts and configuration
-------------------------------------

- **Default and registered encoders.** :ref:`LSTMEncoder <api-LSTMEncoder>` (``lstm``) with its
  original readout. :ref:`PooledConv <api-PooledConv>` (``pooled_conv``) is another vector
  encoder. Registered or custom :ref:`projector pipelines <api-ProjectorPipeline>`
  must produce one vector per window.
- **Head and custom components.** Use :ref:`SurvivalHead <api-SurvivalHead>` (``survival_head``)
  or supply a compatible head mapping the final vector to two Weibull parameter columns. Pass
  ``representation_size`` when a custom encoder or projector cannot
  declare the vector width.
- **Mandatory objective and inference.** Use the integer-duration branch of :ref:`WeibullLikelihood <api-WeibullLikelihood>`. The fitted
  :ref:`SurvivalDistribution <api-SurvivalDistribution>` supplies the residual-time forecast. Training
  accepts ``optimizer="adam"`` or ``"sgd"``.

References
----------

Martinsson (2017), WTTE-RNN. `Publication <https://hdl.handle.net/20.500.12380/253611>`_. The local interface records duration by right endpoint and coarsens zero failures into the first interval. `Upstream implementation <https://github.com/ragulpr/wtte-rnn>`_.
