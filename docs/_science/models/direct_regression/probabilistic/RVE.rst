Overview
--------

Uses a compact stochastic representation and a supervised RUL objective. A KL penalty regularizes the latent representation even though reconstruction and unlabelled data are not part of the objective.

Training uses observed RUL in sensor windows. The estimator shares the alignment and prediction conventions in :doc:`Sensor inputs </models/index>`.

Architecture
------------

.. image:: /_static/model-diagrams/rve.svg
   :alt: Sensor window. Sentinel-masked recurrent encoder → Mean and log variance → Sample latent vector → Dense point readout per draw
   :class: model-architecture

The original encoder is a sentinel-masked bidirectional LSTM of width 300 per direction with a 2-wide log-variance Gaussian readout. The original point regressor has a 200-wide Tanh hidden layer. An alternative encoder/projector must supply vector means and log variances. A single point column per draw supplies normalized RUL. Training and inference both sample the latent. The objective has no reconstruction decoder.

External components are supplied as initialized PyTorch modules. Declare the encoder's ``output_kind`` and ``output_size``, and the consumer's input kind and width where available. Geometry is resolved from effective training windows at fit. ``'original'`` selects the preset architecture. An explicit projector pipeline uses the listed stages in order, and ``None`` passes the incoming representation through when it satisfies the receiving component's contract.

Mathematical formulation
------------------------

With latent location :math:`\mu`, log variance :math:`\ell`, draw :math:`z=\mu+\exp(\ell/2)\epsilon`, where :math:`\epsilon\sim\mathcal N(0,I)`. Minimize RUL MSE plus weighted standard-normal KL. An all-channel value of −99 marks a padded time step.

For observed RUL :math:`y` and prediction :math:`g(z)` from a sampled latent, the KL is summed over latent coordinates and averaged over examples.

.. math::

   L=\operatorname{MSE}(g(z),y)+\lambda D_{\rm KL}(q\Vert \mathcal N(0,I)).

Objective definitions and reduction conventions are given in :ref:`loss-variational_mse`.

Training strategy
-----------------

Masked recurrent encoder and sampled latent readout. RUL MSE and latent Gaussian KL. Encoder and readout. Single stage.

Input and output
----------------

Supply ordered ``(N,T,C)`` arrays (windows, steps, channels) and aligned RUL labels, or raw trajectories with ``window_size``. See :doc:`Sensor inputs </models/index>` for window alignment. ``predict`` returns one result per eligible window. Let ``M`` denote the number of results. The empirical distribution holds ``samples`` of shape ``(draws, M)`` in RUL units.

Examples
--------

Example A. Original architecture
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   import numpy as np

   from rulforge.methods import RVE

   rng = np.random.RandomState(7)
   X_train = rng.normal(size=(8, 11, 18)).astype(np.float32)
   y_train = np.arange(8, 0, -1, dtype=np.float32)
   X_test = rng.normal(size=(4, 11, 18)).astype(np.float32)

   model = RVE()

Example B. Replace one component
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from rulforge.methods import RVE
   from torch import nn

   model = RVE(regressor=nn.Linear(2, 1))

Minimal fit and predict
~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   import numpy as np
   from rulforge.methods import RVE

   rng = np.random.RandomState(4)
   T, C = 30, 18
   lengths = (8, 10)
   X_train = [rng.normal(size=(n, T, C)).astype("float32") for n in lengths]
   y_train = [np.arange(n - 1, -1, -1, dtype="float32") for n in lengths]
   X_test = rng.normal(size=(5, T, C)).astype("float32")

   model = RVE(batch_size=4, device="cpu", epochs=1, hidden_dim=8, readout_hidden_dim=8, draws=3)
   model.fit(X_train, y_train)
   forecast = model.predict(X_test)
   assert forecast["y_pred"].shape == (4,)
   rul = forecast["distribution"]["samples"].mean(axis=0)

Notes and limitations
---------------------

Use the same sensor order, target units and preprocessing at fit and prediction.

Available Components
--------------------

- **Default.** :ref:`MaskedVariationalLSTM <api-MaskedVariationalLSTM>` (``masked_variational_lstm``) uses
  :ref:`MaskedLSTMOutput <api-MaskedLSTMOutput>`, followed by a tanh :ref:`MLPHead <api-MLPHead>` (``dense_column``).
- **Registered alternatives and custom components.** The latent readout must
  provide two vectors per window, mean and log variance. A vector encoder such
  as :ref:`LSTMEncoder <api-LSTMEncoder>` (``lstm``) can use a :ref:`GaussianProjection <api-GaussianProjection>` with log-variance
  parameterization. The head must return one point column for each latent draw.
- **Mandatory objective and inference.** :ref:`variational_mse <api-variational_mse>` trains the latent and
  point readout together. Prediction resamples the latent and returns empirical
  RUL draws.

References
----------

Costa and Sánchez (2022), Variational Encoding Approach for Interpretable Assessment of Remaining Useful Life Estimation. `Publication <https://doi.org/10.1016/j.ress.2022.108353>`_. The native PyTorch port follows the archived implementation and returns repeated latent RUL draws.
