Overview
--------

Fits an RUL readout while constraining predictions on censored trajectories using their observation times. Its optional generator is trained on a separate alternating path.

The sensor-only stream has the same channel and window geometry as the labelled stream. Observed RUL still determines the scale of the final forecast.

Architecture
------------

.. image:: /_static/model-diagrams/gan.svg
   :alt: Sensor window. Labelled and censored windows → Discriminator features and RUL head;Conditional generator (optional fit) → Point prediction
   :class: model-architecture

The original discriminator uses stacked LSTMs of widths 30 and 10 with dropout 0 and a sigmoid point column. Setting ``evidential=True`` selects an NIG head and its evidential objective. The original generator uses 200-wide noise, a scalar RUL condition and dense hidden widths 200 and 100. Its output must match the prepared feature windows in the configured layout. Replace the encoder/projector with a vector producer and supply a head compatible with the selected objective. The decoder must accept noise and RUL and declare ``noise_dim``. Pass ``decoder=None`` when the generated-feature objective is inactive. Inference uses the discriminator only.

External components are supplied as initialized PyTorch modules. Declare the encoder's ``output_kind`` and ``output_size``, and the consumer's input kind and width where available. Geometry is resolved from effective training windows at fit. ``'original'`` selects the preset architecture. An explicit projector pipeline uses the listed stages in order, and ``None`` passes the incoming representation through when it satisfies the receiving component's contract.

Mathematical formulation
------------------------

The censored objective discourages inconsistent implied failure times and failure before the censoring endpoint. Feature matching, generated contributions and evidential regression depend on configured weights and switches. The public forecast supplies point RUL.

With time :math:`t_i`, normalized prediction :math:`p_i` and training target scale :math:`s`, the implied failure time is :math:`f_i=t_i+s p_i`. The censor endpoint of the trajectory is :math:`c`.

.. math::

   L_{\rm cens,core}=\lambda_{ft} E_i[((f_i-E_i[f_i])/s)^2]+\lambda_{st}E_i[((c-f_i)_+/s)^2].

Objective definitions and reduction conventions are given in :ref:`loss-mse`, :ref:`loss-rmse`, :ref:`loss-evidential_nll`, :ref:`loss-gan_censored`.

Training strategy
-----------------

Discriminator/readout and optional conditional generator. Point/evidential regression, censoring/matching and generator objectives. Discriminator and optional generator alternate. Single stage.

Input and output
----------------

Supply ordered ``(N,T,C)`` arrays (windows, steps, channels) and aligned RUL labels, or raw trajectories with ``window_size``. See :doc:`Sensor inputs </models/index>` for window alignment. ``predict`` returns one result per eligible window. Let ``M`` denote the number of results. The point output is ``y_pred`` of shape ``(M,)``. An explicit censor mask must mark each censored trajectory in full.

Examples
--------

Example A. Original architecture
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from rulforge.methods import SRGAN

   model = SRGAN()

Example B. Replace one component
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from rulforge.methods import SRGAN
   from rulforge.components.representation_learning.generative.conditional_generator import ConditionalGenerator

   model = SRGAN(decoder=ConditionalGenerator(3, 12, noise_dim=16))

Minimal fit and predict
~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   import numpy as np
   from rulforge.methods import SRGAN

   rng = np.random.RandomState(4)
   T, C = 30, 18
   lengths = (8, 10)
   X_train = [rng.normal(size=(n, T, C)).astype("float32") for n in lengths]
   y_train = [np.arange(n - 1, -1, -1, dtype="float32") for n in lengths]
   X_unlabelled = [rng.normal(size=(10, T, C)).astype("float32")]
   X_test = rng.normal(size=(5, T, C)).astype("float32")

   model = SRGAN(batch_size=4, device="cpu", epochs=1, use_generator=False, k_neighbors=2)
   model.fit(X_train, y_train, unlabelled=X_unlabelled)
   forecast = model.predict(X_test)
   rul = forecast["y_pred"]

Notes and limitations
---------------------

Use the same sensor order, target units and preprocessing at fit and prediction.

Component contracts and configuration
-------------------------------------

- **Default.** :ref:`StackedLSTM <api-StackedLSTM>` (``stacked_lstm``) and
  :ref:`SigmoidColumnHead <api-SigmoidColumnHead>` (``sigmoid_linear``) form the point predictor,
  with :ref:`ConditionalGenerator <api-ConditionalGenerator>`, :ref:`RULDiscriminator <api-RULDiscriminator>` and :ref:`EvidentialHead <api-EvidentialHead>`
  (``evidential``) available to the adversarial recipe. The evidential
  objective applies when ``evidential=True``.
- **Registered alternatives and custom components.** An encoder such as
  :ref:`LSTMEncoder <api-LSTMEncoder>` (``lstm``) or a custom module must supply the vector
  used by the point and evidential branches. See :ref:`ProjectorPipeline <api-ProjectorPipeline>`.
  When enabled, the generator must accept conditional noise and RUL and
  return effective sensor windows. Use ``use_generator=False`` to
  disable this branch.
- **Mandatory objectives and policy.** :ref:`gan_censored <api-gan_censored>` scores observed
  and censored examples, while :ref:`evidential_nll <api-evidential_nll>` fits evidence parameters.
  :ref:`Alternating <api-Alternating>` governs the discriminator and generator updates when both
  are active. Inference uses the fitted RUL predictor.

References
----------

A semi-supervised GAN method for RUL prediction using failure and suspension histories. `Catalogue source <https://doi.org/10.1016/j.ymssp.2021.108657>`_.
