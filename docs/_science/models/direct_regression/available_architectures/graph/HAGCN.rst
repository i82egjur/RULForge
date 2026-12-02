Overview
--------

Learns coarser graph summaries at successive pooling levels. The readout retains summaries at all three levels, allowing the RUL estimate to depend on multiple sensor resolutions.

The public estimator accepts time-major windows. Internally, the graph adapter presents sensor nodes before time, and the readout converts graph features to one estimate per window.

Architecture
------------

.. image:: /_static/model-diagrams/HAGCN.svg
   :alt: Sensor window. Per-sensor temporal encoder → Cosine graph → Three GIN and pooling levels → Concatenate level means;Pooling KL terms (fit) → Dense RUL head
   :class: model-architecture

Default components include :doc:`regressor (dense_column) </components/regressors/deterministic/MLPHead>`.

Mathematical formulation
------------------------

A cosine adjacency is constructed for each patch. The predictor concatenates node means from the three pooling levels. Training adds ``alpha`` times the sum of three :ref:`loss-kl_div` terms to point MSE.

The supervised point term uses target and prediction in the model's objective units. For batch size :math:`B`, target :math:`y_i` and prediction :math:`\hat y_i`,

.. math::

   L=\frac{1}{B}\sum_{i=1}^B(\hat y_i-y_i)^2.

Training strategy
-----------------

Graph methodology with integrated feature extractor and readout. Point loss with optional graph penalties. Graph predictor and readout. Single stage.

Examples
--------

.. code-block:: python

   import numpy as np
   from rulforge.methods import DirectRegression

   rng = np.random.RandomState(4)
   T, C = 50, 14
   lengths = (4, 6)
   X_train = [rng.normal(size=(n, T, C)).astype("float32") for n in lengths]
   y_train = [np.arange(n - 1, -1, -1, dtype="float32") for n in lengths]
   X_test = rng.normal(size=(5, T, C)).astype("float32")

   model = DirectRegression(architecture='HAGCN', batch_size=4, device="cpu", epochs=1)
   model.fit(X_train, y_train)
   forecast = model.predict(X_test)
   rul = forecast["y_pred"]

Notes and limitations
---------------------

Use the same sensor order, target units and preprocessing at fit and prediction.

References
----------

Li et al. (2021), Hierarchical attention graph convolutional network to fuse multi-sensor signals for remaining useful life prediction. `Catalogue source <https://doi.org/10.1016/j.ress.2021.107878>`_.
