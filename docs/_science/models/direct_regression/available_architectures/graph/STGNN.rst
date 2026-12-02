Overview
--------

Builds a separate graph per patch and follows each sensor through the resulting sequence of graph features. Its graph therefore varies over the window instead of being fixed for the whole sensor history.

The public estimator accepts time-major windows. Internally, the graph adapter presents sensor nodes before time, and the readout converts graph features to one estimate per window.

Architecture
------------

.. image:: /_static/model-diagrams/STGNN.svg
   :alt: Sensor window. Sensor patches → Top-k distance graph → Chebyshev filters → Per-sensor GRU → Flatten and scalar head
   :class: model-architecture

Default components include :ref:`regressor (linear) <api-linear>`.

Mathematical formulation
------------------------

Similarity is :math:`\exp(-\|x_i-x_j\|^2)` with row-wise top-:math:`k` retention. The complete per-node GRU output is flattened. Set ``top_k`` no larger than the number of nodes.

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

   model = DirectRegression(architecture='STGNN', batch_size=4, device="cpu", epochs=1)
   model.fit(X_train, y_train)
   forecast = model.predict(X_test)
   rul = forecast["y_pred"]

Notes and limitations
---------------------

Use the same sensor order, target units and preprocessing at fit and prediction.

References
----------

Liu et al. (2023), Condition monitoring of wind turbines with the implementation of spatio-temporal graph neural network. Engineering Applications of Artificial Intelligence 121, 106000. `Catalogue source <https://doi.org/10.1016/j.engappai.2023.106000>`_.
