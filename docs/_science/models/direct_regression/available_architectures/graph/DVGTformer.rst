Overview
--------

Uses two correlation views of the same window to model both changes through time and associations between sensors. Virtual time and sensor nodes extend the signal matrix before graph attention. Transformer-style attention uses the correlation graphs to guide both views.

The public estimator accepts time-major windows. Internally, the graph adapter presents sensor nodes before time, and the readout converts graph features to one estimate per window.

Architecture
------------

.. image:: /_static/model-diagrams/DVGTformer.svg
   :alt: Sensor window. Time and sensor embeddings → Pearson time graph;Pearson sensor graph → Alternating temporal and spatial blocks → Flatten and dense head
   :class: model-architecture

Default components include :doc:`regressor (dense_column) </components/regressors/deterministic/MLPHead>`.

Mathematical formulation
------------------------

Adjacencies are Pearson correlations computed on the augmented matrix before adding positional encoding. Each block processes the temporal view and then the transposed spatial view. The flattened output has width :math:`(d_t+1)(d_s+1)` for the two embedding axes.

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

   model = DirectRegression(architecture='DVGTformer', batch_size=4, device="cpu", epochs=1)
   model.fit(X_train, y_train)
   forecast = model.predict(X_test)
   rul = forecast["y_pred"]

Notes and limitations
---------------------

Use the same sensor order, target units and preprocessing at fit and prediction.

References
----------

Wang et al. (2024), DVGTformer: A dual-view graph Transformer to fuse multi- sensor signals for remaining useful life prediction. `Catalogue source <https://www.sciencedirect.com/science/article/pii/S0888327023008439>`_.
