Example
-------

.. code-block:: python

   from rulforge.components.generic.inference.distributions import prediction_interval

   import numpy as np
   prediction = dict(kind="gaussian", mean=np.array([5.]), std=np.array([1.]))
   lower, upper = prediction_interval(prediction, confidence=0.9)
   assert lower[0] < 5. < upper[0]
