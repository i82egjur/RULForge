Example
-------

.. code-block:: python

   from rulforge.components.similarity.matching.trajectory import TrajectorySimilarity

   import numpy as np
   observed = [np.array([0., 1., 3.])]
   reference = [np.array([0., 1., 3., 7., 8.])]
   rul = TrajectorySimilarity.predict_rul(observed, reference, [5], delta_T=1.,
                                          lam=1., gamma=0.5, top_k=1)
   assert np.allclose(rul, [2.])
