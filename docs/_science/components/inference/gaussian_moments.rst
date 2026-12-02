Example
-------

.. code-block:: python

   from rulforge.components.generic.inference.distributions import gaussian_moments

   import numpy as np
   mixture = gaussian_moments([[2.], [4.]], [[1.], [1.]])
   assert np.allclose(mixture["mean"], [3.])
   assert np.allclose(mixture["total_variance"], [2.])
