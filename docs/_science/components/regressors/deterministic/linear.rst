Example
-------

.. example-policy: DEVELOPMENT Internal registry or architecture implementation reference.

.. code-block:: python

   from rulforge.components.generic.regressors.deterministic.linear import linear

   import torch
   head = linear(3)
   assert tuple(head(torch.zeros(2, 3)).shape) == (2, 1)
