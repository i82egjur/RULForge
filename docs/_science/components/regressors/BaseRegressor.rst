Example
-------

.. code-block:: python

   from rulforge.components.generic.regressors import BaseRegressor

   import torch
   from rulforge.components import MLPHead

   head = MLPHead(3, (4,))
   assert isinstance(head, BaseRegressor)
   assert tuple(head(torch.zeros(2, 3)).shape) == (2, 1)
