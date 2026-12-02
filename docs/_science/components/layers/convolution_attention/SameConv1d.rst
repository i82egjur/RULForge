Example
-------

.. code-block:: python

   from rulforge.components.generic.layers.same_conv_1d import SameConv1d

   import torch
   layer = SameConv1d(3, 4, kernel_size=4)
   assert tuple(layer(torch.zeros(2, 3, 7)).shape) == (2, 4, 7)
