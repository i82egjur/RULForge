Example
-------

.. code-block:: python

   from rulforge.components.generic.layers.same_conv_2d import SameConv2d

   import torch
   layer = SameConv2d(3, 4, kernel_size=(2, 4))
   assert tuple(layer(torch.zeros(2, 3, 5, 7)).shape) == (2, 4, 5, 7)
