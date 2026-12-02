Example
-------

.. example-policy: DEVELOPMENT Internal registry or architecture implementation reference.

.. code-block:: python

   from rulforge.components.generic.encoders.convolutional.multiview import multiview_cnn

   import torch
   encoder = multiview_cnn((8, 3), view_kernels=(1, 3)).eval()
   assert tuple(encoder(torch.zeros(2, 8, 3)).shape) == (2, encoder.output_size)
