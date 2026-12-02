Example
-------

.. example-policy: DEVELOPMENT Internal registry or architecture implementation reference.

.. code-block:: python

   from rulforge.components.generic.encoders.convolutional.inception_time.inception_module import inception_time

   import torch
   encoder = inception_time((12, 3), nb_filters=4, use_residual=True,
                            use_bottleneck=True, depth=3, kernel_size=7,
                            bottleneck_size=3, inception_number=1).eval()
   assert tuple(encoder(torch.zeros(2, 12, 3)).shape) == (2, encoder.output_size)
