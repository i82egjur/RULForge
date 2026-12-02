Example
-------

.. example-policy: DEVELOPMENT Internal registry or architecture implementation reference.

.. code-block:: python

   from rulforge.components.generic.encoders.recurrent.projected import recurrent_projection

   import torch
   encoder = recurrent_projection((8, 3), recurrent_widths=(4, 5),
                                  dense_widths=(2,), dense_activation="relu")
   assert tuple(encoder(torch.zeros(2, 8, 3)).shape) == (2, 2)
