Example
-------

.. example-policy: DEVELOPMENT Internal registry or architecture implementation reference.

.. code-block:: python

   from rulforge.components.generic.projectors import MaskedLSTMOutput

   import torch
   from rulforge.components.encoders import MaskedVariationalLSTM

   x = torch.zeros(2, 5, 3)
   x[0, -2:] = -99.
   encoded = MaskedVariationalLSTM(3, 4).encode_features(x)
   assert isinstance(encoded, MaskedLSTMOutput)
   assert encoded.lengths.tolist() == [3, 5]
