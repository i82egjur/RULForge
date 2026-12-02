Example
-------

.. code-block:: python

   from rulforge.components.generic.projectors import MaskedLSTMOutput

   import torch
   from rulforge.components.direct_regression.masked_gaussian import MaskedVariationalLSTM

   x = torch.zeros(2, 5, 3)
   x[0, -2:] = -99.
   encoded = MaskedVariationalLSTM(3, 4).encode_features(x)
   assert isinstance(encoded, MaskedLSTMOutput)
   assert encoded.lengths.tolist() == [3, 5]
