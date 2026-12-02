Example
-------

.. code-block:: python

   from rulforge.components.generic.encoded_regressor import EncodedRegressor

   import torch
   from rulforge.components import LSTMEncoder, MLPHead

   model = EncodedRegressor(LSTMEncoder(3, hidden_dim=4, num_layers=1), MLPHead(4))
   prediction, latent = model.predict_with_representation(torch.zeros(2, 5, 3))
   assert tuple(prediction.shape) == (2, 1)
   assert tuple(latent.shape) == (2, 4)
