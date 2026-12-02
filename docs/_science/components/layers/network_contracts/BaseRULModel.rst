Example
-------

.. code-block:: python

   from rulforge.components.generic.rul_model import BaseRULModel

   import torch
   from rulforge.components import LSTMEncoder, MLPHead
   from rulforge.components.generic.encoded_regressor import EncodedRegressor

   model = EncodedRegressor(LSTMEncoder(3, hidden_dim=4, num_layers=1), MLPHead(4))
   assert isinstance(model, BaseRULModel)
   point, latent = model.predict_with_representation(torch.zeros(2, 5, 3))
   assert point.size(0) == latent.size(0) == 2
