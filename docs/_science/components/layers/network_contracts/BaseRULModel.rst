Example
-------

.. code-block:: python

   from rulforge.components.contracts import BaseRULModel

   import torch
   from rulforge.components.encoders import LSTMEncoder
   from rulforge.components.regressors import MLPHead
   from rulforge.components.networks import EncodedRegressor

   model = EncodedRegressor(LSTMEncoder(3, hidden_dim=4, num_layers=1), MLPHead(4))
   assert isinstance(model, BaseRULModel)
   point, latent = model.predict_with_representation(torch.zeros(2, 5, 3))
   assert point.size(0) == latent.size(0) == 2
