Example
-------

.. code-block:: python

   from rulforge.components.similarity.health_indicators import predict_health_indicator

   import torch
   from rulforge.components import LSTMAutoencoder

   signal = torch.zeros(2, 5, 3)
   valid = torch.ones(2, 5, dtype=torch.uint8)
   valid[0, -2:] = 0
   health = predict_health_indicator(LSTMAutoencoder(3), [(signal, None, valid)], "cpu")
   assert list(map(len, health)) == [3, 5]
