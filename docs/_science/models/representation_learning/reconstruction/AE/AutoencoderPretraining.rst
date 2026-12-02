Example
-------

.. code-block:: python

   from rulforge.components.representation_learning.reconstruction.cnn_autoencoder import AutoencoderPretraining

   import torch
   model = AutoencoderPretraining(3, 12, 4, 3, 4, 4, 0., 0.).eval()
   signal = torch.zeros(2, 3, 12)
   reconstruction = model(signal)
   assert reconstruction.shape == signal.shape
