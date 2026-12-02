Example
-------

.. code-block:: python

   from rulforge.components.layers import MultiHeadSelfAttention

   import torch
   attention = MultiHeadSelfAttention(embed_dim=4, num_heads=2, dropout=0.)
   signal = torch.zeros(2, 5, 4)
   assert attention(signal).shape == signal.shape
