Example
-------

.. code-block:: python

   from rulforge.components.generic.training.standard import Standard

   import torch
   from torch import nn, optim
   head = nn.Linear(2, 1)
   policy = Standard(lambda params: optim.SGD(params, lr=0.1))
   optimizer, _ = policy.configure(head.parameters())

   def objective():
       return head(torch.ones(3, 2)).pow(2).mean()

   policy.update(optimizer, objective, head.parameters())
