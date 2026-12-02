Example
-------

.. code-block:: python

   from rulforge.components.pseudo_label.distillation_network import DistillationRegressor

   import torch
   student = DistillationRegressor(3, hidden_dim=4).eval()
   rul = student(torch.zeros(2, 8, 3))
   assert rul.size(0) == 2
