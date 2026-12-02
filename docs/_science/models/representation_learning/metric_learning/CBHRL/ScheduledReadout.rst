Example
-------

.. code-block:: python

   from rulforge.components.representation_learning.fine_tuning import ScheduledReadout

   from torch import nn, optim
   encoder, head = nn.Linear(3, 2), nn.Linear(2, 1)
   strategy = ScheduledReadout(encoder, head, dict(unfreeze_epoch=1,
                               encoder_lr_step=2, encoder_lr_gamma=0.5))
   strategy.optimizers = optim.SGD(head.parameters(), lr=0.1), optim.SGD(encoder.parameters(), lr=0.1)
   strategy.start_epoch(2)
   assert strategy.optimizers[1].param_groups[0]["lr"] == 0.05
