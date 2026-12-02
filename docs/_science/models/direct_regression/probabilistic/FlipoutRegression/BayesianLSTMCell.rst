Example
-------

.. example-policy: DEVELOPMENT Internal registry or architecture implementation reference.

.. code-block:: python

   from rulforge.components.direct_regression.variational.recurrent import BayesianLSTMCell

   import torch
   cell = BayesianLSTMCell(3, 4)
   state = (torch.zeros(2, 4), torch.zeros(2, 4))
   hidden, cell_state = cell(torch.zeros(2, 3), state, sample=False)
   assert hidden.shape == cell_state.shape == state[0].shape
