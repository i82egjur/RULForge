Computation and interfaces
--------------------------

Select the last recurrent layer from its state tensor. Bidirectional mode concatenates the last forward and backward states.

Set ``bidirectional=True`` for a bidirectional GRU or LSTM. The state tensor is indexed as ``(layers * directions, B, H)``.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.generic.projectors.last_state import LastState

   component = LastState().eval()
   with torch.no_grad():
       result = component((torch.randn(2, 6, 4), (torch.randn(1, 2, 4), torch.randn(1, 2, 4))))

See also
--------

See :doc:`Projector configuration </components/projectors/index>` for projector ordering and compatibility.
