Computation and interfaces
--------------------------

Apply an affine and ReLU transformation to ``(B,D)`` vectors and reshape to the configured ``(B,T,C)``.

Set ``input_size`` to the width of the incoming vector and ``hidden_size=(T,C)`` to the two positive integer output dimensions. ``dropout`` is the optional dropout probability after ReLU.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.generic.projectors.sequence import SequenceProjection

   component = SequenceProjection(4, (6, 3)).eval()
   with torch.no_grad():
       result = component(torch.randn(2, 4))

See also
--------

See :doc:`Projector configuration </components/projectors/index>` for projector ordering and compatibility.
