Computation and interfaces
--------------------------

Transform each time step with a learned additive score and softmax over time. Returns context, optionally with attention weights.

.. dropdown:: Configured variants

   * ``attention_pooling``.
   * ``attention``.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.generic.projectors.attention import SelfAttentionPooling

   component = SelfAttentionPooling(4, 3, return_weights=False).eval()
   with torch.no_grad():
       result = component(torch.randn(2, 6, 4))

See also
--------

See :doc:`Projector configuration </components/projectors/index>` for projector ordering and compatibility.
