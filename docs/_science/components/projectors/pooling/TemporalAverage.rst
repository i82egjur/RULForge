Computation and interfaces
--------------------------

Average along the declared time axis. Without bins the output is ``(B,D)``; with bins it retains a pooled time axis.

Choose ``time_dim=-1`` for channel-first features or ``time_dim=1`` for time-major features. With ``bins`` supplied, adaptive pooling reduces the time axis to that number of bins.

.. dropdown:: Configured variants

   * ``temporal_average``.
   * ``mean_pooling``.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.generic.projectors.temporal_average import TemporalAverage

   component = TemporalAverage(time_dim=1).eval()
   with torch.no_grad():
       result = component(torch.randn(2, 6, 4))

See also
--------

See :doc:`Projector configuration </components/projectors/index>` for projector ordering and compatibility.
