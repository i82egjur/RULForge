Computation and interfaces
--------------------------

Input representation is ``sequence``. Sensor sequence (B, T, output_dim). Reparameterized Gaussian samples.

Set ``latent_dim`` and ``output_dim`` for the final-axis widths. ``hidden_dims`` defines the ordered hidden layers and ``activation`` their nonlinearity. ``dropout`` is optional and ``dropout_last`` controls its placement after the final hidden layer. ``container_name`` controls the internal module namespace.

.. dropdown:: Configured variants

   * ``variational_mlp`` uses the ``sequence`` contract.
   * ``one_hidden_sequence_mlp`` uses the ``sequence`` contract.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.generic.decoders.dense.sequence_mlp import MLPDecoder

   component = MLPDecoder(3, 4).eval()
   with torch.no_grad():
       result = component(torch.randn(2, 6, 3))

See also
--------

See :doc:`Component injection </models/direct_regression/deterministic/DirectRegression>` for input and consumer compatibility.

Used by :doc:`CVAE </models/representation_learning/generative/CVAE>`.
