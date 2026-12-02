Computation and interfaces
--------------------------

Input is Sensor windows (B, T, C). The default output is ``(B, output_size)``. Output width equals qubits. The quantum bottleneck requires TorchQuantum. Classical controls share the front end.

Use ``input_shape=(T,C)`` for fixed window geometry and ``width`` for the temporal convolution channels. ``qubits`` is the shared bottleneck width, including the classical controls. Choose ``bottleneck`` from ``quantum``, ``fourier``, ``mlp`` or ``matched_mlp``. ``blocks`` configures reuploading depth, ``entangle`` and ``reupload`` control the quantum circuit, ``hidden`` sizes the classical MLP, and ``dropout`` applies to the front end.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.encoders import CompactTemporalEncoder

   windows = torch.randn(3, 8, 4)
   encoder = CompactTemporalEncoder(
       input_shape=(8, 4),
       bottleneck='mlp',
   ).eval()

   with torch.no_grad():
       representation = encoder(windows)

The preceding example uses the classical MLP bottleneck. The optional
circuit below uses a TorchQuantum installation with a compatible PyTorch
build. It uses a simulator on CPU.

.. example-policy: SKIPPED_OPTIONAL_DEPENDENCY Requires TorchQuantum and a compatible PyTorch installation.

.. code-block:: python

   import torch
   from rulforge.components.encoders import CompactTemporalEncoder

   windows = torch.randn(3, 8, 4)
   encoder = CompactTemporalEncoder(input_shape=(8, 4), bottleneck="quantum").eval()
   with torch.no_grad():
       assert encoder(windows).shape == (3, encoder.output_size)


See also
--------

See :doc:`Component injection </models/direct_regression/deterministic/DirectRegression>` for input and consumer compatibility.
