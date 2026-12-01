Computation and interfaces
--------------------------

Input is Sensor windows (B, T, C). The default output is ``(B, output_size)``. Uses the final recurrent state of the unmasked input. Sequence readout returns ``(B,T,D)``, while state readout returns the sequence paired with hidden and cell tensors. Projected readouts use the declared projection width.

.. dropdown:: Configured variants

   * ``lstm`` uses the ``vector`` contract.
   * ``projected_state_lstm`` uses the ``vector`` contract.
   * ``bidirectional_lstm`` uses the ``vector`` contract.
   * ``lstm_state`` uses the ``lstm_state`` contract.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.generic.encoders.recurrent.lstm import LSTMEncoder

   windows = torch.randn(3, 8, 4)
   encoder = LSTMEncoder(
       input_dim=4,
   ).eval()

   with torch.no_grad():
       representation = encoder(windows)

See also
--------

See :doc:`Component injection </models/direct_regression/deterministic/DirectRegression>` for input and consumer compatibility.

Used by :doc:`CBHRL </models/representation_learning/metric_learning/CBHRL>`, :doc:`CoxPH </models/survival/CoxPH>`, :doc:`DeepHit </models/survival/DeepHit>`, :doc:`KIDM </models/representation_learning/metric_learning/KIDM>`, :doc:`Attention LSTM regression </models/direct_regression/available_architectures/recurrent/AttentionLSTM>`, :doc:`StatisticalPseudoLabels </models/pseudo_label/StatisticalPseudoLabels>`, :doc:`WeibullRUL </models/survival/WeibullRUL>`, :doc:`DiscreteWeibullRUL </models/survival/DiscreteWeibullRUL>`.
