Computation and interfaces
--------------------------

Input representation is ``lstm_state``. Point RUL (B, 1) and temporal attention weights (B, T). Decoder input window, encoder sequence and (hidden, cell) state.

Examples
--------

.. code-block:: python

   import torch
   from rulforge.components.generic.decoders.recurrent.seq2seq import Seq2SeqDecoder

   component = Seq2SeqDecoder(4, 1, 8, 6, 3).eval()
   with torch.no_grad():
       result = component(torch.randn(2, 1, 4), torch.randn(2, 6, 8), (torch.zeros(1, 2, 8), torch.zeros(1, 2, 8)))

See also
--------

See :doc:`Component injection </models/direct_regression/deterministic/DirectRegression>` for input and consumer compatibility.

Used by :doc:`Attention LSTM regression </models/direct_regression/available_architectures/recurrent/AttentionLSTM>`.
