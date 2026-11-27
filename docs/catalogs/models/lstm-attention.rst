LSTM encoder-decoder with attention
===================================

See the :doc:`public model comparison <../models>`.

:Family: ``lstm-attention``
:Default variant: ``default``
:Selectors: :ref:`lstm-attention <model-lstm-attention>`

.. _model-lstm-attention:

lstm-attention
--------------

:Scientific source: No unique source publication identified for the assembled attention model.
:Attribution: unverified scientific attribution
:Historical aliases: ``attention``
:Encoder: :ref:`seq2seq_lstm <encoder-seq2seq_lstm>`
:Regressor: :ref:`linear <regressor-linear>`
:Decoder: :ref:`seq2seq_lstm <decoder-seq2seq_lstm>`
:Auxiliary components: —
:Protocol: :ref:`supervised <protocol-supervised>`
:Representation objective: No separate pretraining objective.
:Regression objective: :ref:`mse <loss-mse>`
:Configured loss slots: ``supervised`` :ref:`mse <loss-mse>` · ``validation`` :ref:`rmse <loss-rmse>`
:Fine tuning: :ref:`joint <policy-joint>`
:Prediction: point RUL
:Datasets and limits: FD001 is the default. Supply compatible windows and observed training targets. For other datasets, check feature extraction and preset geometry before fitting.
:Implementation provenance: rulforge.models.attention.EncoderDecoder
:Adaptations: Sensor-feature attention feeds an LSTM encoder and an additive-attention decoder with a point head.

Fit and predict with the example dataset. The preset controls the default training schedule.

.. code-block:: python

   from rulforge import experiment

   run = experiment('lstm-attention', 'FD001', device='cpu')
   run.fit()
   forecast = run.predict()

The settings below come from ``load_config('lstm-attention', 'FD001')``. The experiment additionally infers geometry from the windows and applies runtime options such as its seed.

.. raw:: html

   <details><summary>Resolved default configuration</summary>

.. code-block:: json

   {
     "architecture": {
       "attention_multiplier": 2,
       "feature_attention_size": 4,
       "hidden_dim": 8,
       "num_layers": 2
     },
     "architectures": {
       "decoder": "seq2seq_lstm",
       "encoder": "seq2seq_lstm",
       "model": "seq2seq",
       "regressor": "linear"
     },
     "batch_size": 32,
     "early_stopping": 200,
     "epochs": 1000,
     "evaluation": {
       "metrics": null,
       "parameters": {}
     },
     "evaluation_batch_size": 64,
     "feature_extraction_enabled": false,
     "feature_extractor": {
       "band": [
         100.0,
         1000.0
       ],
       "ema_alpha": 0.3,
       "features": [
         "mean",
         "std",
         "msra",
         "rms",
         "peak_to_peak",
         "skewness",
         "kurtosis",
         "crest_factor",
         "clearance_factor",
         "shape_factor",
         "impulse_factor"
       ],
       "patch_size": 64,
       "sampling_rate": 25600.0,
       "spectral_band_width": 1,
       "spectral_interval": 1,
       "stft_frame": 16
     },
     "losses": {
       "supervised": {
         "name": "mse"
       },
       "validation": {
         "name": "rmse"
       }
     },
     "lr": 0.001,
     "preprocessing": {
       "exponential_smoothing": false,
       "seed": 42,
       "smoothing_span": 40
     },
     "scheduler": {
       "factor": 0.5,
       "min_lr": 0.0001,
       "patience": 5
     },
     "training": {
       "builder": "seq2seq",
       "fine_tuning": "joint",
       "objective": "point",
       "optimization": "standard",
       "sampling": "lstm",
       "scheduler": "plateau",
       "trainer": "supervised",
       "validation": "batch_mean"
     },
     "weight_decay": 1e-05
   }

.. raw:: html

   </details>
