"""Predefined RUL methodologies and their experiment interface.

Notes
-----
**contrastive-loss**

The contrastive-loss preset uses the relational training plan. Paired views,
target-distance SupCR and release-specific staged readout. Paper provenance
supports the method family. Exact augmentation, optimizer and benchmark parity
remain unverified. Start with ordered floating sensor windows (windows, time,
channels), grouped by trajectory. Window pairs or tuplets retain the trajectory
identity and temporal or label gaps used by the objective. Train the
bidirectional LSTM and projection with supervised contrastive regression using
same-trajectory paired views. Then fit the point readout by MSE on labelled
windows.

The default components are encoder=bidirectional_lstm,
projection=contrastive_projection, regressor=contrastive_mlp. The configured
loss slots are supervised=mse, validation=rmse, pretraining=supcr,
pretraining_validation=supcr. Prediction returns a deterministic point vector
(observations,) in dataset RUL units. The named preset and dataset determine
architecture geometry, training options and which component substitutions are
accepted. Inspect the resolved settings with :func:`rulforge.load_config`.

Base preset options

* ``tau`` (float, default 0.15206535225254367)
  Positive SupCR temperature scaling pair logits.
* ``proj_dim`` (int, default 64)
  Output feature count of the contrastive projection.
* ``proj_mlp_hidden`` (int, default 32)
  Hidden width of the contrastive projection.
* ``unfreeze_epoch`` (int, default 300)
  Epoch controlling the transition to encoder gradient computation.

References
----------
Contrastive BiLSTM-enabled Health Representation Learning for Remaining Useful
Life Prediction (2024).
https://www.sciencedirect.com/science/article/pii/S0951832024002837

Examples
--------
With FD001 available through the reader, fit and predict using the preset.

.. code-block:: python

    from rulforge import experiment

    run = experiment("contrastive-loss", "FD001", device="cpu")
    run.fit()
    forecasts = run.predict()
"""
from ._catalog import available_models, model_catalog
from ._experiment import available_architectures, available_methods, experiment, load_model
from .bayesrul import DeepEnsemble, GaussianRUL
from .ceruleo import (
    CNLSTM, InceptionTime, MSWRLRCN, MVCNN, MultiScaleConvolutional, MultiTaskRUL,
    XCM, XiangQiangJianQiao,
)

__all__ = [
    "DeepEnsemble", "GaussianRUL", "CNLSTM", "InceptionTime", "MSWRLRCN", "MVCNN", "MultiScaleConvolutional",
    "MultiTaskRUL", "XCM", "XiangQiangJianQiao", "available_architectures",
    "available_methods", "available_models", "model_catalog", "experiment", "load_model",
]
