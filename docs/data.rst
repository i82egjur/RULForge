Data Management
===============

Dataset loading
---------------

Use :func:`rulforge.data.load_partitions` to inspect standard pre-windowed
data. Give :func:`rulforge.experiment` a dataset name to let the preset select
reader options, graph windows, bearing features and any special test history
requirements.

.. code-block:: python

   from rulforge.data import load_partitions

   data = load_partitions("FD001")
   train_windows, train_rul = data.train
   assert train_windows[0].shape[0] == len(train_rul[0])

Readers resolve their data root from ``RUL_DATASETS_DATA_ROOT`` if set, or
``~/dataset``. Place dataset files in the reader's expected layout. The
available dataset identifiers and reader defaults are in the configuration
below. Availability also depends on local files and preprocessing
dependencies.

.. literalinclude:: ../rulforge/configs/dataset_readers.json
   :language: json
   :lines: 1-30
   :caption: C-MAPSS reader configuration excerpt

* C-MAPSS uses ``FD001`` through ``FD004``. The standard reader uses
  30-step windows, with 50-step graph windows when requested. The FD001
  training-only path fits sensor scaling after choosing the learning split.
* Standard N-CMAPSS readers use ``NCMAPSS1`` through ``NCMAPSS7``.
  With the benchmark presets, ``NCMAPSS`` selects the configured group
  of subsets and a numbered name selects one subset. That path reads
  benchmark windows from the local cache or source HDF5 files and applies
  its own decimation, windowing, split and train-fitted scaling. Its
  validation split is by window and overlapping history can straddle
  training and validation membership.
* Bearing readers use ``FEMTO1`` through ``FEMTO3`` and ``XJU1``
  through ``XJU3``. Presets enable patch feature extraction for bearing
  inputs. The similarity preset requests ordered test prefixes where
  the reader supports them.
* The milling readers accept ``MILLING``, ``CNC_MILLING`` and
  ``MILLING_PHM1``. Model compatibility depends on target and input geometry.

Prepare custom partitions
-------------------------

:class:`rulforge.data.SensorPartitions` accepts three split pairs, the
first containing sensor trajectories and the second containing related
RUL trajectories. Keep entire units in one split when estimating
unit-level generalization. Within each trajectory, store windows in
chronological order as a floating array ``(windows, time, channels)``.
Use one target per window in train and validation. A test trajectory can
instead have one terminal target when the selected prediction adapter
scores terminal windows. Align optional evaluation metadata with
:class:`rulforge.data.TrajectoryMetadata`.

:func:`rulforge.data.loading.segment_series_xy` slides a fixed-length
window over each raw trajectory and uses the label at the window's end.
The stride controls start positions. For a custom pipeline choose one
sensor order and geometry across splits. Fit sensor normalization using
the training data, then transform validation and test with those fitted
statistics. Some preset samplers optionally smooth windows, subsample or
normalize RUL by a training label scale. The predictor restores the
original target units. For settings see ``load_config(model, dataset)``
and the selected :doc:`training/protocols` entry.

Feature extraction
------------------

:class:`rulforge.data.FeatureExtractor` divides each window into
fixed-size patches. It zero-pads the final patch, keeps channel-major
feature order and can compute time-domain, spectral, envelope and
cumulative statistics. The default 11 statistics over two channels
produce 22 feature channels. Inspect geometry before composing a model.

.. code-block:: python

   import torch
   from rulforge.data import FeatureExtractor

   features = FeatureExtractor(features=["mean", "rms"], patch_size=8)
   window = torch.arange(36, dtype=torch.float32).reshape(1, 18, 2)
   assert features.output_shape(18, 2) == (3, 4)
   assert tuple(features(window).shape) == (1, 3, 4)

Labelled, censored and unlabelled sampling
------------------------------------------

A complete run supplies an observed end of life. Several preset samplers
identify complete runs with terminal RUL at most one, in dataset units.
Censoring represents an observed prefix ending before failure. Presets
may route censored windows to reconstruction, form relative time pairs,
mask unknown regression labels or fit an explicit censor-aware penalty.
The CVAE sampler uses the terminal target to route complete and truncated
training histories to separate streams. The modular reconstruction
protocol accepts a distinct label-free pool in
``SensorPartitions(pretraining=...)``.

The experiment selects the sampler together with the protocol.
Window-based supervised samplers form labelled mini-batches. Graph samplers
transpose windows to channel-first form. Paired, sequence and adversarial
samplers retain the ordering, time gaps, neighbouring histories or masks
required by their objectives. A custom ``sampling=`` callable must accept
``SensorPartitions`` and return :class:`rulforge.trainers.LoaderPartitions`
with the particular stage streams required by the preset.

Set ``SensorPartitions.censored_proportion`` to override the sampler's
censoring setting when the selected sampler uses it. ``None`` delegates to
the preset. Some samplers derive complete versus censored membership
directly from the supplied trajectory endpoints. Validation and test
censoring masks in ``TrajectoryMetadata`` are used for evaluation alignment.
