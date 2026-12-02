"""The FEMTO (PRONOSTIA) Bearing dataset is a collection of run-to-failure
experiments on bearings. Three different operation conditions were used, resulting in
three sub-datasets. Sub-dataset 1 and 2 contain two training runs and five test runs,
while sub-dataset 3 contains only one test run. It was part of the 2012 IEEE
Prognostics Challenge. """

import os
import numpy as np
from typing import List, Tuple, Union, Dict, Optional
from .targets import ReaderTargets
from .data_root import get_data_root
from .abstract import AbstractReader
from .femto_preparator import FemtoPreparator, FEMTO_URL, sliding_window_view


class FemtoReader(AbstractReader):
    """This reader represents the FEMTO (PRONOSTIA) Bearing dataset.

    Each of its three
    sub-datasets contains a training and a test split. By default, the reader
    constructs a validation split for sub-datasets 1 and 2 each by taking the first
    run of the test split. For sub-dataset 3, the second training run is used for
    validation because only one test run is available. The remaining training data is
    denoted as the development split. This run to split assignment can be overridden
    by setting ``run_split_dist``.

    The features contain windows with three channels. Only the two acceleration
    channels are used because the test runs are missing the temperature channel.
    These features are standardized to zero mean and one standard deviation. The
    scaler is fitted on the development data.

    Parameters
    ----------
    fd : int
        Index of the selected sub-dataset.
    window_size : int or None
        Size of the sliding window. Defaults to 2560. Default is ``None``.
    max_rul : int or None
        Maximum RUL value of targets. Default is ``None``.
    percent_broken : float or None
        The maximum relative degradation per time series. Default is ``None``.
    percent_fail_runs : Union[float, List[int]] or None
        The percentage or index list of available time series. Default is
        ``None``.
    truncate_val : bool
        Truncate the validation data with ``percent_broken``, too. Default is
        ``False``.
    run_split_dist : Dict[str, List[int]] or None
        Dictionary that assigns each run idx to each split. Default is
        ``None``.
    first_time_to_predict : List[int] or None
        The time step for each time series before which RUL is constant.
        Default is ``None``.
    norm_rul : bool
        Normalize RUL between zero and one. Default is ``False``.
    truncate_degraded_only : bool
        Only truncate the degraded part of the data (< max RUL). Default is
        ``False``.

    Examples
    --------
    Default splits:
    >>> from rulforge.data import readers
    >>> fd1 = readers.FemtoReader(fd=1)
    >>> fd1.prepare_data()
    >>> features, labels = fd1.load_split("dev")
    >>> features[0].shape
    (2803, 2560, 2)

    Custom splits:
    >>> from rulforge.data import readers
    >>> splits = {"dev": [5], "val": [4], "test": [3]}
    >>> fd1 = readers.FemtoReader(fd=1, run_split_dist=splits)
    >>> fd1.prepare_data()
    >>> features, labels = fd1.load_split("dev")
    >>> features[0].shape
    (2463, 2560, 2)

    Set first-time-to-predict:
    >>> from rulforge.data import readers
    >>> fttp = [10, 20, 30, 40, 50]
    >>> fd1 = readers.FemtoReader(fd=1, first_time_to_predict=fttp)
    >>> fd1.prepare_data()
    >>> features, labels = fd1.load_split("dev")
    >>> labels[0][:15]
    array([2793., 2793., 2793., 2793., 2793., 2793., 2793., 2793., 2793.,
           2793., 2793., 2792., 2791., 2790., 2789.])
    """

    _NUM_TRAIN_RUNS: Dict[int, int] = {1: 2, 2: 2, 3: 2}

    def __init__(
        self,
        fd: int,
        window_size: Optional[int] = None,
        max_rul: Optional[int] = None,
        percent_broken: Optional[float] = None,
        percent_fail_runs: Optional[Union[float, List[int]]] = None,
        truncate_val: bool = False,
        run_split_dist: Optional[Dict[str, List[int]]] = None,
        first_time_to_predict: Optional[List[int]] = None,
        norm_rul: bool = False,
        truncate_degraded_only: bool = False,
    ) -> None:
        """Initialize FemtoReader.

        Create a new FEMTO reader for one of the sub-datasets. By default, the RUL
        values are not capped. The default window size is 2560.

         Use ``first_time_to_predict`` to set an individual RUL inflection point for
        each run. It should be a list with an integer index for each run. The index
        is the time step after which RUL declines. Before the time step it stays
        constant. The ``norm_rul`` argument can then be used to scale the RUL of each
        run between zero and one.

        For more information about using readers refer to the :obj:`benchmarks.datasets.readers` module page.

        Parameters
        ----------
        fd : int
            Index of the selected sub-dataset.
        window_size : int or None
            Size of the sliding window. Defaults to 2560. Default is ``None``.
        max_rul : int or None
            Maximum RUL value of targets. Default is ``None``.
        percent_broken : float or None
            The maximum relative degradation per time series. Default is ``None``.
        percent_fail_runs : Union[float, List[int]] or None
            The percentage or index list of available time series. Default is
            ``None``.
        truncate_val : bool
            Truncate the validation data with ``percent_broken``, too. Default is
            ``False``.
        run_split_dist : Dict[str, List[int]] or None
            Dictionary that assigns each run idx to each split. Default is
            ``None``.
        first_time_to_predict : List[int] or None
            The time step for each time series before which RUL is constant.
            Default is ``None``.
        norm_rul : bool
            Normalize RUL between zero and one. Default is ``False``.
        truncate_degraded_only : bool
            Only truncate the degraded part of the data (< max RUL). Default is
            ``False``.
        """
        self._FEMTO_ROOT = os.path.join(get_data_root(), "FEMTOBearingDataSet")
        super().__init__(
            fd,
            window_size,
            max_rul,
            percent_broken,
            percent_fail_runs,
            truncate_val,
            truncate_degraded_only,
        )

        if (first_time_to_predict is not None) and (max_rul is not None):
            raise ValueError(
                "FemtoReader cannot use 'first_time_to_predict' "
                "and 'max_rul' in conjunction."
            )

        self.run_split_dist = run_split_dist
        self.first_time_to_predict = first_time_to_predict
        self.norm_rul = norm_rul

        self._preparator = FemtoPreparator(
            self.fd, self._FEMTO_ROOT, self.run_split_dist
        )
        self._validate_run_splits(self._preparator.run_split_dist)

    @property
    def hparams(self):
        """Return the settings used to initialize this reader.

        Returns
        -------
        dict
            Reader options and subset identifier.
        """
        hparams = super().hparams
        hparams.update(
            {
                "first_time_to_predict": self.first_time_to_predict,
                "norm_rul": self.norm_rul,
                "run_split_dist": self.run_split_dist,
            }
        )

        return hparams

    @property
    def dataset_name(self) -> str:
        """Return the dataset name.

        Returns
        -------
        str
            Display name of the dataset.
        """
        return "femto"

    @property
    def fds(self) -> List[int]:
        """Indices of available sub-datasets.

        Returns
        -------
        sequence
            Supported subset identifiers.
        """
        return list(self._NUM_TRAIN_RUNS)


    def prepare_data(self) -> None:
        """Prepare the FEMTO dataset.

        This function needs to be called before using the
        dataset and each custom split for the first time.

        The dataset is downloaded from a custom mirror and extracted into the data
        root directory. The whole dataset is converted from CSV files to NPY files to
        speed up loading it from disk. Afterwards, a scaler is fit on the development
        features. Previously completed steps are skipped.
        """
        if not os.path.exists(self._FEMTO_ROOT):
            FemtoPreparator._download_femto(get_data_root())
        self._preparator.prepare_split("dev")
        self._preparator.prepare_split("val")
        self._preparator.prepare_split("test")

    def load_complete_split(
        self, split: str, alias: str
    ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """Load scaled vibration windows and RULs for the selected FEMTO split.

        Parameters
        ----------
        split : str
            Reader partition to load or prepare.
        alias : str
            Optional split alias used by the reader.

        Returns
        -------
        tuple of list
            Per-run sensor windows and their aligned RUL arrays, in split order.
        """
        features, targets = self._preparator.load_runs(split)

        #print(features[0].shape)
        #quit()
        #features = [f[:, -self.window_size :, :] for f in features]  # crop to window
        #from numpy.lib.stride_tricks import sliding_window_view

        #features = scaling.scale_features(features, self._preparator.load_scaler())

        all_windows = []
        all_targets = []

        for f, t in zip(features, targets):
            # f.shape == (n_cycles, n_samples, n_channels)
            # 2) Creo vistas deslizantes por el eje 1 (tiempo)
            #    shape -> (n_cycles, n_windows, window_size, n_channels)
            windows = FemtoPreparator.sliding_window_view(f, window_shape=self.window_size, axis=1)
            self.step = 500
            # 3) Aplico el stride: me quedo sólo con cada `step` ventanas
            windows = windows[:, ::self.step, :, :]

            # 4) Aplano ciclo+ventanas en un solo eje:
            n_cycles, n_win, ws, nch = windows.shape
            windows = windows.reshape(n_cycles * n_win, ws, nch)

            windows = windows.transpose(0, 2, 1)

            all_windows.append(windows)

            # 5) Replico el target de cada ciclo para cada una de sus ventanas
            #    asumiendo t.shape == (n_cycles,)
            #    quedará (n_cycles * n_win,)
            targets_rep = np.repeat(t, n_win)
            all_targets.append(targets_rep)

        # 6) Concateno todo en dos arrays grandes
        #features = np.concatenate(all_windows, axis=0)
        #targets  = np.concatenate(all_targets, axis=0)
        #features = features.transpose(0, 2, 1)

        features = all_windows
        targets = all_targets


        clip = None
        if self.first_time_to_predict is not None:
            clip = lambda values: self._clip_first_time_to_predict(values, split)
        return features, ReaderTargets.adjust_run_targets(targets, self.max_rul, self.norm_rul, clip)

    def _clip_first_time_to_predict(self, targets, split):
        fttp = [
            self.first_time_to_predict[i - 1]
            for i in self._preparator.run_split_dist[split]
        ]
        targets = [np.minimum(t, len(t) - fttp) for t, fttp in zip(targets, fttp)]

        return targets

    def default_window_size(self, fd: int) -> int:
        """Return the default window length for the dataset subset.

        Parameters
        ----------
        fd : int
            Dataset subset or operating-condition identifier.

        Returns
        -------
        int
            Window length in time steps.
        """
        return FemtoPreparator.DEFAULT_WINDOW_SIZE
