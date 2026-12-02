"""Name-selected, channel-independent features of time-domain patches."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from rulforge.configs.model_configuration import feature_config


DEFAULT_FEATURES = tuple(feature_config()["features"])

_EXTRA = (
    "envelope_rms", "max", "min", "median", "mean_abs", "population_std",
    "sample_std", "sample_variance", "raw_rms", "raw_msra", "half_peak_to_peak",
    "population_skewness", "population_kurtosis", "sample_skewness",
    "sample_kurtosis", "adjusted_skewness", "gat_kurtosis", "raw_crest_factor",
    "raw_clearance_factor", "raw_shape_factor", "raw_impulse_factor",
    "signed_crest_factor", "entropy", "arcsin_std", "arctan_std",
    "ema", "spectral_centroid", "peak_frequency", "envelope_mean",
    "band_energy_ratio", "power_mean_frequency", "power_median_frequency",
    "band_power", "occupied_bandwidth", "power_bandwidth", "max_psd",
    "max_amplitude", "max_amplitude_frequency", "stft_magnitude",
    "spectral_energy_difference",
)
_LOG_FEATURES = ("std", "msra", "rms", "peak_to_peak", "envelope_rms")
_SCALARS = DEFAULT_FEATURES + _EXTRA[:-2] + tuple("log_" + n for n in _LOG_FEATURES)
AVAILABLE_FEATURES = _SCALARS + _EXTRA[-2:] + tuple("cumulative_" + n for n in _SCALARS)
_EPS = 1e-8
_LEGACY_FFT = hasattr(torch, "rfft")


def _real_fft(signal, *, onesided=True):
    if _LEGACY_FFT:
        return torch.rfft(signal, 1, onesided=onesided)
    transform = torch.fft.rfft if onesided else torch.fft.fft
    return torch.view_as_real(transform(signal))


def _inverse_real_fft(spectrum, length):
    if _LEGACY_FFT:
        return torch.irfft(spectrum, 1, signal_sizes=(length,))
    return torch.fft.irfft(torch.view_as_complex(spectrum), n=length)


class FeatureExtractor(nn.Module):
    """Map (batch, time, channels) to (batch, patches, channels * feature_width).

    Parameters
    ----------
    features : sequence of str or None
        Nonempty, distinct feature names from AVAILABLE_FEATURES. None selects
        the eleven time-domain statistics in DEFAULT_FEATURES, in their
        declared order. Default is ``None``.
    patch_size : int or None
        Positive raw sample count per patch. None resolves to 64. Default is
        ``None``.
    sampling_rate : float or None
        Positive sampling frequency in Hz. Required for features using
        physical frequency coordinates. Default is ``None``.
    band : sequence of float or None
        Two increasing passband edges in Hz below Nyquist. Required for
        band_energy_ratio. Default is ``None``.
    ema_alpha : float or None
        Coefficient in [0, 1] for cumulative features. None resolves to 0.3.
        Default is ``None``.
    stft_frame : int or None
        STFT frame length and hop in samples. None resolves to 16. Default is
        ``None``.
    spectral_interval : int or None
        Positive FFT-bin lag for spectral-energy differences. None resolves to
        1. Default is ``None``.
    spectral_band_width : int or None
        Positive spectral difference band size, dividing patch_size -
        spectral_interval. None resolves to 1. Default is ``None``.

    Notes
    -----
    The final patch is zero-padded. Features are flattened in channel-major
    order, preserving the requested feature order inside each channel.
    Cumulative features follow an exponential moving average along patches
    within each window.

    Attributes
    ----------
    patch_size : int
        Number of raw time samples per patch.
    features_per_channel : int
        Total width after concatenating the selected features for one channel.
    """

    def __init__(self, features=None, patch_size=None, sampling_rate=None,
                 band=None, ema_alpha=None, stft_frame=None,
                 spectral_interval=None, spectral_band_width=None):
        """Initialize FeatureExtractor.

        Parameters
        ----------
        features : sequence of str or None
            Nonempty, distinct feature names from AVAILABLE_FEATURES. None selects
            the eleven time-domain statistics in DEFAULT_FEATURES, in their
            declared order. Default is ``None``.
        patch_size : int or None
            Positive raw sample count per patch. None resolves to 64. Default is
            ``None``.
        sampling_rate : float or None
            Positive sampling frequency in Hz. Required for features using
            physical frequency coordinates. Default is ``None``.
        band : sequence of float or None
            Two increasing passband edges in Hz below Nyquist. Required for
            band_energy_ratio. Default is ``None``.
        ema_alpha : float or None
            Coefficient in [0, 1] for cumulative features. None resolves to 0.3.
            Default is ``None``.
        stft_frame : int or None
            STFT frame length and hop in samples. None resolves to 16. Default is
            ``None``.
        spectral_interval : int or None
            Positive FFT-bin lag for spectral-energy differences. None resolves to
            1. Default is ``None``.
        spectral_band_width : int or None
            Positive spectral difference band size, dividing patch_size -
            spectral_interval. None resolves to 1. Default is ``None``.

        Raises
        ------
        TypeError
            An option has an unsupported type.
        ValueError
            Feature names, patch geometry or spectral settings are invalid.

        Notes
        -----
        Frequency-domain settings apply to their corresponding spectral features.
        """
        super().__init__()
        options = dict(features=features, patch_size=patch_size, sampling_rate=sampling_rate,
                       band=band, ema_alpha=ema_alpha, stft_frame=stft_frame,
                       spectral_interval=spectral_interval, spectral_band_width=spectral_band_width)
        self.rul_config = feature_config({key: value for key, value in options.items() if value is not None})
        features = self.rul_config["features"]
        patch_size, ema_alpha = self.rul_config["patch_size"], self.rul_config["ema_alpha"]
        self.rul_config.update(sampling_rate=sampling_rate, band=band)
        stft_frame = self.rul_config["stft_frame"]
        spectral_interval = self.rul_config["spectral_interval"]
        spectral_band_width = self.rul_config["spectral_band_width"]
        if isinstance(features, str):
            raise TypeError("Select features with a sequence of names")
        self.features = tuple(features)
        if not self.features or len(set(self.features)) != len(self.features):
            raise ValueError("Select one or more distinct feature names")
        unknown = set(self.features) - set(AVAILABLE_FEATURES)
        if unknown:
            raise ValueError("Unknown features: {}".format(", ".join(sorted(unknown))))
        if not isinstance(patch_size, int) or patch_size < 1:
            raise ValueError("patch_size must be a positive integer")
        self._names = tuple(self._base_name(name) for name in self.features)
        frequency_features = {"spectral_centroid", "peak_frequency", "power_mean_frequency",
                              "power_median_frequency", "occupied_bandwidth",
                              "max_amplitude_frequency", "band_energy_ratio"}
        if sampling_rate is None and frequency_features.intersection(self._names):
            raise ValueError("Supply sampling_rate in Hz for physical frequency features")
        if sampling_rate is not None and (not math.isfinite(sampling_rate) or sampling_rate <= 0):
            raise ValueError("sampling_rate must be positive and finite")
        if not 0 <= ema_alpha <= 1:
            raise ValueError("ema_alpha must be in [0, 1]")
        self.patch_size = patch_size
        self.sampling_rate = sampling_rate
        self.ema_alpha = ema_alpha
        self.stft_frame = stft_frame
        self.spectral_interval = spectral_interval
        self.spectral_band_width = spectral_band_width
        self._cumulative = any(name != base for name, base in zip(self.features, self._names))
        widths = {name: 1 for name in _SCALARS}
        if "stft_magnitude" in self._names:
            if not 1 <= stft_frame or stft_frame // 2 >= patch_size:
                raise ValueError("STFT frame is incompatible with patch_size")
            frames = 1 + (patch_size + 2 * (stft_frame // 2) - stft_frame) // stft_frame
            widths["stft_magnitude"] = frames * (stft_frame // 2 + 1)
        if "spectral_energy_difference" in self._names:
            remaining = patch_size - spectral_interval
            if not 0 < spectral_interval < patch_size or spectral_band_width < 1 or remaining % spectral_band_width:
                raise ValueError("Spectral energy difference requires complete frequency bands")
            widths["spectral_energy_difference"] = remaining // spectral_band_width
        self.features_per_channel = sum(widths[name] for name in self._names)
        if "band_energy_ratio" in self._names:
            self._init_bandpass(band)

    @staticmethod
    def _base_name(name):
        return name[len("cumulative_"):] if name.startswith("cumulative_") else name

    def output_channels(self, raw_channels):
        """Compute the flattened width of the per-patch features.

        Parameters
        ----------
        raw_channels : int
            Number of channels before feature extraction.

        Returns
        -------
        int
            Number of input channels multiplied by features_per_channel.
        """
        return raw_channels * self.features_per_channel

    def output_length(self, raw_length):
        """Compute the number of patches, including a final partial patch.

        Parameters
        ----------
        raw_length : int
            Number of raw time samples per window.

        Returns
        -------
        int
            Ceiling of raw_length divided by patch_size.
        """
        return (raw_length + self.patch_size - 1) // self.patch_size

    def patch_end_values(self, values):
        """Align per-sample targets or masks with the last real sample of each patch.

        Parameters
        ----------
        values : torch.Tensor
            Values with raw time on the last axis, such as (batch, time).

        Returns
        -------
        torch.Tensor
            Final real value from each patch, with leading axes and dtype
            preserved.
        """
        length = values.shape[-1]
        indices = torch.arange(1, self.output_length(length) + 1, device=values.device)
        indices = (indices * self.patch_size - 1).clamp(max=length - 1)
        return values.index_select(-1, indices)

    def patch_padding_mask(self, mask):
        """Mark a feature patch as padding only when all its samples are padding.

        Parameters
        ----------
        mask : torch.Tensor
            Boolean or byte mask with raw time on the last axis and 1 for padding.

        Returns
        -------
        torch.Tensor
            Padding mask with one entry per patch and leading axes preserved.
        """
        length = mask.shape[-1]
        patches = self.output_length(length)
        missing = patches * self.patch_size - length
        mask = F.pad(mask, (0, missing), value=1) if missing else mask
        return mask.reshape(*mask.shape[:-1], patches, self.patch_size).min(dim=-1)[0]

    def output_shape(self, raw_length, raw_channels):
        """Compute the time and channel dimensions of feature windows.

        Parameters
        ----------
        raw_length : int
            Number of raw time samples per window.
        raw_channels : int
            Number of channels before feature extraction.

        Returns
        -------
        tuple of int
            Output patch count and flattened feature channel count.
        """
        return self.output_length(raw_length), self.output_channels(raw_channels)

    def _init_bandpass(self, band):
        import numpy as np
        from scipy.signal import butter, lfilter, lfilter_zi

        nyquist = self.sampling_rate / 2
        if band is None or len(band) != 2 or not 0 < band[0] < band[1] < nyquist:
            raise ValueError("Band edges must be increasing and below Nyquist")
        b, a = butter(4, [band[0] / nyquist, band[1] / nyquist], btype="band")
        self.filter_pad = 3 * max(len(a), len(b))
        if self.patch_size <= self.filter_pad:
            return
        length = self.patch_size + 2 * self.filter_pad
        impulse = np.zeros(length)
        impulse[0] = 1.
        response = lfilter(b, a, impulse)
        initial, _ = lfilter(b, a, np.zeros(length), zi=lfilter_zi(b, a))
        self.filter_fft_size = 1 << (2 * length - 2).bit_length()
        kernel = np.fft.rfft(response, n=self.filter_fft_size)
        self.register_buffer("filter_kernel", torch.from_numpy(np.stack((kernel.real, kernel.imag), axis=-1)))
        self.register_buffer("filter_initial", torch.from_numpy(initial))

    def _band_energy_ratio(self, x):
        pad = self.filter_pad
        if self.patch_size <= pad:
            return x[..., 0] * 0.
        signal = x.double()
        padded = torch.cat((2 * signal[..., :1] - signal[..., 1:pad + 1].flip([-1]),
                            signal, 2 * signal[..., -1:] - signal[..., -pad - 1:-1].flip([-1])), dim=-1)
        kernel = self.filter_kernel.to(dtype=signal.dtype, device=signal.device)
        initial = self.filter_initial.to(dtype=signal.dtype, device=signal.device)

        def filter_once(data):
            spectrum = _real_fft(F.pad(data, (0, self.filter_fft_size - data.shape[-1])))
            real = spectrum[..., 0] * kernel[..., 0] - spectrum[..., 1] * kernel[..., 1]
            imag = spectrum[..., 0] * kernel[..., 1] + spectrum[..., 1] * kernel[..., 0]
            filtered = _inverse_real_fft(torch.stack((real, imag), dim=-1), self.filter_fft_size)
            return filtered[..., :data.shape[-1]] + initial * data[..., :1]

        filtered = filter_once(filter_once(padded).flip([-1])).flip([-1])[..., pad:-pad]
        return (filtered.pow(2).sum(dim=-1) / (signal.pow(2).sum(dim=-1) + _EPS)).to(x.dtype)

    def _patch_features(self, x):
        # Memoize each requested statistic and its prerequisites for this forward.
        n = x.shape[-1]
        cache = {}

        def get(name):
            if name not in cache:
                cache[name] = calculate(name)
            return cache[name]

        def calculate(name):
            if name.startswith("log_"):
                return get(name[4:]).log1p()
            if name == "std":
                return get("population_std").clamp_min(_EPS)
            if name == "population_std":
                return FeatureExtractor._standard_deviation(x, unbiased=False)
            if name == "sample_std":
                return FeatureExtractor._standard_deviation(x, unbiased=True)
            if name == "sample_variance":
                return x.var(dim=-1) if n > 1 else x[..., 0] * 0.
            if name == "mean":
                return x.mean(dim=-1)
            if name == "median":
                ordered = x.sort(dim=-1)[0]
                return (ordered[..., (n - 1) // 2] + ordered[..., n // 2]) / 2
            if name == "centered":
                return x - get("mean").unsqueeze(-1)
            if name == "abs":
                return x.abs()
            if name == "mean_abs":
                return get("abs").mean(dim=-1)
            if name == "legacy_mean_abs":
                return get("mean_abs").clamp_min(_EPS) + _EPS
            if name == "abs_max":
                return get("abs").max(dim=-1)[0]
            if name == "max":
                return x.max(dim=-1)[0]
            if name == "min":
                return x.min(dim=-1)[0]
            if name == "square_mean":
                return x.pow(2).mean(dim=-1)
            if name == "raw_rms":
                return x.norm(dim=-1) / math.sqrt(n)
            if name == "rms":
                return (get("square_mean") + _EPS).sqrt()
            if name == "raw_msra":
                return FeatureExtractor._sqrt_nonnegative(get("abs")).mean(dim=-1).pow(2)
            if name == "msra":
                return get("raw_msra") + _EPS
            if name == "peak_to_peak":
                return get("max") - get("min")
            if name == "half_peak_to_peak":
                return 0.5 * get("peak_to_peak")
            if name in _MOMENTS:
                power, deviation, regularize, correction, offset = _MOMENTS[name]
                moment = get("centered").pow(power).mean(dim=-1)
                divisor = get(deviation).pow(power)
                result = moment / (divisor + _EPS) if regularize else FeatureExtractor._nonzero_ratio(moment, divisor)
                if correction == "skew":
                    result = result * n ** 2 / ((n - 1) * (n - 2)) if n > 2 else result * 0.
                elif correction == "kurt":
                    result = result * n * (n * (n + 1) - 3 * (n - 1) ** 3) / ((n - 1) * (n - 2) * (n - 3)) if n > 3 else result * 0.
                return result + offset
            if name in _RATIOS:
                numerator, denominator, epsilon = _RATIOS[name]
                dividend = get(numerator)
                divisor = get(denominator) + epsilon
                if epsilon or denominator == "legacy_mean_abs":
                    return dividend / divisor
                return FeatureExtractor._nonzero_ratio(dividend, divisor)
            if name == "entropy":
                return -(F.softmax(x, dim=-1) * F.log_softmax(x, dim=-1)).sum(dim=-1)
            if name in ("arcsin_std", "arctan_std"):
                transformed = x.clamp(-1 + 1e-7, 1 - 1e-7).asin() if name == "arcsin_std" else x.atan()
                return FeatureExtractor._standard_deviation(transformed, unbiased=True)
            if name == "ema":
                index = torch.arange(n - 1, -1, -1, dtype=x.dtype, device=x.device)
                weights = (1 - self.ema_alpha) ** index
                return x[..., 0] * weights[0] + self.ema_alpha * (x[..., 1:] * weights[1:]).sum(dim=-1)
            if name == "spectrum":
                # A single full FFT also supplies the one-sided magnitude and Hilbert envelope.
                return _real_fft(x, onesided=False)
            if name == "magnitude":
                return get("spectrum").norm(dim=-1)
            if name == "onesided_magnitude":
                return get("magnitude")[..., :n // 2 + 1]
            if name in ("frequencies", "onesided_frequencies"):
                bins = torch.arange(n, device=x.device, dtype=x.dtype)
                if name == "onesided_frequencies":
                    bins = bins[:n // 2 + 1]
                else:
                    bins = torch.where(bins < (n + 1) // 2, bins, bins - n)
                return bins * (self.sampling_rate / n)
            if name == "spectral_centroid":
                mag = get("onesided_magnitude")
                return (mag * get("onesided_frequencies")).sum(dim=-1) / (mag.sum(dim=-1) + _EPS)
            if name == "peak_frequency":
                return get("onesided_frequencies")[get("onesided_magnitude").argmax(dim=-1)]
            if name == "envelope":
                return FeatureExtractor.hilbert_envelope(x, get("spectrum"))
            if name == "envelope_rms":
                return (get("envelope").pow(2).mean(dim=-1) + _EPS).sqrt()
            if name == "envelope_mean":
                return get("envelope").mean(dim=-1)
            if name == "band_energy_ratio":
                return self._band_energy_ratio(x)
            if name == "psd":
                return get("magnitude").pow(2) / n
            if name == "band_power":
                return get("psd").sum(dim=-1)
            if name in ("power_mean_frequency", "power_median_frequency", "occupied_bandwidth", "max_amplitude_frequency"):
                frequencies = get("frequencies")
                if name == "power_mean_frequency":
                    return (frequencies * get("psd")).sum(dim=-1) / get("band_power").clamp_min(1e-12)
                if name == "power_median_frequency":
                    return frequencies[get("psd").argsort(dim=-1)[..., n // 2]]
                if name == "occupied_bandwidth":
                    return (get("psd") * (frequencies < self.sampling_rate / 2).to(x.dtype)).sum(dim=-1) / get("band_power").clamp_min(1e-12)
                return frequencies[get("magnitude").argmax(dim=-1)]
            if name == "power_bandwidth":
                return get("psd").norm(dim=-1) / get("band_power").clamp_min(1e-12).sqrt()
            if name == "max_psd":
                return get("psd").max(dim=-1)[0]
            if name == "max_amplitude":
                return get("magnitude").max(dim=-1)[0]
            if name == "spectral_energy_difference":
                interval = self.spectral_interval
                spectrum = get("spectrum")
                difference = (spectrum[..., interval:, :] - spectrum[..., :-interval, :]).pow(2).sum(dim=-1)
                return difference.reshape(*x.shape[:-1], -1, self.spectral_band_width).sum(dim=-1)
            if name == "stft_magnitude":
                frame = self.stft_frame
                window = torch.hann_window(frame, periodic=True, dtype=x.dtype, device=x.device)
                options = {} if _LEGACY_FFT else {"return_complex": True}
                values = torch.stft(x.reshape(-1, n), n_fft=frame, hop_length=frame,
                                    win_length=frame, window=window, **options)
                magnitude = values.norm(dim=-1) if _LEGACY_FFT else values.abs()
                return magnitude.reshape(*x.shape[:-1], -1)
            raise ValueError("Unknown feature: {}".format(name))

        results = []
        for name, base in zip(self.features, self._names):
            value = get(base)
            if name.startswith("cumulative_"):
                value = value.cumsum(dim=-1)
                value = value / value.abs().clamp_min(1e-12).sqrt()
            results.append(value)
        if all(value.dim() == x.dim() - 1 for value in results):
            return FeatureExtractor._finite(torch.stack(results, dim=-1))
        return FeatureExtractor._finite(torch.cat([value.unsqueeze(-1) if value.dim() == x.dim() - 1 else value
                                  for value in results], dim=-1))

    def forward(self, x):
        """Extract the configured features from successive signal patches.

        Parameters
        ----------
        x : torch.Tensor
            Floating signal windows of shape (batch, time, channels).

        Returns
        -------
        torch.Tensor
            Features of shape (batch, patches, channels * features_per_channel), in
            the input dtype.
        """
        if x.dim() != 3 or not x.is_floating_point() or not x.shape[1] or not x.shape[2]:
            raise ValueError("Expected floating input with shape (batch, time, channels)")
        batch, length, channels = x.shape
        patches = self.output_length(length)
        x = x.transpose(1, 2).contiguous()
        if patches * self.patch_size != length:
            x = F.pad(x, (0, patches * self.patch_size - length))
        if self._cumulative:
            x = x.reshape(batch, channels, patches, self.patch_size)
        else:
            x = x.reshape(-1, self.patch_size)
        values = self._patch_features(x).reshape(batch, channels, patches, self.features_per_channel)
        return values.transpose(1, 2).reshape(batch, patches, self.output_channels(channels))

    @staticmethod
    def _finite(x):
        x = torch.where(x == x, x, torch.zeros_like(x))
        x = torch.where(x == float("inf"), torch.full_like(x, 1e6), x)
        return torch.where(x == -float("inf"), torch.full_like(x, -1e6), x)

    @staticmethod
    def _sqrt_nonnegative(x):
        # The square root has no finite derivative at zero. Choose zero there.
        if not (x.requires_grad and torch.is_grad_enabled()):
            return x.sqrt()
        positive = x > 0
        safe = torch.where(positive, x, torch.ones_like(x))
        return torch.where(positive, safe.sqrt(), torch.zeros_like(x))

    @staticmethod
    def _standard_deviation(x, unbiased):
        if x.shape[-1] == 1:
            return x[..., 0] * 0.
        if not (x.requires_grad and torch.is_grad_enabled()):
            return x.std(dim=-1, unbiased=unbiased)
        return FeatureExtractor._sqrt_nonnegative(x.var(dim=-1, unbiased=unbiased))

    @staticmethod
    def _nonzero_ratio(numerator, denominator):
        safe = denominator > 0
        divisor = torch.where(safe, denominator, torch.ones_like(denominator))
        return torch.where(safe, numerator / divisor, torch.zeros_like(numerator))

    @staticmethod
    def hilbert_envelope(signal, spectrum=None):
        """Return the magnitude of the analytic signal along the last axis.

        Parameters
        ----------
        signal : torch.Tensor
            Real floating signals with time on the last axis.
        spectrum : torch.Tensor or None
            Two-sided FFT with shape ``(*signal.shape, 2)``, storing real and imaginary
            parts on its last axis. Default is ``None``.

        Returns
        -------
        torch.Tensor
            Real-valued signal envelope of the same shape and dtype as signal.
        """
        if spectrum is None:
            spectrum = _real_fft(signal, onesided=False)
        size = signal.shape[-1]
        h = signal.new_zeros(size)
        h[0] = 1.
        h[1:(size + 1) // 2] = 2.
        if size % 2 == 0:
            h[size // 2] = 1.
        analytic = spectrum * h.unsqueeze(-1)
        if _LEGACY_FFT:
            return torch.ifft(analytic, 1).norm(dim=-1)
        return torch.fft.ifft(torch.view_as_complex(analytic.contiguous())).abs()


# power, standard deviation, regularized denominator, correction, offset
_MOMENTS = {
    "skewness": (3, "std", True, None, 0.),
    "kurtosis": (4, "std", True, None, -3.),
    "population_skewness": (3, "population_std", False, None, 0.),
    "population_kurtosis": (4, "population_std", False, None, -3.),
    "sample_skewness": (3, "sample_std", False, None, 0.),
    "sample_kurtosis": (4, "sample_std", False, None, -3.),
    "adjusted_skewness": (3, "sample_std", False, "skew", 0.),
    "gat_kurtosis": (4, "sample_std", False, "kurt", 0.),
}
_RATIOS = {
    "crest_factor": ("abs_max", "rms", _EPS),
    "clearance_factor": ("abs_max", "msra", _EPS),
    "shape_factor": ("rms", "legacy_mean_abs", 0.),
    "impulse_factor": ("abs_max", "legacy_mean_abs", 0.),
    "raw_crest_factor": ("abs_max", "raw_rms", 0.),
    "raw_clearance_factor": ("abs_max", "raw_msra", 0.),
    "raw_shape_factor": ("raw_rms", "mean_abs", 0.),
    "raw_impulse_factor": ("abs_max", "mean_abs", 0.),
    "signed_crest_factor": ("max", "raw_rms", _EPS),
}


hilbert_envelope = FeatureExtractor.hilbert_envelope
