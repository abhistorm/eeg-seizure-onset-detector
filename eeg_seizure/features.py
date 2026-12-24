"""Windowed EEG features, implemented from scratch with NumPy.

Per channel: band powers (delta/theta/alpha/beta/gamma), relative band
powers, line length, Hjorth mobility/complexity, RMS, zero-crossing rate,
spectral entropy and peak frequency. Channel values are aggregated with
mean / max / std across the montage, which keeps the feature vector fixed
size while retaining focal-vs-diffuse information.
"""
from __future__ import annotations

import numpy as np

BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 70.0),
}
WINDOW_S = 2.0
STRIDE_S = 1.0


def band_power(psd: np.ndarray, freqs: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Integrate PSD over [lo, hi). psd shape (..., n_freqs)."""
    mask = (freqs >= lo) & (freqs < hi)
    if not mask.any():
        return np.zeros(psd.shape[:-1])
    df = freqs[1] - freqs[0] if len(freqs) > 1 else 1.0
    return psd[..., mask].sum(axis=-1) * df


def hjorth(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Hjorth mobility and complexity along the last axis."""
    dx = np.diff(x, axis=-1)
    ddx = np.diff(dx, axis=-1)
    var_x = np.var(x, axis=-1)
    var_dx = np.var(dx, axis=-1)
    var_ddx = np.var(ddx, axis=-1)
    eps = 1e-12
    mobility = np.sqrt(var_dx / (var_x + eps))
    complexity = np.sqrt(var_ddx / (var_dx + eps)) / (mobility + eps)
    return mobility, complexity


def line_length(x: np.ndarray) -> np.ndarray:
    """Mean absolute sample-to-sample difference along the last axis."""
    return np.mean(np.abs(np.diff(x, axis=-1)), axis=-1)


def spectral_entropy(psd: np.ndarray) -> np.ndarray:
    """Normalised Shannon entropy of the PSD along the last axis, in [0, 1]."""
    total = psd.sum(axis=-1, keepdims=True)
    p = psd / (total + 1e-12)
    ent = -np.sum(p * np.log(p + 1e-12), axis=-1)
    return ent / np.log(psd.shape[-1])


def channel_features(window: np.ndarray, fs: int) -> np.ndarray:
    """Features for one window. window: (n_channels, n_samples) -> (n_channels, n_feat)."""
    x = window - window.mean(axis=-1, keepdims=True)
    n = x.shape[-1]
    taper = np.hanning(n)
    spectrum = np.fft.rfft(x * taper, axis=-1)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    psd = (np.abs(spectrum) ** 2) / (fs * np.sum(taper ** 2))

    powers = {name: band_power(psd, freqs, lo, hi) for name, (lo, hi) in BANDS.items()}
    total = sum(powers.values()) + 1e-12
    mobility, complexity = hjorth(x)
    in_band = (freqs >= 0.5) & (freqs <= 70)
    peak_freq = freqs[in_band][np.argmax(psd[:, in_band], axis=-1)]

    cols = []
    for name in BANDS:                       # log absolute band power
        cols.append(np.log10(powers[name] + 1e-9))
    for name in BANDS:                       # relative band power
        cols.append(powers[name] / total)
    cols += [
        np.log10(total),
        np.log1p(line_length(x)),
        mobility,
        complexity,
        np.log1p(np.sqrt(np.mean(x ** 2, axis=-1))),          # log RMS
        np.mean(np.abs(np.diff(np.signbit(x).astype(float), axis=-1)), axis=-1),  # ZCR
        spectral_entropy(psd[:, in_band]),
        peak_freq / 70.0,
        np.log1p(np.max(np.abs(x), axis=-1)),                 # log peak amplitude
    ]
    return np.stack(cols, axis=-1)


_BASE_NAMES = (
    [f"log_power_{b}" for b in BANDS]
    + [f"rel_power_{b}" for b in BANDS]
    + ["log_total_power", "log_line_length", "hjorth_mobility", "hjorth_complexity",
       "log_rms", "zero_crossing_rate", "spectral_entropy", "peak_freq_norm",
       "log_peak_amp"]
)
FEATURE_NAMES = [f"{agg}_{name}" for agg in ("mean", "max", "std") for name in _BASE_NAMES]


def window_features(window: np.ndarray, fs: int) -> np.ndarray:
    """Aggregated fixed-size feature vector for one multi-channel window."""
    per_channel = channel_features(window, fs)
    return np.concatenate([
        per_channel.mean(axis=0),
        per_channel.max(axis=0),
        per_channel.std(axis=0),
    ])


def extract_windows(recording, window_s: float = WINDOW_S, stride_s: float = STRIDE_S):
    """Slide over a recording.

    Returns (X, y, starts_s): feature matrix, binary ictal label per window
    (1 if the window centre lies inside a seizure), window start times.
    """
    fs = recording.fs
    win = int(window_s * fs)
    stride = int(stride_s * fs)
    sig = recording.signal.astype(np.float64)
    starts = np.arange(0, sig.shape[1] - win + 1, stride)
    X = np.empty((len(starts), len(FEATURE_NAMES)), dtype=np.float64)
    y = np.zeros(len(starts), dtype=int)
    for i, s in enumerate(starts):
        X[i] = window_features(sig[:, s:s + win], fs)
        centre = (s + win / 2) / fs
        y[i] = int(any(sz.onset_s <= centre < sz.offset_s for sz in recording.seizures))
    return X, y, starts / fs


def extract_dataset(recordings):
    """Concatenate windows over recordings, keeping a recording index per row."""
    Xs, ys, starts_all, rec_idx = [], [], [], []
    for i, rec in enumerate(recordings):
        X, y, starts = extract_windows(rec)
        Xs.append(X); ys.append(y); starts_all.append(starts)
        rec_idx.append(np.full(len(y), i, dtype=int))
    return (np.vstack(Xs), np.concatenate(ys),
            np.concatenate(starts_all), np.concatenate(rec_idx))
