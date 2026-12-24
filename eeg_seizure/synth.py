"""Synthetic multi-channel EEG generation.

Everything here is simulated. Background activity is a mixture of 1/f
(coloured) noise and patient-specific alpha/beta rhythms. Artefacts
(eye blinks, muscle bursts, electrode pops) are injected so that a naive
amplitude / band-power detector false-alarms. Ictal segments evolve:
frequency glides and amplitude ramps up then decays, with spatial spread
from a focal channel group to neighbours.

No real patient data is used anywhere in this project.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

FS = 256          # sampling rate (Hz)
N_CHANNELS = 8
CHANNEL_NAMES = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "O1", "O2"]


@dataclass
class Seizure:
    onset_s: float
    offset_s: float
    focal_channels: tuple[int, ...]
    start_freq_hz: float
    end_freq_hz: float
    peak_amp_uv: float


@dataclass
class Recording:
    patient_id: int
    signal: np.ndarray            # (n_channels, n_samples), microvolts, float32
    fs: int
    seizures: list[Seizure] = field(default_factory=list)

    @property
    def duration_s(self) -> float:
        return self.signal.shape[1] / self.fs


@dataclass
class PatientParams:
    alpha_freq: float
    alpha_amp: float
    beta_amp: float
    background_scale: float
    blink_rate_per_min: float
    muscle_rate_per_min: float


def _coloured_noise(rng: np.random.Generator, n: int, exponent: float = 1.0) -> np.ndarray:
    """1/f^exponent noise via frequency-domain shaping, unit variance."""
    freqs = np.fft.rfftfreq(n, d=1.0 / FS)
    freqs[0] = freqs[1]
    shape = 1.0 / freqs ** (exponent / 2.0)
    phases = rng.uniform(0, 2 * np.pi, size=len(freqs))
    spectrum = shape * np.exp(1j * phases)
    x = np.fft.irfft(spectrum, n=n)
    x -= x.mean()
    std = x.std()
    return x / std if std > 0 else x


def make_patient_params(rng: np.random.Generator) -> PatientParams:
    return PatientParams(
        alpha_freq=float(rng.uniform(8.5, 11.5)),
        alpha_amp=float(rng.uniform(6.0, 16.0)),
        beta_amp=float(rng.uniform(2.0, 6.0)),
        background_scale=float(rng.uniform(8.0, 18.0)),
        blink_rate_per_min=float(rng.uniform(6.0, 18.0)),
        muscle_rate_per_min=float(rng.uniform(1.0, 5.0)),
    )


def _background(rng, params: PatientParams, n: int) -> np.ndarray:
    t = np.arange(n) / FS
    sig = np.zeros((N_CHANNELS, n), dtype=np.float64)
    # Shared (volume-conducted) component + per-channel component.
    shared = _coloured_noise(rng, n, 1.2)
    for ch in range(N_CHANNELS):
        own = _coloured_noise(rng, n, 1.0)
        x = params.background_scale * (0.55 * shared + 0.85 * own)
        # Alpha rhythm: strongest occipitally (O1/O2), amplitude-modulated.
        alpha_weight = 1.0 if ch >= 6 else (0.45 if ch >= 4 else 0.2)
        envelope = 0.6 + 0.4 * np.sin(2 * np.pi * 0.07 * t + rng.uniform(0, 6.28))
        x += (params.alpha_amp * alpha_weight * envelope
              * np.sin(2 * np.pi * params.alpha_freq * t + rng.uniform(0, 6.28)))
        # Beta rhythm, frontal/central.
        beta_weight = 1.0 if ch < 4 else 0.4
        x += params.beta_amp * beta_weight * np.sin(
            2 * np.pi * rng.uniform(17, 24) * t + rng.uniform(0, 6.28))
        sig[ch] = x
    return sig


def _add_blinks(rng, sig: np.ndarray, params: PatientParams) -> int:
    """Eye blinks: large slow frontal deflections (classic false-alarm source)."""
    n = sig.shape[1]
    expected = params.blink_rate_per_min * (n / FS) / 60.0
    count = int(rng.poisson(expected))
    width = int(0.18 * FS)
    kernel_t = np.arange(-3 * width, 3 * width) / width
    kernel = np.exp(-0.5 * kernel_t ** 2)
    for _ in range(count):
        centre = int(rng.integers(3 * width, max(3 * width + 1, n - 3 * width)))
        amp = rng.uniform(60, 140) * rng.choice([-1, 1])
        for ch, w in enumerate([1.0, 1.0, 0.45, 0.45, 0.15, 0.15, 0.05, 0.05]):
            sig[ch, centre - 3 * width: centre + 3 * width] += amp * w * kernel
    return count


def _add_muscle(rng, sig: np.ndarray, params: PatientParams, rate_scale: float = 1.0) -> int:
    """Muscle bursts: short broadband high-frequency noise, temporal/frontal."""
    n = sig.shape[1]
    expected = params.muscle_rate_per_min * rate_scale * (n / FS) / 60.0
    count = int(rng.poisson(expected))
    for _ in range(count):
        dur = int(rng.uniform(0.4, 2.0) * FS)
        start = int(rng.integers(0, max(1, n - dur)))
        amp = rng.uniform(15, 45)
        for ch in range(N_CHANNELS):
            w = 1.0 if ch < 4 else 0.35
            sig[ch, start:start + dur] += amp * w * rng.standard_normal(dur)
    return count


def _add_pops(rng, sig: np.ndarray) -> int:
    """Electrode pops: single-channel step transients."""
    n = sig.shape[1]
    count = int(rng.poisson(2.0 * (n / FS) / 300.0))
    for _ in range(count):
        ch = int(rng.integers(0, N_CHANNELS))
        start = int(rng.integers(0, max(1, n - FS)))
        amp = rng.uniform(40, 100) * rng.choice([-1, 1])
        decay = np.exp(-np.arange(FS) / (0.25 * FS))
        sig[ch, start:start + FS] += amp * decay
    return count


def _add_seizure(rng, sig: np.ndarray, onset_s: float, duration_s: float) -> Seizure:
    """Ictal evolution: frequency glide + amplitude ramp + spatial spread."""
    n = sig.shape[1]
    start = int(onset_s * FS)
    length = int(duration_s * FS)
    length = min(length, n - start)
    t = np.arange(length) / FS
    frac = t / max(duration_s, 1e-9)

    focal_start = int(rng.integers(0, N_CHANNELS - 1))
    focal = (focal_start, focal_start + 1)
    start_freq = float(rng.uniform(9, 16))     # low-voltage fast onset
    end_freq = float(rng.uniform(2.5, 5.0))    # slowing rhythmic discharge
    peak_amp = float(rng.uniform(45, 110))

    freq = start_freq + (end_freq - start_freq) * frac
    phase = 2 * np.pi * np.cumsum(freq) / FS
    # Amplitude: slow build-up, plateau, decay. Onset itself is subtle.
    envelope = np.minimum(1.0, frac / 0.25) * np.minimum(1.0, (1 - frac) / 0.2 + 0.15)
    envelope = np.clip(envelope, 0, 1)
    # Rhythmic waveform with a harmonic (spike-and-wave-ish shape).
    wave = np.sin(phase) + 0.45 * np.sin(2 * phase + 0.6) + 0.18 * np.sin(3 * phase)
    wave = wave / 1.63

    for ch in range(N_CHANNELS):
        dist = min(abs(ch - f) for f in focal)
        # Spread: neighbours join later and weaker.
        delay_frac = 0.12 * dist
        local_env = np.clip((frac - delay_frac) / 0.25, 0, 1) * envelope
        weight = float(np.exp(-0.55 * dist))
        sig[ch, start:start + length] += peak_amp * weight * local_env * wave
    return Seizure(
        onset_s=onset_s,
        offset_s=onset_s + length / FS,
        focal_channels=focal,
        start_freq_hz=start_freq,
        end_freq_hz=end_freq,
        peak_amp_uv=peak_amp,
    )


def generate_recording(
    rng: np.random.Generator,
    patient_id: int,
    params: PatientParams,
    duration_s: float = 300.0,
    n_seizures: int | None = None,
    muscle_rate_scale: float = 1.0,
    extra_noise_uv: float = 0.0,
) -> Recording:
    n = int(duration_s * FS)
    sig = _background(rng, params, n)
    _add_blinks(rng, sig, params)
    _add_muscle(rng, sig, params, rate_scale=muscle_rate_scale)
    _add_pops(rng, sig)

    if n_seizures is None:
        n_seizures = int(rng.integers(1, 3))
    seizures: list[Seizure] = []
    cursor = 25.0
    for _ in range(n_seizures):
        dur = float(rng.uniform(25, 60))
        onset = float(rng.uniform(cursor, max(cursor + 1, duration_s - dur - 15)))
        seizures.append(_add_seizure(rng, sig, onset, dur))
        cursor = onset + dur + 40.0
        if cursor > duration_s - 45:
            break

    if extra_noise_uv > 0:
        sig = sig + extra_noise_uv * rng.standard_normal(sig.shape)
    return Recording(patient_id=patient_id, signal=sig.astype(np.float32),
                     fs=FS, seizures=seizures)


def generate_cohort(
    n_patients: int = 24,
    recordings_per_patient: int = 2,
    duration_s: float = 300.0,
    seed: int = 7,
    muscle_rate_scale: float = 1.0,
    extra_noise_uv: float = 0.0,
    patient_id_offset: int = 0,
) -> list[Recording]:
    """Generate a cohort; each patient keeps one parameter set across recordings."""
    rng = np.random.default_rng(seed)
    recordings: list[Recording] = []
    for p in range(n_patients):
        params = make_patient_params(rng)
        for _ in range(recordings_per_patient):
            recordings.append(generate_recording(
                rng, patient_id_offset + p, params, duration_s=duration_s,
                muscle_rate_scale=muscle_rate_scale, extra_noise_uv=extra_noise_uv))
    return recordings


def patient_split(n_patients: int, seed: int = 11) -> dict[str, list[int]]:
    """Patient-disjoint train/val/test split (no patient in two splits)."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_patients).tolist()
    n_test = max(2, n_patients // 6)
    n_val = max(2, n_patients // 6)
    return {
        "test": sorted(order[:n_test]),
        "val": sorted(order[n_test:n_test + n_val]),
        "train": sorted(order[n_test + n_val:]),
    }
