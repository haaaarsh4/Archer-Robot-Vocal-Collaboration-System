from __future__ import annotations

import numpy as np
from scipy import signal

_PRESENCE_BAND_HZ = (2000.0, 5000.0)
_REFERENCE_BAND_HZ = (300.0, 1500.0)
_SHELF_HZ = 2200.0
_SHELF_Q = 0.707


def _as_mono_float(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    return x

def _band_power(power: np.ndarray, freqs: np.ndarray, band: tuple[float, float]) -> float:
    lo, hi = band
    mask = (freqs >= lo) & (freqs < hi)
    if not np.any(mask):
        return 0.0
    return float(np.sum(power[mask]))

def presence_ratio(x: np.ndarray, sr: int) -> float:
    x = _as_mono_float(x)
    if len(x) < 256 or sr <= 0:
        return 0.0
    nperseg = int(min(2048, len(x)))
    noverlap = int(nperseg * 3 // 4)
    try:
        freqs, _t, z = signal.stft(x, fs=sr, nperseg=nperseg, noverlap=noverlap,
                                   boundary=None, padded=False)
    except Exception:
        return 0.0
    power = np.abs(z) ** 2
    if power.size == 0:
        return 0.0
    frame_energy = power.sum(axis=0)
    peak = float(frame_energy.max()) if frame_energy.size else 0.0
    if peak <= 0.0:
        return 0.0
    keep = frame_energy >= peak * 10 ** (-45 / 10.0)
    if not np.any(keep):
        keep = np.ones_like(frame_energy, dtype=bool)
    mean_power = power[:, keep].mean(axis=1)
    body = _band_power(mean_power, freqs, _REFERENCE_BAND_HZ)
    presence = _band_power(mean_power, freqs, _PRESENCE_BAND_HZ)
    if body <= 1e-30:
        return 0.0
    return presence / body

def _high_shelf_sos(sr: int, gain_db: float, f0: float = _SHELF_HZ,
                    q: float = _SHELF_Q) -> np.ndarray:
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * f0 / sr
    cos_w0 = np.cos(w0)
    sin_w0 = np.sin(w0)
    alpha = sin_w0 / (2.0 * q)
    sqrt_a = np.sqrt(a)

    b0 = a * ((a + 1.0) + (a - 1.0) * cos_w0 + 2.0 * sqrt_a * alpha)
    b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0)
    b2 = a * ((a + 1.0) + (a - 1.0) * cos_w0 - 2.0 * sqrt_a * alpha)
    a0 = (a + 1.0) - (a - 1.0) * cos_w0 + 2.0 * sqrt_a * alpha
    a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cos_w0)
    a2 = (a + 1.0) - (a - 1.0) * cos_w0 - 2.0 * sqrt_a * alpha
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]])

def limit_peak(x: np.ndarray, ceiling: float = 0.99) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.size == 0:
        return x
    peak = float(np.max(np.abs(x)))
    if peak > ceiling > 0.0:
        x = x * (ceiling / peak)
    return x.astype(np.float32)

def apply_voice_clarity(out: np.ndarray, out_sr: int, reference: np.ndarray | None = None,
                        reference_sr: int | None = None, presence_match: bool = True,
                        max_lift_db: float = 3.0, ceiling: float = 0.99) -> np.ndarray:
    out = _as_mono_float(out)
    if out.size == 0:
        return np.asarray(out, dtype=np.float32)

    if presence_match and reference is not None and len(np.asarray(reference)) >= 256:
        ref_sr = int(reference_sr or out_sr)
        ref_ratio = presence_ratio(reference, ref_sr)
        out_ratio = presence_ratio(out, out_sr)
        if ref_ratio > 1e-9:
            if out_ratio > 1e-9:
                needed_db = 10.0 * np.log10(ref_ratio / out_ratio)
            else:
                needed_db = max(0.0, float(max_lift_db))
            gain_db = float(np.clip(needed_db, 0.0, max(0.0, float(max_lift_db))))
            if gain_db >= 0.1:
                sos = _high_shelf_sos(out_sr, gain_db)
                before_rms = float(np.sqrt(np.mean(out ** 2)))
                try:
                    if out.size > 3 * (len(sos[0]) - 1):
                        filtered = signal.sosfiltfilt(sos, out)
                    else:
                        filtered = signal.sosfilt(sos, out)
                    if np.all(np.isfinite(filtered)):
                        after_rms = float(np.sqrt(np.mean(filtered ** 2)))
                        if before_rms > 1e-12 and after_rms > 1e-12:
                            filtered *= before_rms / after_rms
                        out = filtered
                except Exception:
                    pass

    return limit_peak(out, ceiling=ceiling)
