from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DEFAULT_VIBRATO_AMOUNT = 45.0


@dataclass
class VocalVibrationConfig:
    rate_hz: float = 5.4
    rate_jitter_fraction: float = 0.07
    extent_cents_at_full: float = 130.0
    onset_s: float = 0.26
    ramp_s: float = 0.34
    release_s: float = 0.10
    min_note_s: float = 0.22
    full_depth_note_s: float = 1.1
    drift_cents: float = 5.0
    drift_rate_hz: float = 0.33
    shimmer_fraction: float = 0.03
    frame_hop_s: float = 1024.0 / 44100.0
    silence_fraction: float = 0.04

    @classmethod
    def from_config(cls, cfg: dict | None = None) -> "VocalVibrationConfig":
        if cfg is None:
            try:
                from config.config_loader import get_config
                cfg = get_config()
            except Exception:
                cfg = {}
        raw = (cfg.get("synthesis", {}) or {}).get("vocal_vibration", {}) or {}
        out = cls()
        for name in out.__dataclass_fields__:
            if name in raw:
                try:
                    setattr(out, name, float(raw[name]))
                except (TypeError, ValueError):
                    pass
        return out

def _frame_rms(audio: np.ndarray, frame_len: int) -> np.ndarray:
    n = len(audio)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    n_frames = max(1, int(np.ceil(n / frame_len)))
    padded = np.zeros(n_frames * frame_len, dtype=np.float64)
    padded[:n] = audio
    frames = padded.reshape(n_frames, frame_len)
    return np.sqrt(np.mean(np.square(frames), axis=1))

def _one_pole(target: np.ndarray, tau_s: float, hop_s: float) -> np.ndarray:
    out = np.empty_like(target, dtype=np.float64)
    if target.size == 0:
        return out
    if tau_s <= 0:
        return target.astype(np.float64, copy=True)
    coeff = float(np.exp(-max(hop_s, 1e-6) / tau_s))
    level = float(target[0])
    for i in range(target.size):
        level = coeff * level + (1.0 - coeff) * float(target[i])
        out[i] = level
    return out

def _note_runs(voiced: np.ndarray, hop_s: float, min_note_s: float) -> np.ndarray:
    elapsed = np.zeros(voiced.shape, dtype=np.float64)
    run_start = None
    for i, on in enumerate(voiced):
        if on:
            if run_start is None:
                run_start = i
            elapsed[i] = (i - run_start + 1) * hop_s
        else:
            run_start = None
            elapsed[i] = 0.0
    starts = np.flatnonzero(voiced & (np.concatenate(([False], voiced[:-1])) == False))
    for s in starts:
        e = s
        while e + 1 < len(voiced) and voiced[e + 1]:
            e += 1
        if (e - s + 1) * hop_s < min_note_s:
            elapsed[s:e + 1] = 0.0
    return elapsed

def vibration_curve_cents(n_frames: int, cfg: VocalVibrationConfig,
                          voiced: np.ndarray, amount: float) -> np.ndarray:
    if n_frames <= 0 or amount <= 0:
        return np.zeros(max(0, n_frames), dtype=np.float64)

    amt = float(np.clip(amount, 0.0, 100.0)) / 100.0
    hop = cfg.frame_hop_s
    t = (np.arange(n_frames) + 0.5) * hop

    elapsed = _note_runs(voiced if voiced.size == n_frames else np.ones(n_frames, dtype=bool),
                         hop, cfg.min_note_s)

    length_factor = np.clip(elapsed / max(cfg.full_depth_note_s, 1e-6), 0.0, 1.0)
    depth = 0.5 * cfg.extent_cents_at_full * amt * length_factor

    onset_env = np.clip((elapsed - cfg.onset_s) / max(cfg.ramp_s, 1e-6), 0.0, 1.0)
    onset_env = _one_pole(onset_env, 0.05, hop)

    seed = int(abs(np.sum(np.abs(voiced.astype(np.float64))) * 1e3)) % (2 ** 31)
    rng = np.random.default_rng(seed)
    rate = cfg.rate_hz * (1.0 + cfg.rate_jitter_fraction * float(rng.uniform(-1.0, 1.0)))
    phase = float(rng.uniform(0.0, 2.0 * np.pi))

    drift_f = cfg.drift_rate_hz * (1.0 + 0.23 * float(rng.uniform(-1.0, 1.0)))
    drift = cfg.drift_cents * amt * np.sin(2.0 * np.pi * drift_f * t + phase * 0.5)

    swing = depth * onset_env * np.sin(2.0 * np.pi * rate * t + phase)
    return swing + drift

def apply_vocal_vibration(audio: np.ndarray, sample_rate: int,
                          amount: float = DEFAULT_VIBRATO_AMOUNT,
                          cfg: VocalVibrationConfig | None = None) -> np.ndarray:
    cfg = cfg or VocalVibrationConfig()
    data = np.asarray(audio, dtype=np.float32)
    if data.size == 0 or float(amount) <= 0.0:
        return data

    mono = data if data.ndim == 1 else data.mean(axis=-1)
    frame_len = max(64, int(round(cfg.frame_hop_s * sample_rate)))
    if len(mono) < frame_len * 2:
        return data

    rms = _frame_rms(mono, frame_len)
    peak = float(np.max(rms)) if rms.size else 0.0
    if peak <= 0.0:
        return data
    voiced = rms >= max(peak * cfg.silence_fraction, 1e-6)

    cents = vibration_curve_cents(rms.size, cfg, voiced, amount)
    if not np.any(cents != 0.0):
        return data

    hop_s = frame_len / float(sample_rate)
    frame_times = (np.arange(cents.size) + 0.5) * hop_s
    n = len(mono)
    sample_times = np.arange(n) / float(sample_rate)
    curve = np.interp(sample_times, frame_times, cents,
                      left=cents[0] if cents.size else 0.0,
                      right=cents[-1] if cents.size else 0.0)

    ratio = 2.0 ** (curve / 1200.0)
    pos = np.cumsum(ratio)
    pos -= pos[0]
    pos = np.clip(pos, 0.0, n - 1.0)

    idx = np.arange(n, dtype=np.float64)
    if data.ndim > 1:
        out = np.empty_like(data)
        for ch in range(data.shape[-1]):
            out[..., ch] = np.interp(pos, idx, data[..., ch].astype(np.float64))
    else:
        out = np.interp(pos, idx, data.astype(np.float64))

    full_scale_peak = 0.5 * cfg.extent_cents_at_full
    shimmer = 1.0 + cfg.shimmer_fraction * (curve / max(full_scale_peak, 1e-9))
    out = out * shimmer

    return out.astype(np.float32)
