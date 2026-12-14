from __future__ import annotations

import functools
import math

import numpy as np


MEMBRANE_MODES = (
    1.0, 1.5934, 2.1355, 2.2954, 2.6531, 2.9173, 3.1555, 3.5001, 3.5989, 3.6520,
)

CONE_PARTIALS = (1.0, 1.94, 3.06, 4.31)

PERCUSSION_VOICES: dict[str, dict[int, str]] = {
    "hand": {45: "boom", 47: "tap"},
    "round_dance": {45: "boom", 47: "tap", 69: "rattle"},
    "grass_dance": {45: "boom", 47: "tap", 50: "tap", 54: "bells"},
    "jingle_dress": {45: "boom", 47: "tap", 69: "jingle", 54: "bells"},
    "light": {45: "boom", 69: "rattle"},
}

VOICE_GAIN = {"boom": 1.0, "tap": 0.62, "jingle": 1.10, "bells": 0.75, "rattle": 0.95}

DRUM_REGISTER = (55.0, 100.0)

SLAP_LEVEL = 0.38
STICK_LEVEL = 0.12


def percussion_voices(percussion: str) -> dict[int, str]:
    return PERCUSSION_VOICES.get((percussion or "").strip().lower(), {})

def drum_fundamental_hz(tonic: int | None) -> float:
    pitch_class = (int(tonic) % 12) if tonic is not None else 9
    candidates = []
    for midi in range(24, 60):
        if midi % 12 != pitch_class:
            continue
        frequency = 440.0 * 2.0 ** ((midi - 69) / 12.0)
        if DRUM_REGISTER[0] <= frequency <= DRUM_REGISTER[1]:
            candidates.append(frequency)
    if not candidates:
        return 72.0
    return float(min(candidates, key=lambda frequency: abs(frequency - 72.0)))

def _normalise(signal: np.ndarray, peak: float = 1.0) -> np.ndarray:
    signal = np.asarray(signal, dtype=np.float32)
    current = float(np.max(np.abs(signal))) if signal.size else 0.0
    if current > 1e-9:
        signal = signal * (peak / current)
    return signal

def _declick(signal: np.ndarray, sample_rate: int, seconds: float = 0.02) -> np.ndarray:
    n = min(len(signal), int(seconds * sample_rate))
    if n > 1:
        signal = signal.copy()
        ramp = np.linspace(1.0, 0.0, n, dtype=np.float32)
        if signal.ndim == 2:
            ramp = ramp[:, None]
        signal[-n:] *= ramp
    return signal

def _band(sample_rate: int, low: float, high: float, order: int = 2) -> np.ndarray:
    from scipy.signal import butter

    nyquist = 0.5 * sample_rate
    low = max(20.0, min(low, nyquist * 0.9))
    high = max(low * 1.05, min(high, nyquist * 0.95))
    return butter(order, [low, high], btype="band", fs=sample_rate, output="sos")

def _drum_take(sample_rate: int, fundamental: float, accent: bool,
               rng: np.random.Generator) -> np.ndarray:
    length = int((1.15 if accent else 0.65) * sample_rate)
    t = np.arange(length) / sample_rate
    base = fundamental * (1.0 if accent else 1.06)

    glide = 1.0 + (0.055 if accent else 0.040) * np.exp(-t * 38.0)
    phase = 2.0 * np.pi * np.cumsum(base * glide) / sample_rate

    tone = np.zeros(length, dtype=np.float64)
    for index, ratio in enumerate(MEMBRANE_MODES):
        frequency = base * ratio
        if frequency > sample_rate * 0.45:
            break
        bright = 1.0 + (0.0 if accent else 0.26 * index)
        amplitude = (0.86 if index == 0 else 0.58 / ratio ** 0.8) * bright
        amplitude *= float(rng.uniform(0.88, 1.12))
        decay = (1.4 if index == 0 else 6.0 + 3.4 * index)
        if not accent:
            decay *= 1.15
        tone += (amplitude * np.sin(phase * ratio + float(rng.uniform(0.0, 2.0 * np.pi)))
                 * np.exp(-t * decay))

    from scipy.signal import sosfilt

    body = rng.normal(0.0, 1.0, length)
    body = sosfilt(_band(sample_rate, base * 0.7, base * 3.4), body)
    body *= np.exp(-t * 24.0) * (0.14 if accent else 0.06)

    stick = rng.normal(0.0, 1.0, length)
    stick = sosfilt(_band(sample_rate, 1400.0, 9000.0, order=2), stick)
    stick *= np.exp(-t * 300.0) * (STICK_LEVEL if accent else 1.3 * STICK_LEVEL)

    slap = rng.normal(0.0, 1.0, length)
    slap = sosfilt(_band(sample_rate, 240.0, 1800.0), slap)
    slap *= np.exp(-t * (52.0 if accent else 70.0)) * (SLAP_LEVEL if accent else 1.5 * SLAP_LEVEL)

    signal = tone + body + stick + slap

    attack = max(1, int((0.008 if accent else 0.005) * sample_rate))
    signal *= np.exp(-t * (0.6 if accent else 1.4))
    signal[:attack] *= np.linspace(0.0, 1.0, attack)
    return _declick(_normalise(signal).astype(np.float64), sample_rate, 0.03)

def _cone_tone(sample_rate: int, frequency: float, rng: np.random.Generator,
               length: int) -> np.ndarray:
    t = np.arange(length) / sample_rate
    tone = np.zeros(length, dtype=np.float64)
    scale = (frequency / 4000.0) ** 0.35
    for index, ratio in enumerate(CONE_PARTIALS):
        partial = frequency * ratio * float(rng.uniform(0.985, 1.015))
        if partial > sample_rate * 0.45:
            continue
        decay = 22.0 * (1.0 + 0.85 * index) * scale * float(rng.uniform(0.7, 1.4))
        tone += (0.60 / (1.0 + 0.8 * index)) * np.sin(
            2.0 * np.pi * partial * t + float(rng.uniform(0.0, 2.0 * np.pi))
        ) * np.exp(-t * decay)
    return tone

def _jingle_cluster(sample_rate: int, rng: np.random.Generator, *,
                    cones: int, low_hz: float, high_hz: float,
                    spread: float) -> np.ndarray:
    length = int(0.55 * sample_rate)
    out = np.zeros(length, dtype=np.float64)
    for _ in range(cones):
        frequency = float(rng.uniform(low_hz, high_hz))
        onset = int(min(0.13, abs(float(rng.normal(0.0, spread)))) * sample_rate)
        if onset >= length - 32:
            continue
        out[onset:] += _cone_tone(sample_rate, frequency, rng, length - onset)

    from scipy.signal import sosfilt

    t = np.arange(length) / sample_rate
    knock = rng.normal(0.0, 1.0, length)
    knock = sosfilt(_band(sample_rate, 2600.0, 10500.0), knock)
    knock *= np.exp(-t * 16.0) * (1.0 - np.exp(-t * 400.0))
    out += 0.5 * knock

    out *= (1.0 - np.exp(-t * 700.0)) * (1.0 + 0.22 * np.exp(-t * 9.0))
    return _declick(_normalise(out), sample_rate, 0.06).astype(np.float64)

@functools.lru_cache(maxsize=16)
def _jingle_bank(sample_rate: int, cones: int, low_hz: float, high_hz: float,
                 spread_ms: float, seed: int) -> tuple:
    rng = np.random.default_rng(seed)
    return tuple(
        _jingle_cluster(sample_rate, rng, cones=cones, low_hz=low_hz,
                        high_hz=high_hz, spread=spread_ms / 1000.0)
        for _ in range(10)
    )

def _rattle_take(sample_rate: int, rng: np.random.Generator) -> np.ndarray:
    from scipy.signal import sosfilt

    length = int(0.16 * sample_rate)
    t = np.arange(length) / sample_rate
    signal = np.zeros(length, dtype=np.float64)
    for _ in range(30):
        onset = int(abs(float(rng.normal(0.0, 0.012))) * sample_rate)
        if onset >= length - 64:
            continue
        n = length - onset
        tt = t[:n]
        grain = rng.normal(0.0, 1.0, n)
        grain = sosfilt(_band(sample_rate, 1800.0, 9000.0), grain)
        grain *= np.exp(-tt * 190.0) * (1.0 - np.exp(-tt * 2600.0))
        signal[onset:] += grain * float(rng.uniform(0.3, 1.0))
    body = rng.normal(0.0, 1.0, length)
    body = sosfilt(_band(sample_rate, 900.0, 5200.0), body)
    body *= np.exp(-t * 55.0) * 0.35
    signal = 0.75 * signal + body
    signal *= 1.0 - np.exp(-t * 1200.0)
    return _declick(_normalise(signal), sample_rate, 0.02).astype(np.float64)

@functools.lru_cache(maxsize=16)
def _rattle_bank(sample_rate: int, seed: int) -> tuple:
    rng = np.random.default_rng(seed)
    return tuple(_rattle_take(sample_rate, rng) for _ in range(10))

@functools.lru_cache(maxsize=32)
def _drum_bank(sample_rate: int, voice: str, fundamental: float, seed: int) -> tuple:
    rng = np.random.default_rng(seed)
    accent = voice == "boom"
    return tuple(
        _drum_take(sample_rate, fundamental, accent, rng) for _ in range(6)
    )

def percussion_hit(voice: str, velocity: int, sample_rate: int, *,
                   fundamental: float = 72.0, index: int = 0) -> np.ndarray:
    level = (max(1, min(127, int(velocity))) / 127.0) ** 1.35
    if voice in ("boom", "tap"):
        bank = _drum_bank(int(sample_rate), voice, round(float(fundamental), 1), 4831)
    elif voice == "rattle":
        bank = _rattle_bank(int(sample_rate), 3617)
    elif voice == "bells":
        bank = _jingle_bank(int(sample_rate), 26, 3000.0, 8600.0, 18.0, 977)
    else:
        bank = _jingle_bank(int(sample_rate), 54, 2400.0, 7800.0, 30.0, 431)
    take = bank[index % len(bank)]
    return (take * level * VOICE_GAIN.get(voice, 0.5)).astype(np.float32)

def render_percussion(
    arrangement,
    *,
    sample_rate: int = 44100,
    seed: int = 0,
) -> np.ndarray | None:
    voices = percussion_voices(getattr(arrangement.style, "percussion", ""))
    if not voices:
        return None
    notes = arrangement.notes_for("drums")
    if not notes:
        return None

    tonic = None
    try:
        tonic = arrangement.harmony.key.tonic
    except Exception:  # noqa: BLE001
        tonic = None
    fundamental = drum_fundamental_hz(tonic)

    spb = arrangement.seconds_per_beat
    total = max(1, int((arrangement.duration_beats + 4.0) * spb * sample_rate) + sample_rate // 2)
    buffer = np.zeros((total, 2), dtype=np.float32)
    rng = np.random.default_rng(seed + 97)

    for number, note in enumerate(notes):
        voice = voices.get(int(note.pitch))
        if voice is None:
            continue
        start = int(max(0.0, note.start) * spb * sample_rate)
        if start >= total:
            continue
        signal = percussion_hit(
            voice, note.velocity, sample_rate,
            fundamental=fundamental, index=number,
        )
        end = min(total, start + len(signal))
        if end <= start:
            continue
        signal = signal[: end - start]

        if voice in ("jingle", "bells"):
            pan = 0.30 if number % 2 == 0 else -0.30
            pan += float(rng.uniform(-0.12, 0.12))
            delay = int((0.003 + 0.003 * float(rng.random())) * sample_rate)
            left = math.sqrt(max(0.0, 0.5 * (1.0 - pan)))
            right = math.sqrt(max(0.0, 0.5 * (1.0 + pan)))
            buffer[start:end, 0] += signal * left
            right_end = min(total, start + delay + len(signal))
            buffer[start + delay:right_end, 1] += signal[: right_end - start - delay] * right
        else:
            buffer[start:end, 0] += signal * 0.707
            buffer[start:end, 1] += signal * float(rng.uniform(0.70, 0.73))

    peak = float(np.max(np.abs(buffer))) if buffer.size else 0.0
    if peak > 1e-9:
        buffer *= (0.55 / peak)
    return _declick(buffer, sample_rate, 0.05)
