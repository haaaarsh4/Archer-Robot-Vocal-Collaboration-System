from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from typing import Optional

import numpy as np

try:
    from scipy import signal as _signal
    from scipy import ndimage as _ndimage
except Exception:  # pragma: no cover
    _signal = None
    _ndimage = None

_COMB_PEAK = 20.0
_MATCH_COVERAGE = 0.5
_COMB_LOG = math.log10(_COMB_PEAK)

_HELD_TOLERANCE = 0.03


@dataclass
class HumConfig:
    pitch_method: str = "pyin"
    frame_size: int = 2048
    pyin_frame_size: int = 4096
    hop_size: int = 256
    analysis_sr: int = 16000
    min_hz: float = 50.0
    max_hz: float = 1100.0
    edge_floor_ratio: float = 1.03
    conf_floor: float = 0.35
    median_s: float = 0.075
    note_window_s: float = 0.24
    register_window_s: float = 1.2
    register_hold_s: float = 1.6
    register_leap_semitones: float = 10.0
    register_seed_min_ratio: float = 1.25
    min_note_s: float = 0.05
    max_gap_s: float = 0.07
    hold_through_s: float = 0.30
    hold_through_level: float = 0.35
    transition_hold_s: float = 0.16
    suppress_percussion: bool = True
    percussion_hpss_margin: float = 1.6

    f1_hz: float = 260.0
    f2_hz: float = 900.0
    f3_hz: float = 2250.0
    f4_hz: float = 3200.0
    b1_hz: float = 60.0
    b2_hz: float = 1100.0
    b3_hz: float = 140.0
    b4_hz: float = 200.0
    nasal_zero_hz: float = 700.0
    nasal_zero_depth_db: float = -26.0
    nasal_zero_q: float = 1.3
    formant_tracking: float = 0.16
    formant_jitter: float = 0.035
    body_hz: float = 250.0
    body_gain_db: float = 3.0

    tilt_hz: float = 500.0
    tilt_db_per_oct: float = -15.0
    lowpass_hz: float = 1800.0
    lowpass_order: int = 4
    hf_shelf_hz: float = 4000.0
    hf_shelf_db: float = -18.0

    open_quotient: float = 0.48
    breath_db: float = -34.0
    breath_cap_db: float = -32.0
    breath_hp_hz: float = 250.0
    breath_lp_hz: float = 1200.0
    jitter: float = 0.0035
    shimmer_db: float = 0.18
    source_harmonics: int = 0

    vibrato_rate_hz: float = 5.4
    vibrato_depth_cents: float = 14.0
    vibrato_onset_s: float = 0.35
    vibrato_ramp_s: float = 0.5
    drift_rate_hz: float = 0.6
    drift_depth_cents: float = 5.0
    glide_s: float = 0.07
    attack_s: float = 0.05
    release_s: float = 0.14

    target_rms: float = 0.10
    peak_ceiling: float = 0.95
    gate_floor_db: float = -46.0
    edge_fade_s: float = 0.01

    min_voiced_share: float = 0.15
    min_voiced_s: float = 0.6

    voice_gate: bool = True
    voice_band_lo_hz: float = 300.0
    voice_band_hi_hz: float = 1500.0
    voice_ref_lo_hz: float = 60.0
    voice_ref_hi_hz: float = 300.0
    voice_ratio_min: float = 0.20
    voice_window_s: float = 0.093

    @classmethod
    def from_config(cls, cfg: Optional[dict] = None) -> "HumConfig":
        try:
            if cfg is None:
                from config.config_loader import get_config
                cfg = get_config()
        except Exception:
            cfg = {}
        synth = (cfg or {}).get("synthesis", {}) or {}
        raw = synth.get("humming", {}) or {}
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        kwargs = {k: v for k, v in raw.items() if k in known}
        out = cls(**kwargs)
        if "vibrato_rate_hz" not in raw and "vibrato_rate_hz" in synth:
            out.vibrato_rate_hz = float(synth["vibrato_rate_hz"])
        if "vibrato_depth_cents" not in raw and "vibrato_depth_cents" in synth:
            out.vibrato_depth_cents = float(synth["vibrato_depth_cents"])
        if "breath_db" not in raw and "breathiness" in synth:
            b = float(synth["breathiness"])
            if b > 0:
                mapped = float(20.0 * math.log10(max(1e-4, b) * 2.2))
                out.breath_db = min(mapped, float(out.breath_cap_db))
        return out

@dataclass
class Melody:
    hop_s: float
    f0_hz: np.ndarray
    voiced: np.ndarray
    rms: np.ndarray
    frame_size: int

def _local_register(f0: np.ndarray, voiced: np.ndarray, win_frames: int) -> np.ndarray:
    out = np.full(f0.size, np.nan, dtype=np.float64)
    logf = np.where(voiced & (f0 > 0), np.log2(np.maximum(f0, 1e-6)), np.nan)
    idx = np.where(~np.isnan(logf))[0]
    if idx.size == 0:
        return out
    pad = max(1, int(win_frames) // 2)
    for i in idx:
        lo, hi = max(0, i - pad), min(f0.size, i + pad + 1)
        window = logf[lo:hi]
        window = window[~np.isnan(window)]
        if window.size:
            out[i] = float(np.median(window))
    return out

def _repair_octaves(f0: np.ndarray, voiced: np.ndarray, cfg: "HumConfig",
                    hop_s: float) -> tuple[np.ndarray, np.ndarray]:
    out = f0.astype(np.float64).copy()
    if not np.any(voiced):
        return out, voiced
    ref = _local_register(f0, voiced, int(round(cfg.register_window_s / max(hop_s, 1e-6))))
    global_ref = float(np.median(ref[~np.isnan(ref)])) if np.any(~np.isnan(ref)) else np.nan
    keep = voiced.copy()
    for i in np.where(voiced)[0]:
        target = ref[i]
        if not np.isfinite(target):
            target = global_ref
        if not np.isfinite(target) or out[i] <= 0:
            continue
        k = int(round(math.log2(out[i]) - target))
        candidate = out[i] / (2.0 ** k)
        if cfg.min_hz <= candidate <= cfg.max_hz:
            out[i] = candidate
        elif cfg.min_hz <= target <= cfg.max_hz:
            out[i] = float(2.0 ** target)
        else:
            keep[i] = False
            out[i] = 0.0
    return out, keep

def _tidy_voicing(f0: np.ndarray, voiced: np.ndarray, cfg: "HumConfig",
                  hop_s: float, rms: Optional[np.ndarray] = None) -> tuple[np.ndarray, np.ndarray]:
    out = f0.astype(np.float64).copy()
    keep = voiced.copy()
    if out.size == 0:
        return out, keep
    hop_s = max(hop_s, 1e-6)
    min_note = max(1, int(round(cfg.min_note_s / hop_s)))
    max_gap = max(1, int(round(cfg.max_gap_s / hop_s)))
    i = 0
    while i < keep.size:
        if keep[i]:
            j = i
            while j < keep.size and keep[j]:
                j += 1
            if j - i < min_note and not (i == 0 and j == keep.size):
                keep[i:j] = False
                out[i:j] = 0.0
            i = j
        else:
            i += 1
    i = 0
    while i < keep.size:
        if not keep[i]:
            j = i
            while j < keep.size and not keep[j]:
                j += 1
            left, right = i - 1, j
            bridge = (j - i) <= max_gap
            if not bridge and left >= 0 and right < keep.size \
                    and keep[left] and keep[right] \
                    and (j - i) * hop_s <= cfg.transition_hold_s:
                bridge = True
            if not bridge and rms is not None and cfg.hold_through_s > 0:
                look = max(1, int(round(1.5 / hop_s)))
                w0, w1 = max(0, i - look), min(keep.size, j + look)
                near = rms[w0:w1][keep[w0:w1]]
                ref = float(np.median(near)) if near.size >= 4 else 0.0
                gap = float(np.median(rms[i:j])) if j > i else 0.0
                if ref > 1e-6 and (j - i) * hop_s <= cfg.hold_through_s \
                        and gap >= cfg.hold_through_level * ref:
                    bridge = True
            if bridge and left >= 0 and right < keep.size and keep[left] and keep[right]:
                a, b = out[left], out[right]
                if a > 0 and b > 0:
                    for k in range(i, j):
                        t = (k - left) / float(j - left)
                        out[k] = float(a * (b / a) ** t)
                        keep[k] = True
            i = j
        else:
            i += 1
    return out, keep

def _note_curve(f0: np.ndarray, voiced: np.ndarray, hop_s: float,
                win_s: float) -> np.ndarray:
    win = int(round(win_s / max(hop_s, 1e-6)))
    if win < 3 or f0.size == 0:
        return f0.astype(np.float64).copy()
    pad = win // 2
    logf = np.where(voiced & (f0 > 0), np.log2(np.maximum(f0, 1e-6)), np.nan)
    out = np.array(f0, dtype=np.float64, copy=True)
    for i in np.where(voiced & (f0 > 0))[0]:
        lo, hi = max(0, i - pad), min(f0.size, i + pad + 1)
        window = logf[lo:hi]
        window = window[~np.isnan(window)]
        if window.size:
            out[i] = float(np.exp2(np.median(window)))
    return out

def _drop_floor_frames(f0: np.ndarray, voiced: np.ndarray, cfg: "HumConfig") -> tuple[np.ndarray, np.ndarray]:
    out = f0.astype(np.float64).copy()
    keep = voiced.copy()
    if out.size == 0 or not np.any(keep):
        return out, keep
    floor = float(cfg.min_hz) * max(1.0, float(cfg.edge_floor_ratio))
    on_floor = keep & (out > 0) & (out <= floor)
    if np.any(on_floor):
        keep[on_floor] = False
        out[on_floor] = 0.0
    return out, keep

def _settle_register(f0: np.ndarray, voiced: np.ndarray, cfg: "HumConfig",
                     hop_s: float) -> tuple[np.ndarray, np.ndarray]:
    out = f0.astype(np.float64).copy()
    keep = voiced.copy()
    if out.size == 0:
        return out, keep
    hop_s = max(hop_s, 1e-6)
    floor = float(cfg.min_hz) * max(1.0, float(cfg.edge_floor_ratio))
    lo = math.log2(max(floor, 1e-6))
    hi = math.log2(max(float(cfg.max_hz), floor * 1.01))
    logf = np.full(out.size, np.nan, dtype=np.float64)
    for i in np.where(keep & (out > 0))[0]:
        v = math.log2(out[i])
        if v <= lo or v > hi:
            keep[i] = False
            out[i] = 0.0
        else:
            logf[i] = v
    idx = np.where(keep)[0]
    if idx.size == 0:
        return out, keep

    pool = logf[idx]
    vote_from = math.log2(max(float(cfg.min_hz) * float(cfg.register_seed_min_ratio), 1e-6))
    voters = pool[pool >= vote_from]
    if voters.size == 0:
        voters = pool
    bins = np.round(voters * 12.0)
    values, counts = np.unique(bins, return_counts=True)
    centre = float(values[int(np.argmax(counts))])
    seed = float(np.median(voters[np.abs(bins - centre) < 0.5]))

    reach = float(cfg.register_leap_semitones) / 12.0
    alpha = math.exp(-hop_s / max(float(cfg.register_hold_s), 1e-6))
    ref = seed
    for i in idx:
        v = logf[i]
        best, best_cost = v, abs(v - ref)
        for k in (1, 2, 3):
            for cand in (v - k, v + k):
                if cand < lo or cand > hi:
                    continue
                cost = abs(cand - ref)
                if cost < best_cost:
                    best, best_cost = cand, cost
        if best_cost > reach:
            keep[i] = False
            out[i] = 0.0
            continue
        out[i] = float(2.0 ** best)
        ref = alpha * ref + (1.0 - alpha) * best
    return out, keep

def _finish_melody(mel: "Melody", full_audio: np.ndarray, sample_rate: int,
                   cfg: "HumConfig") -> "Melody":
    f0, voiced = _settle_register(mel.f0_hz, mel.voiced, cfg, mel.hop_s)
    mel = Melody(hop_s=mel.hop_s, f0_hz=f0, voiced=voiced, rms=mel.rms,
                 frame_size=mel.frame_size)
    return _voice_gated(full_audio, sample_rate, mel, cfg)

def _median_smooth(f0: np.ndarray, voiced: np.ndarray, win_frames: int) -> np.ndarray:
    win_frames = max(1, int(win_frames) | 1)
    if win_frames <= 1:
        return f0
    out = f0.astype(np.float64).copy()
    pad = win_frames // 2
    idx = np.where(voiced)[0]
    if idx.size == 0:
        return out
    padded = np.pad(f0, (pad, pad), mode="edge")
    for i in idx:
        window = padded[i:i + win_frames]
        window = window[window > 0]
        if window.size:
            out[i] = float(np.median(window))
    return out

def _harmonic_part(audio: np.ndarray, sample_rate: int, cfg: HumConfig) -> Optional[np.ndarray]:
    try:
        import librosa
    except Exception:
        return None
    try:
        harmonic, _percussive = librosa.effects.hpss(audio, margin=float(cfg.percussion_hpss_margin))
    except Exception as e:
        print(f"[hum] harmonic/percussive split skipped ({e}), tracking the mix as it is")
        return None
    return np.ascontiguousarray(harmonic, dtype=np.float32)

def _frame_rms(audio: np.ndarray, frame: int, hop: int, frames: int) -> np.ndarray:
    padded = np.pad(audio, (0, max(0, frames * hop + frame - audio.size)))
    out = np.empty(frames, dtype=np.float64)
    for i in range(frames):
        seg = padded[i * hop:i * hop + frame]
        out[i] = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2))) if seg.size else 0.0
    return out

def _pyin_melody(audio: np.ndarray, sample_rate: int, cfg: HumConfig) -> Optional[Melody]:
    try:
        import librosa
    except Exception:
        return None
    work = np.ascontiguousarray(np.asarray(audio, dtype=np.float32).reshape(-1))
    analysis_sr = int(cfg.analysis_sr) if cfg.analysis_sr else sample_rate
    analysis_sr = max(4000, min(analysis_sr, sample_rate))
    scale = analysis_sr / float(sample_rate)
    hop = max(1, int(round(cfg.hop_size * scale)))
    frame_length = max(1024, int(round(cfg.pyin_frame_size * scale)))
    if analysis_sr != sample_rate:
        try:
            work = np.ascontiguousarray(librosa.resample(work, orig_sr=sample_rate,
                                                         target_sr=analysis_sr), dtype=np.float32)
        except Exception as e:  # pragma: no cover
            print(f"[hum] resample for analysis failed ({e}), tracking at the audio rate")
            analysis_sr, hop, frame_length = sample_rate, int(cfg.hop_size), int(cfg.pyin_frame_size)
    hop_s = hop / float(analysis_sr)
    fmin = max(32.0, float(cfg.min_hz))
    try:
        f0, voiced_flag, _prob = librosa.pyin(
            work, fmin=fmin, fmax=float(min(cfg.max_hz, 1100.0)),
            sr=analysis_sr, frame_length=frame_length, hop_length=hop,
            center=True, fill_na=0.0,
        )
    except Exception as e:
        print(f"[hum] pyin failed ({e})")
        return None
    f0 = np.nan_to_num(np.asarray(f0, dtype=np.float64), nan=0.0)
    voiced = np.asarray(voiced_flag, dtype=bool) if voiced_flag is not None else (f0 > 0)
    voiced = voiced & (f0 >= cfg.min_hz) & (f0 <= cfg.max_hz)
    f0 = np.where(voiced, f0, 0.0)
    frames = f0.size
    rms = _frame_rms(audio, int(cfg.frame_size), max(1, int(round(hop_s * sample_rate))), frames)
    f0, voiced = _drop_floor_frames(f0, voiced, cfg)
    f0, voiced = _repair_octaves(f0, voiced, cfg, hop_s)
    f0, voiced = _tidy_voicing(f0, voiced, cfg, hop_s, rms=rms)
    f0 = _median_smooth(f0, voiced, int(round(cfg.median_s / hop_s)))
    f0 = _note_curve(f0, voiced, hop_s, cfg.note_window_s)
    return Melody(hop_s=hop_s, f0_hz=f0, voiced=voiced, rms=rms, frame_size=frame_length)

def track_melody(audio: np.ndarray, sample_rate: int, cfg: Optional[HumConfig] = None,
                 detector=None) -> Melody:
    cfg = cfg or HumConfig.from_config()
    audio = np.ascontiguousarray(np.asarray(audio, dtype=np.float32).reshape(-1))
    if audio.size == 0:
        return Melody(cfg.hop_size / sample_rate, np.zeros(0), np.zeros(0, bool), np.zeros(0), cfg.frame_size)
    full_audio = audio

    if cfg.suppress_percussion:
        harmonic = _harmonic_part(audio, sample_rate, cfg)
        if harmonic is not None and harmonic.size == audio.size:
            audio_tracked = harmonic
        else:
            audio_tracked = audio
    else:
        audio_tracked = audio

    if detector is None and str(cfg.pitch_method).lower() == "pyin":
        mel = _pyin_melody(audio_tracked, sample_rate, cfg)
        if mel is not None:
            return _finish_melody(mel, full_audio, sample_rate, cfg)
        print("[hum] pyin unavailable, falling back to the project's own pitch detector")
    audio = audio_tracked
    frame_size = int(cfg.frame_size)
    hop = int(cfg.hop_size)
    if audio.size < frame_size:
        audio = np.pad(audio, (0, frame_size - audio.size))

    own_detector = detector is None
    if own_detector:
        from analysis.pitch_detector import PitchDetector
        detector = PitchDetector()
        try:
            detector.set_method(cfg.pitch_method)
        except Exception:
            detector.set_method("yin")
    method = str(getattr(detector, "method", cfg.pitch_method)).lower()

    padded = np.pad(audio, (0, hop))
    n_frames = 1 + (padded.size - hop - 1) // hop
    f0 = np.zeros(n_frames, dtype=np.float64)
    voiced = np.zeros(n_frames, dtype=bool)
    rms = np.zeros(n_frames, dtype=np.float64)

    for i in range(n_frames):
        start = i * hop
        frame = padded[start:start + hop]
        rms[i] = float(np.sqrt(np.mean(frame.astype(np.float64) ** 2)))
        try:
            hz, conf = detector.detect(frame)
        except Exception:
            hz, conf = None, 0.0
        if hz and cfg.min_hz <= float(hz) <= cfg.max_hz and float(conf) >= cfg.conf_floor:
            f0[i] = float(hz)
            voiced[i] = True

    hop_s = hop / sample_rate
    f0, voiced = _drop_floor_frames(f0, voiced, cfg)
    f0, voiced = _repair_octaves(f0, voiced, cfg, hop_s)
    f0, voiced = _tidy_voicing(f0, voiced, cfg, hop_s, rms=rms)
    f0 = _median_smooth(f0, voiced, int(round(cfg.median_s / hop_s)))
    f0 = _note_curve(f0, voiced, hop_s, cfg.note_window_s)
    return _finish_melody(Melody(hop_s=hop_s, f0_hz=f0, voiced=voiced, rms=rms,
                                frame_size=frame_size), full_audio, sample_rate, cfg)

def _declick(x: np.ndarray) -> np.ndarray:
    y = np.asarray(x, dtype=np.float32).reshape(-1)
    if y.size < 32:
        return y
    d = np.diff(y)
    win = max(16, int(0.02 * 44100))
    for start in range(win, d.size - win, win // 2):
        local = float(np.percentile(np.abs(d[start - win:start + win]), 99.5))
        seg = np.abs(d[start:start + win // 2])
        if seg.size == 0:
            continue
        k = int(np.argmax(seg))
        step = float(seg[k])
        if step < 0.05 or step < 4.0 * local:
            continue
        i = start + k
        lo = max(1, i - 1)
        hi = min(y.size - 2, i + 2)
        if hi > lo:
            y[lo:hi + 1] = np.linspace(y[lo - 1], y[hi + 1], hi - lo + 1)
    return y

def _require_scipy():
    if _signal is None:  # pragma: no cover
        raise RuntimeError("scipy is required for the hum voice")
    return _signal

def _resonator(f_hz: float, bw_hz: float, sr: int) -> np.ndarray:
    r = math.exp(-math.pi * bw_hz / sr)
    theta = 2.0 * math.pi * f_hz / sr
    return np.array([1.0, 0.0, 0.0,
                     -2.0 * r * math.cos(theta), r * r], dtype=np.float64)

def _antiresonance(f_hz: float, q: float, depth_db: float, sr: int) -> np.ndarray:
    w0 = 2.0 * math.pi * f_hz / sr
    alpha = math.sin(w0) / (2.0 * max(q, 0.05))
    depth = 10.0 ** (abs(depth_db) / 20.0)
    b0 = 1.0 + depth * alpha
    b1 = -2.0 * math.cos(w0)
    b2 = 1.0 - depth * alpha
    a0 = 1.0 + alpha
    a1 = -2.0 * math.cos(w0)
    a2 = 1.0 - alpha
    return np.array([b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0], dtype=np.float64)

def _peaking(f_hz: float, gain_db: float, q: float, sr: int) -> np.ndarray:
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * f_hz / sr
    cos_w, sin_w = math.cos(w0), math.sin(w0)
    alpha = sin_w / (2.0 * max(q, 0.05))
    b0 = 1.0 + alpha * A
    b1 = -2.0 * cos_w
    b2 = 1.0 - alpha * A
    a0 = 1.0 + alpha / A
    a1 = -2.0 * cos_w
    a2 = 1.0 - alpha / A
    return np.array([b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0], dtype=np.float64)

def _shelf(f_hz: float, gain_db: float, sr: int, q: float = 0.7, high: bool = True) -> np.ndarray:
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * f_hz / sr
    cos_w, sin_w = math.cos(w0), math.sin(w0)
    alpha = sin_w / (2.0 * max(q, 0.05))
    two_sqrt_A_alpha = 2.0 * math.sqrt(A) * alpha
    if high:
        b0 = A * ((A + 1) + (A - 1) * cos_w + two_sqrt_A_alpha)
        b1 = -2 * A * ((A - 1) + (A + 1) * cos_w)
        b2 = A * ((A + 1) + (A - 1) * cos_w - two_sqrt_A_alpha)
        a0 = (A + 1) - (A - 1) * cos_w + two_sqrt_A_alpha
        a1 = 2 * ((A - 1) - (A + 1) * cos_w)
        a2 = (A + 1) - (A - 1) * cos_w - two_sqrt_A_alpha
    else:
        b0 = A * ((A + 1) - (A - 1) * cos_w + two_sqrt_A_alpha)
        b1 = 2 * A * ((A - 1) - (A + 1) * cos_w)
        b2 = A * ((A + 1) - (A - 1) * cos_w - two_sqrt_A_alpha)
        a0 = (A + 1) + (A - 1) * cos_w + two_sqrt_A_alpha
        a1 = -2 * ((A - 1) + (A + 1) * cos_w)
        a2 = (A + 1) + (A - 1) * cos_w - two_sqrt_A_alpha
    return np.array([b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0], dtype=np.float64)

def _apply_sos(x: np.ndarray, coeffs: np.ndarray, state: Optional[dict] = None,
               key: Optional[str] = None) -> np.ndarray:
    s = _require_scipy()
    b = coeffs[:3]
    a = np.concatenate([[1.0], coeffs[3:]])
    if state is None or key is None:
        return s.lfilter(b, a, x).astype(np.float32)
    zi = state.get(key)
    if zi is None:
        zi = np.zeros(max(len(a), len(b)) - 1, dtype=np.asarray(x).dtype)
    res = s.lfilter(b, a, x, zi=zi)
    out, zf = res if isinstance(res, tuple) else (res, None)
    if zf is not None:
        state[key] = zf
    return out.astype(np.float32)

def _rosenberg(phase_frac: np.ndarray, open_quotient: float) -> np.ndarray:
    oq = float(np.clip(open_quotient, 0.2, 0.8))
    t1 = 0.4 * oq
    t2 = 0.6 * oq
    out = np.zeros_like(phase_frac, dtype=np.float64)
    up = phase_frac < t1
    if np.any(up):
        out[up] = 0.5 * (1.0 - np.cos(np.pi * phase_frac[up] / max(t1, 1e-6)))
    mid = (phase_frac >= t1) & (phase_frac < t2)
    if np.any(mid):
        out[mid] = np.cos(np.pi * (phase_frac[mid] - t1) / (2.0 * max(t2 - t1, 1e-6)))
    return out

def synthesize_hum(f0_curve_hz: np.ndarray, sample_rate: int, cfg: Optional[HumConfig] = None,
                   rms_curve: Optional[np.ndarray] = None, hop_s: Optional[float] = None,
                   voiced: Optional[np.ndarray] = None, rng: Optional[np.random.Generator] = None,
                   return_pitch: bool = False, state: Optional[dict] = None,
                   hold: bool = False):
    cfg = cfg or HumConfig.from_config()
    s = _require_scipy()
    rng = rng or np.random.default_rng(1731)
    f0 = np.asarray(f0_curve_hz, dtype=np.float64).reshape(-1)
    n = f0.size
    if n == 0:
        return np.zeros(0, dtype=np.float32)

    env = np.ones(n, dtype=np.float64)
    if hop_s:
        n = int(round(f0.size * hop_s * sample_rate))
        grid = np.arange(n, dtype=np.float64) / sample_rate
        frame_grid = np.arange(f0.size, dtype=np.float64) * hop_s
        frames = f0.copy()
        f0 = np.interp(grid, frame_grid, frames)
        if rms_curve is not None:
            rms = np.asarray(rms_curve, dtype=np.float64).reshape(-1)
            env = np.interp(grid, np.arange(rms.size) * hop_s, rms)
        if voiced is not None:
            v = np.asarray(voiced, dtype=np.float64).reshape(-1)
            vmask = np.interp(grid, np.arange(v.size) * hop_s, v)
        else:
            vmask = (frames > 0).astype(np.float64)
            vmask = np.interp(grid, frame_grid, vmask)
    else:
        if rms_curve is not None:
            env = np.asarray(rms_curve, dtype=np.float64).reshape(-1)
            if env.size != n:
                env = np.interp(np.linspace(0.0, 1.0, n),
                                np.linspace(0.0, 1.0, env.size), env)
        if voiced is not None:
            vmask = np.asarray(voiced, dtype=np.float64).reshape(-1)
            if vmask.size != n:
                vmask = np.interp(np.linspace(0.0, 1.0, n),
                                  np.linspace(0.0, 1.0, vmask.size), vmask)
        else:
            vmask = (f0 > 0).astype(np.float64)

    held = _hold_last(f0, vmask > 0.5)
    base_f0 = float(np.median(held[held > 0])) if np.any(held > 0) else 200.0
    cents = 1200.0 * np.log2(np.maximum(held, 1e-6) / max(base_f0, 1e-6))
    cents = _one_pole(cents, cfg.glide_s, sample_rate)

    cont = bool(state) and state.get("continue") is True
    lamp = (lambda key: float(state.get(key, 0.0))) if cont else (lambda key: 0.0)
    t0 = lamp("t_s")
    phase0 = lamp("phase")

    t = t0 + np.arange(n, dtype=np.float64) / sample_rate
    vib_input = (np.ones(n, dtype=np.float64) if cont
                 else (_runs(vmask > 0.5, sample_rate) > cfg.vibrato_onset_s).astype(np.float64))
    vib_env = _one_pole(vib_input, cfg.vibrato_ramp_s, sample_rate, initial=lamp("vib_env"))
    vib_ph = lamp("vib_ph") if cont and "vib_ph" in state else rng.random()
    drift_ph = lamp("drift_ph") if cont and "drift_ph" in state else rng.random()
    vibrato = cfg.vibrato_depth_cents * vib_env * np.sin(2.0 * np.pi * cfg.vibrato_rate_hz * t
                                                        + 2.0 * np.pi * vib_ph)
    drift = cfg.drift_depth_cents * np.sin(2.0 * np.pi * cfg.drift_rate_hz * t
                                          + 2.0 * np.pi * drift_ph)
    jitter = _jitter_curve(held, sample_rate, cfg.jitter, rng)
    f0_out = base_f0 * np.exp2((cents + vibrato + drift + jitter) / 1200.0)
    f0_out = np.clip(f0_out, cfg.min_hz, min(cfg.max_hz, sample_rate * 0.45))

    phase = phase0 + np.cumsum(f0_out) / sample_rate
    frac = np.mod(phase, 1.0)
    pulse = _rosenberg(frac, cfg.open_quotient)
    prev_frac = float(np.mod(frac[0] - f0_out[0] / sample_rate, 1.0))
    prev_flow = float(_rosenberg(np.array([prev_frac]), cfg.open_quotient)[0])
    pulse = np.diff(pulse, prepend=prev_flow)
    pulse /= (np.max(np.abs(pulse)) + 1e-12)
    if cfg.shimmer_db > 0:
        shimmer = _period_shimmer(phase, sample_rate, cfg.shimmer_db, rng)
        pulse = pulse * shimmer

    breath = rng.standard_normal(n)
    fstate = state
    br_b = _shelf(cfg.breath_lp_hz, -12.0, sample_rate, q=0.7, high=True)
    breath = _apply_sos(breath, br_b, state=fstate, key="breath_lp")
    br_hp = _shelf(cfg.breath_hp_hz, -12.0, sample_rate, q=0.7, high=False)
    breath = _apply_sos(breath, br_hp, state=fstate, key="breath_hp")
    breath = breath / (np.sqrt(np.mean(breath ** 2)) + 1e-12)
    src = pulse + breath * (10.0 ** (cfg.breath_db / 20.0))

    tracking = float(np.clip(cfg.formant_tracking, 0.0, 0.6))
    scale = float(np.clip((base_f0 / 200.0) ** tracking, 0.7, 1.35))
    jit = 1.0 + cfg.formant_jitter * (rng.random() * 2.0 - 1.0)
    tract_scale = scale * jit
    y = src
    for i, (f_hz, bw_hz) in enumerate(((cfg.f1_hz, cfg.b1_hz), (cfg.f2_hz, cfg.b2_hz),
                                       (cfg.f3_hz, cfg.b3_hz), (cfg.f4_hz, cfg.b4_hz))):
        y = _apply_sos(y, _resonator(f_hz * tract_scale, bw_hz, sample_rate),
                       state=fstate, key=f"res{i}")
    y = _apply_sos(y, _antiresonance(cfg.nasal_zero_hz * tract_scale, cfg.nasal_zero_q,
                                     cfg.nasal_zero_depth_db, sample_rate),
                   state=fstate, key="nasal")
    y = _apply_sos(y, _shelf(cfg.body_hz * tract_scale, cfg.body_gain_db, sample_rate, q=0.8,
                             high=False), state=fstate, key="body")
    y = _apply_sos(y, _shelf(cfg.tilt_hz * tract_scale, cfg.tilt_db_per_oct, sample_rate, q=0.7,
                             high=True), state=fstate, key="tilt")
    y = _apply_sos(y, _shelf(cfg.hf_shelf_hz * tract_scale, cfg.hf_shelf_db, sample_rate, q=0.7,
                             high=True), state=fstate, key="hf")
    if cfg.lowpass_hz and cfg.lowpass_order:
        nyq = sample_rate / 2.0
        wn = min(0.99, max(0.02, cfg.lowpass_hz / nyq))
        sos = s.butter(int(cfg.lowpass_order), wn, btype="low", output="sos")
        if fstate is None:
            y = s.sosfilt(sos, y)
        else:
            zi = fstate.get("lp")
            if zi is None:
                zi = np.zeros((sos.shape[0], 2), dtype=np.float64)
            y, zf = s.sosfilt(sos, y, zi=zi)
            fstate["lp"] = zf
    y = np.nan_to_num(y.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)

    loud = _one_pole(env, 0.02, sample_rate, release_s=0.12, initial=lamp("loud") if cont else 0.0)
    floor = 10.0 ** (cfg.gate_floor_db / 20.0)
    held_rms = float(np.percentile(loud[loud > floor], 70)) if np.any(loud > floor) else 0.0
    ref_rms = float(state.get("loud_ref", 0.0)) if cont else 0.0
    if held_rms > 0:
        if ref_rms > 1e-9:
            loud = loud / ref_rms
        else:
            ref_rms = held_rms
            loud = loud / held_rms
    loud = np.clip(loud, 0.0, 1.6) * (vmask > 0.5)
    attack = _one_pole((vmask > 0.5).astype(np.float64), cfg.attack_s, sample_rate,
                       initial=lamp("attack") if cont else 0.0)
    release = _one_pole((vmask > 0.5).astype(np.float64), cfg.release_s, sample_rate,
                        release_s=cfg.release_s, initial=lamp("release") if cont else 0.0)
    gate = np.minimum(attack, release)
    y = y * np.clip(loud, 0.0, None) * gate

    if cont and state.get("gain"):
        gain = float(state["gain"])
    else:
        rms = float(np.sqrt(np.mean(y ** 2))) if y.size else 0.0
        gain = cfg.target_rms / rms if rms > 1e-9 else 1.0
    y = y * gain
    y = _soft_limit(y, cfg.peak_ceiling)
    if not cont and not hold:
        fade = max(1, int(cfg.edge_fade_s * sample_rate))
        if y.size > 2 * fade:
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            y[:fade] *= ramp
            y[-fade:] *= ramp[::-1]
    if state is not None:
        state.update({
            "continue": True,
            "t_s": float(t[-1] + 1.0 / sample_rate) if n else t0,
            "phase": float(phase[-1] + f0_out[-1] / sample_rate) if n else phase0,
            "vib_ph": float(vib_ph),
            "drift_ph": float(drift_ph),
            "vib_env": float(vib_env[-1]) if n else 1.0,
            "loud": float(loud[-1]) if n else 0.0,
            "attack": float(attack[-1]) if n else 1.0,
            "release": float(release[-1]) if n else 1.0,
            "loud_ref": float(ref_rms),
            "gain": float(gain),
        })
    y = _breath_floor(y, sample_rate)
    y = _declick(_declick(y))
    y = np.ascontiguousarray(y, dtype=np.float32)
    if return_pitch:
        return y, np.ascontiguousarray(f0_out[:y.size], dtype=np.float64)
    return y

def synthesize_hum_note(f0_hz: float, n_samples: int, sample_rate: int, cfg: Optional[HumConfig] = None,
                        prev_hz: Optional[float] = None, legato: bool = False,
                        rng: Optional[np.random.Generator] = None,
                        state: Optional[dict] = None, hold: bool = False) -> np.ndarray:
    cfg = cfg or HumConfig.from_config()
    n_samples = int(max(1, n_samples))
    target = float(f0_hz)
    if target <= 0:
        return np.zeros(n_samples, dtype=np.float32)
    f0 = np.full(n_samples, target, dtype=np.float64)
    if (not legato) and prev_hz and float(prev_hz) > 0 and abs(math.log2(target / float(prev_hz))) > 1e-4:
        k = min(n_samples, max(2, int(round(cfg.glide_s * sample_rate))))
        ramp = np.linspace(0.0, 1.0, k)
        f0[:k] = float(prev_hz) * (target / float(prev_hz)) ** ramp
    out = synthesize_hum(f0, sample_rate, cfg, rng=rng, state=state, hold=hold)
    if out.size < n_samples:
        out = np.pad(out, (0, n_samples - out.size))
    return np.ascontiguousarray(out[:n_samples], dtype=np.float32)

def render_hum_track(audio: np.ndarray, sample_rate: int, cfg: Optional[HumConfig] = None,
                     detector=None) -> np.ndarray:
    cfg = cfg or HumConfig.from_config()
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    melody = track_melody(audio, sample_rate, cfg, detector=detector)
    if melody.f0_hz.size == 0:
        return np.zeros_like(audio, dtype=np.float32)
    voiced_share = float(np.mean(melody.voiced))
    voiced_s = float(np.sum(melody.voiced) * melody.hop_s)
    if voiced_share < cfg.min_voiced_share or voiced_s < cfg.min_voiced_s:
        print(f"[hum] nothing to hum in this track: {voiced_share * 100:.1f}% of its frames are "
              f"sung ({voiced_s:.2f}s), under the {cfg.min_voiced_share * 100:.0f}% / "
              f"{cfg.min_voiced_s:.1f}s floor")
        return np.zeros_like(audio, dtype=np.float32)
    frames = max(1, int(math.ceil(audio.size / (melody.hop_s * sample_rate))))
    idx = np.arange(frames)
    idx = np.clip(idx, 0, melody.f0_hz.size - 1)
    f0 = melody.f0_hz[idx]
    rms = melody.rms[idx]
    v = melody.voiced[idx].astype(np.float64)
    return synthesize_hum(f0, sample_rate, cfg, rms_curve=rms, hop_s=melody.hop_s, voiced=v)

def _voice_like(audio: np.ndarray, sample_rate: int, cfg: "HumConfig",
                hop_s: float, n_frames: int) -> np.ndarray:
    win = int(max(512, round(cfg.voice_window_s * sample_rate)))
    x = np.asarray(audio, dtype=np.float64)
    x = np.concatenate([x, np.zeros(win, dtype=np.float64)])
    freqs = np.fft.rfftfreq(win, 1.0 / sample_rate)
    lo = (freqs >= cfg.voice_ref_lo_hz) & (freqs < cfg.voice_ref_hi_hz)
    hi = (freqs >= cfg.voice_band_lo_hz) & (freqs < cfg.voice_band_hi_hz)
    window = np.hanning(win)
    starts = (np.arange(max(0, n_frames)) * round(hop_s * sample_rate)).astype(np.int64)
    out = np.zeros(max(0, n_frames), dtype=bool)
    for i, start in enumerate(starts):
        frame = x[start:start + win]
        if frame.size < win:
            break
        power = np.abs(np.fft.rfft(frame * window)) ** 2
        ref = float(power[lo].sum())
        band = float(power[hi].sum())
        out[i] = band > cfg.voice_ratio_min * ref
    return out

def _voice_gated(audio: np.ndarray, sample_rate: int, mel: "Melody",
                 cfg: "HumConfig") -> "Melody":
    if not cfg.voice_gate or mel.f0_hz.size == 0:
        return mel
    like = _voice_like(audio, sample_rate, cfg, mel.hop_s, mel.f0_hz.size)

    voiced_frames = int(np.sum(mel.voiced))
    if voiced_frames == 0:
        return mel
    like_share = float(np.sum(mel.voiced & like)) / float(voiced_frames)
    if like_share < 0.5:
        print(f"[hum] the voice gate matched only {like_share * 100:.0f}% of the sung frames: "
              "it is not telling a drum from a voice on this material, so the tracked "
              "melody is used as it is")
        return mel

    gated = mel.voiced & like
    dropped = int(np.sum(mel.voiced & ~like))
    if dropped:
        print(f"[hum] the voice gate took {dropped} of {voiced_frames} voiced frames "
              f"({dropped * mel.hop_s:.2f} s) off the melody: no voice-like energy in them, "
              f"so nothing there to hum along with")

    bridge_frames = max(1, int(round(0.62 / mel.hop_s)))
    gated = _bridge_short_gaps(gated, bridge_frames)
    return Melody(hop_s=mel.hop_s, f0_hz=mel.f0_hz, voiced=gated,
                  rms=mel.rms, frame_size=mel.frame_size)

def _breath_floor(y: np.ndarray, sample_rate: int, level_db: float = -46.0) -> np.ndarray:
    out = np.asarray(y, dtype=np.float32)
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak <= 1e-9:
        return out
    level = peak * (10.0 ** (level_db / 20.0))
    try:
        from scipy.signal import lfilter
        rng = np.random.default_rng(0x5EED)
        noise = rng.standard_normal(out.size).astype(np.float32)
        alpha = float(np.exp(-2.0 * np.pi * 1200.0 / sample_rate))
        noise = lfilter([1.0 - alpha], [1.0, -alpha], noise).astype(np.float32)
        scale = float(np.sqrt(np.mean(noise.astype(np.float64) ** 2))) or 1.0
        return (out + noise * (level / scale)).astype(np.float32)
    except Exception:  # pragma: no cover
        return out

def _bridge_short_gaps(voiced: np.ndarray, max_gap: int) -> np.ndarray:
    out = np.asarray(voiced, dtype=bool).copy()
    n = out.size
    i = 0
    while i < n:
        if out[i]:
            i += 1
            continue
        start = i
        while i < n and not out[i]:
            i += 1
        end = i
        if start > 0 and end < n and (end - start) <= max_gap:
            out[start:end] = True
    return out

def _hold_last(x: np.ndarray, valid: np.ndarray) -> np.ndarray:
    out = np.asarray(x, dtype=np.float64).copy()
    last = 0.0
    for i in range(out.size):
        if valid[i] and out[i] > 0:
            last = out[i]
        else:
            out[i] = last
    return out

def _one_pole(x: np.ndarray, attack_s: float, sample_rate: int,
              release_s: Optional[float] = None, initial: float = 0.0) -> np.ndarray:
    s = _require_scipy()
    x = np.asarray(x, dtype=np.float64)
    a_att = math.exp(-1.0 / max(1e-6, attack_s * sample_rate))
    rel_s = release_s if release_s is not None else attack_s
    a_rel = math.exp(-1.0 / max(1e-6, rel_s * sample_rate))
    if abs(a_att - a_rel) < 1e-9:
        b = np.array([1.0 - a_att])
        a = np.array([1.0, -a_att])
        out = s.lfilter(b, a, x, zi=np.array([a_att * float(initial)]))
        return out[0] if isinstance(out, tuple) else out
    out = np.empty_like(x)
    prev = float(initial)
    for i in range(x.size):
        a = a_att if x[i] > prev else a_rel
        prev = x[i] + a * (prev - x[i])
        out[i] = prev
    return out

def _runs(mask: np.ndarray, sample_rate: int) -> np.ndarray:
    out = np.zeros(mask.size, dtype=np.float64)
    count = 0.0
    step = 1.0 / sample_rate
    for i in range(mask.size):
        if mask[i]:
            count += step
        else:
            count = 0.0
        out[i] = count
    return out

def _jitter_curve(f0: np.ndarray, sample_rate: int, amount: float,
                  rng: np.random.Generator) -> np.ndarray:
    if amount <= 0:
        return np.zeros_like(f0, dtype=np.float64)
    f = np.maximum(f0, 1e-6)
    phase = np.cumsum(f) / sample_rate
    period = np.floor(phase).astype(np.int64)
    changes = np.nonzero(np.diff(period, prepend=period[0] - 1))[0]
    values = rng.standard_normal(changes.size) * amount * 1200.0
    out = np.empty(f0.size, dtype=np.float64)
    idx = np.zeros(f0.size, dtype=np.int64)
    idx[changes] = 1
    idx = np.cumsum(idx) - 1
    idx = np.clip(idx, 0, max(0, values.size - 1))
    out = values[idx] if values.size else np.zeros(f0.size)
    return out

def _period_shimmer(phase: np.ndarray, sample_rate: int, amount_db: float,
                    rng: np.random.Generator) -> np.ndarray:
    if amount_db <= 0:
        return np.ones_like(phase)
    period = np.floor(phase).astype(np.int64)
    changes = np.nonzero(np.diff(period, prepend=period[0] - 1))[0]
    values = (rng.standard_normal(changes.size) * (amount_db / 4.0))
    idx = np.zeros(phase.size, dtype=np.int64)
    idx[changes] = 1
    idx = np.cumsum(idx) - 1
    idx = np.clip(idx, 0, max(0, values.size - 1))
    return (10.0 ** (values[idx] / 20.0)) if values.size else np.ones_like(phase)

def _soft_limit(y: np.ndarray, ceiling: float) -> np.ndarray:
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak <= ceiling or peak <= 0:
        return y
    knee = 0.7 * ceiling
    out = y.copy()
    over = np.abs(out) > knee
    sign = np.sign(out[over])
    x = np.abs(out[over])
    out[over] = sign * (knee + (ceiling - knee) * np.tanh((x - knee) / max(1e-6, ceiling - knee)))
    return out

def hum_measurements(hum: np.ndarray, source: np.ndarray, sample_rate: int,
                     cfg: Optional[HumConfig] = None) -> dict:
    cfg = cfg or HumConfig.from_config()
    s = _require_scipy()
    hum = np.asarray(hum, dtype=np.float32).reshape(-1)
    src = np.asarray(source, dtype=np.float32).reshape(-1)
    n = min(hum.size, src.size)
    hum, src = hum[:n], src[:n]
    out: dict = {"samples": int(n), "duration_s": round(n / sample_rate, 3)}
    if n == 0:
        return out
    out["hum_rms"] = round(float(np.sqrt(np.mean(hum.astype(np.float64) ** 2))), 4)
    out["hum_peak"] = round(float(np.max(np.abs(hum))), 4)
    out["source_rms"] = round(float(np.sqrt(np.mean(src.astype(np.float64) ** 2))), 4)

    def _centroid(x: np.ndarray) -> float:
        f, pxx = s.welch(x.astype(np.float64), fs=sample_rate,
                         nperseg=max(256, min(4096, x.size)))
        m = f > 40.0
        p = pxx[m]
        f = f[m]
        total = float(np.sum(p)) + 1e-18
        return float(np.sum(f * p) / total)

    out["hum_centroid_hz"] = round(_centroid(hum), 1)
    out["source_centroid_hz"] = round(_centroid(src), 1)

    def _hf_ratio(x: np.ndarray, cut: float = 2500.0) -> float:
        f, pxx = s.welch(x.astype(np.float64), fs=sample_rate,
                         nperseg=max(256, min(4096, x.size)))
        total = float(np.sum(pxx)) + 1e-18
        return round(float(np.sum(pxx[f > cut]) / total), 4)

    out["hum_hf_ratio"] = _hf_ratio(hum)
    out["source_hf_ratio"] = _hf_ratio(src)

    fed = track_melody(src, sample_rate, cfg)
    hum_mel = track_melody(hum, sample_rate, cfg)
    k = min(hum_mel.f0_hz.size, fed.f0_hz.size)
    if k:
        h, v = hum_mel.f0_hz[:k], fed.f0_hz[:k]
        both = (h > 0) & (v > 0) & hum_mel.voiced[:k] & fed.voiced[:k]
        if np.any(both):
            cents = 1200.0 * np.log2(h[both] / v[both])
            cents = cents - 1200.0 * np.round(cents / 1200.0)
            out["median_cents_error"] = round(float(np.median(np.abs(cents))), 2)
            out["pct_within_50_cents"] = round(float(np.mean(np.abs(cents) <= 50.0) * 100.0), 1)
            out["pct_within_100_cents"] = round(float(np.mean(np.abs(cents) <= 100.0) * 100.0), 1)
        out["voiced_frame_agreement"] = round(float(np.mean(both) * 100.0), 1)

    try:
        fit_hz = np.zeros(fed.f0_hz.size, dtype=np.float64)
        fit_hz[:] = fed.f0_hz
        fit_hz[~fed.voiced] = 0.0
        fit = _harmonic_fit(hum, sample_rate, fit_hz, fed.hop_s)
        out["on_pitch_median_cents"] = fit["median_abs_cents"]
        out["on_pitch_p90_cents"] = fit["p90_abs_cents"]
        out["on_pitch_within_50_pct"] = fit["pct_within_50"]
        out["on_pitch_held_frames"] = fit["held_frames"]
        out["on_pitch_held_median_cents"] = fit["held_median_abs_cents"]
        out["on_pitch_held_p90_cents"] = fit["held_p90_abs_cents"]
        out["fundamental_beats_suboctave_pct"] = fit["pct_fundamental_wins"]
        out["suboctave_gap_db"] = fit["gap_db"]
        out["fitted_frames"] = fit["frames"]
        out["on_pitch_lag_ms"] = fit.get("lag_ms")
        out["on_pitch_matched_pct"] = fit.get("matched_pct")
        out["on_pitch_strong_pct"] = fit.get("strong_pct")
        out["on_pitch_strong_frames"] = fit.get("strong_frames")
        out["on_pitch_strong_median_cents"] = fit.get("strong_median_abs_cents")
        out["on_pitch_strong_p90_cents"] = fit.get("strong_p90_abs_cents")
        out["on_pitch_median_cents_unshifted"] = fit.get("median_abs_cents_unshifted")
    except Exception as e:  # pragma: no cover
        out["harmonic_fit_error"] = str(e)

    try:
        if fed.f0_hz.size:
            asked = np.where(fed.voiced, fed.f0_hz, 0.0)
            again, intended_samples = synthesize_hum(fed.f0_hz, sample_rate, cfg, rms_curve=fed.rms,
                                                     hop_s=fed.hop_s, voiced=fed.voiced.astype(np.float64),
                                                     return_pitch=True)
            step = max(1, int(round(fed.hop_s * sample_rate)))
            intended = np.ascontiguousarray(intended_samples[::step], dtype=np.float64)
            r_fit = _harmonic_fit(again, sample_rate, intended, fed.hop_s, held_from=asked)
            out["synth_median_cents"] = r_fit["median_abs_cents"]
            out["synth_p90_cents"] = r_fit["p90_abs_cents"]
            out["synth_held_median_cents"] = r_fit["held_median_abs_cents"]
            out["synth_held_p90_cents"] = r_fit["held_p90_abs_cents"]
            out["synth_lag_ms"] = r_fit.get("lag_ms")
            out["synth_strong_p90_cents"] = r_fit.get("strong_p90_abs_cents")
            out["synth_median_cents_unshifted"] = r_fit.get("median_abs_cents_unshifted")
    except Exception as e:  # pragma: no cover
        out["synth_fidelity_error"] = str(e)
    return out

def _harmonic_fit(x: np.ndarray, sample_rate: int, f0_curve_hz: np.ndarray, hop_s: float,
                  n_harm: int = 8, search_semitones: float = 3.0, n_points: int = 241,
                  held_from: Optional[np.ndarray] = None,
                  held_tolerance: float = _HELD_TOLERANCE) -> dict:
    s = _require_scipy()
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    curve = np.asarray(f0_curve_hz, dtype=np.float64).reshape(-1)
    hop = max(1, int(round(hop_s * sample_rate)))
    n_fft = 8192 if x.size >= 8192 else 1024
    while n_fft > 1024 and hop >= n_fft:
        n_fft *= 2
    try:
        f, _t, Z = s.stft(x, fs=sample_rate, nperseg=n_fft, noverlap=n_fft - hop,
                          boundary=None, padded=False)
    except Exception:
        return {"frames": 0}
    pxx = (np.abs(Z) ** 2).astype(np.float64)
    freqs = f
    n_frames = pxx.shape[1]
    if n_frames == 0:
        return {"frames": 0}
    times = np.arange(n_frames, dtype=np.float64) * hop / sample_rate + (n_fft - 1) / (2.0 * sample_rate)
    curve_t = np.arange(curve.size, dtype=np.float64) * hop_s
    want = np.interp(times, curve_t, curve, left=0.0, right=0.0) if curve.size else np.zeros(n_frames)
    if curve.size:
        at = np.clip(np.searchsorted(curve_t, times), 0, curve.size - 1)
        before = np.clip(np.searchsorted(curve_t, times) - 1, 0, curve.size - 1)
        want[(curve[at] <= 0) | (curve[before] <= 0)] = 0.0
    use = want > 0
    if not np.any(use):
        return {"frames": 0}

    df = freqs[1] - freqs[0]

    f0_seen = float(np.median(want[use])) if np.any(use) else 200.0
    width = int(max(3, round(0.7 * max(f0_seen, 40.0) / max(df, 1e-6))))
    if width % 2 == 0:
        width += 1
    envelope = _ndimage.median_filter(pxx, size=(width, 1), mode="nearest")
    comb = pxx / np.maximum(envelope, 1e-30)

    def _series_power(scale: float, ks) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        total = np.zeros(n_frames, dtype=np.float64)
        present = np.zeros(n_frames, dtype=np.float64)
        peaks = np.zeros(n_frames, dtype=np.float64)
        count = np.zeros(n_frames, dtype=np.float64)
        n_kept = 0
        for k in ks:
            f_k = want * scale * k
            in_band = f_k < freqs[-1] * 0.97
            if not np.any(in_band):
                continue
            n_kept += 1
            idx = f_k / df
            lo = np.clip(np.floor(idx).astype(np.int64), 0, pxx.shape[0] - 2)
            frac = np.clip(idx - lo, 0.0, 1.0)
            cols = np.arange(n_frames)
            val = comb[lo, cols] * (1.0 - frac) + comb[lo + 1, cols] * frac
            val[~in_band] = 0.0
            total += val
            present += np.clip(np.log10(np.maximum(val, 1e-12)) / _COMB_LOG, 0.0, 1.0) * in_band
            peaks += ((val >= _COMB_PEAK) & in_band).astype(np.float64)
            count += in_band.astype(np.float64)
        if n_kept == 0:
            zero = np.zeros(n_frames)
            return zero, zero, zero
        denom = np.maximum(count, 1.0)
        mean = total / denom
        share = present / denom
        strong = peaks / denom
        for arr in (mean, share, strong):
            arr[~use] = 0.0
        return mean, share, strong

    grid = 2.0 ** (np.linspace(-search_semitones, search_semitones, n_points) / 12.0)
    candidates = np.empty((grid.size, n_frames), dtype=np.float64)
    coverage = np.empty((grid.size, n_frames), dtype=np.float64)
    strong_cov = np.empty((grid.size, n_frames), dtype=np.float64)
    for i, g in enumerate(grid):
        candidates[i], coverage[i], strong_cov[i] = _series_power(g, range(1, n_harm + 1))
    tallest = np.max(candidates, axis=0, keepdims=True)
    score = coverage + 1e-6 * (candidates / np.maximum(tallest, 1e-30))
    picks = np.argmax(score, axis=0)
    cols = np.arange(n_frames)
    best_share = coverage[picks, cols]
    best_strong = strong_cov[picks, cols]
    best_power = candidates[picks, cols]
    best_cents = 1200.0 * np.log2(grid[picks])
    matched = use & (best_share >= _MATCH_COVERAGE)
    strong = use & (best_strong >= _MATCH_COVERAGE)

    span = max(1, int(round(0.25 / max(hop_s, 1e-6))))
    log_curve = np.where(use, np.log2(np.maximum(want, 1e-6)), np.nan)
    hold_curve = np.where(held_from > 0, np.log2(np.maximum(held_from, 1e-6)), np.nan) \
        if held_from is not None and held_from.size else log_curve
    hold_curve = np.where(np.isfinite(hold_curve), hold_curve, np.nan)
    if hold_curve is not log_curve:
        pad = np.zeros(n_frames, dtype=np.float64)
        n_take = min(n_frames, hold_curve.size)
        pad[:n_take] = hold_curve[:n_take]
        hold_curve = pad
        hold_curve[~use] = np.nan
    held = use.copy()
    for shift in range(1, span + 1):
        for direction in (-1, 1):
            other = np.roll(hold_curve, shift * direction)
            if direction < 0:
                other[:shift] = np.nan
            else:
                other[-shift:] = np.nan
            held &= ~(np.isfinite(other)) | (np.abs(hold_curve - other) < held_tolerance)

    odd_ks = [k for k in range(1, 2 * n_harm, 2)]
    gaps = _series_power(0.5, odd_ks)[0]
    if not np.any(strong):
        strong = matched
    eps = 1e-24
    octave_ok = use & matched
    gap_db = 10.0 * np.log10((best_power[octave_ok] + eps) / (gaps[octave_ok] + eps)) \
        if np.any(octave_ok) else np.zeros(0)

    voiced_frames = int(np.sum(use))
    matched_frames = int(np.sum(matched))
    log_want = np.where(want > 0, np.log2(np.maximum(want, 1e-6)), np.nan)
    usable = matched_frames > 0
    if usable:
        max_lag = max(1, min(int(round(0.12 / max(hop_s, 1e-6))), 40))
        best_lag, best_median = 0, None
        for lag in range(-max_lag, max_lag + 1):
            shifted = np.roll(log_want, lag)
            if lag > 0:
                shifted[:lag] = np.nan
            elif lag < 0:
                shifted[lag:] = np.nan
            residual = best_cents - 1200.0 * (shifted - log_want)
            sample = residual[matched]
            sample = sample[np.isfinite(sample)]
            if sample.size == 0:
                continue
            med = float(np.median(np.abs(sample)))
            if best_median is None or med < best_median:
                best_lag, best_median = lag, med
        shifted = np.roll(log_want, best_lag)
        if best_lag > 0:
            shifted[:best_lag] = np.nan
        elif best_lag < 0:
            shifted[best_lag:] = np.nan
        corrected = best_cents - 1200.0 * (shifted - log_want)
        raw_median = float(np.median(np.abs(best_cents[matched]))) if matched_frames else 0.0
    else:
        best_lag, corrected, raw_median = 0, best_cents, 0.0

    held_matched = held & matched
    held_raw = int(np.sum(held_matched))
    err = np.abs(corrected[matched])
    err = err[np.isfinite(err)]
    err_strong = np.abs(corrected[strong])
    err_strong = err_strong[np.isfinite(err_strong)]
    err_held = np.abs(corrected[held_matched]) if held_raw else np.zeros(0)
    err_held = err_held[np.isfinite(err_held)]
    held_frames = int(err_held.size)
    held_db = gap_db if gap_db.size else np.zeros(0)
    return {
        "frames": voiced_frames,
        "matched_frames": matched_frames,
        "matched_pct": round(100.0 * matched_frames / voiced_frames, 1) if voiced_frames else 0.0,
        "strong_frames": int(err_strong.size),
        "strong_pct": round(100.0 * err_strong.size / voiced_frames, 1) if voiced_frames else 0.0,
        "strong_median_abs_cents": round(float(np.median(err_strong)), 2) if err_strong.size else None,
        "strong_p90_abs_cents": round(float(np.percentile(err_strong, 90)), 2) if err_strong.size else None,
        "lag_ms": round(float(best_lag * hop_s * 1000.0), 1),
        "median_abs_cents": round(float(np.median(err)), 2) if err.size else None,
        "p90_abs_cents": round(float(np.percentile(err, 90)), 2) if err.size else None,
        "pct_within_50": round(float(np.mean(err <= 50.0) * 100.0), 1) if err.size else None,
        "median_abs_cents_unshifted": round(float(raw_median), 2),
        "held_frames": held_frames,
        "held_median_abs_cents": round(float(np.median(err_held)), 2) if held_frames else None,
        "held_p90_abs_cents": round(float(np.percentile(err_held, 90)), 2) if held_frames else None,
        "held_pct_within_50": round(float(np.mean(err_held <= 50.0) * 100.0), 1) if held_frames else None,
        "pct_fundamental_wins": round(float(np.mean(held_db > 0.0) * 100.0), 1) if held_db.size else 0.0,
        "gap_db": round(float(np.median(held_db)), 1) if held_db.size else 0.0,
    }

def _selftest(paths: Optional[list[str]] = None, out_dir: str = "/tmp") -> int:
    import io as _io
    import os
    import soundfile as sf

    cfg = HumConfig.from_config()
    sources = paths or [
        "data/audio/shortlorezarchersongs/Suzanne Kite Fm 120.mp3",
        "synthesis/source_takes/Lalanana.wav",
    ]
    sources = [p for p in sources if os.path.exists(p)]
    if not sources:
        print("no source material found for the hum self-test")
        return 1
    failures = 0
    for path in sources:
        audio, sr = sf.read(path, dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        import librosa
        if sr != cfg_humming_sr():
            audio = librosa.resample(audio, orig_sr=sr, target_sr=cfg_humming_sr())
            sr = cfg_humming_sr()
        audio = np.ascontiguousarray(audio[: int(sr * 12.0)], dtype=np.float32)
        import time
        t0 = time.time()
        hum = render_hum_track(audio, sr, cfg)
        dt = time.time() - t0
        m = hum_measurements(hum, audio, sr, cfg)
        name = os.path.basename(path)
        out_path = os.path.join(out_dir, f"hum_{os.path.splitext(name)[0]}.wav")
        sf.write(out_path, hum, sr)
        print(f"\n=== {name}  ({m['duration_s']}s of audio, hum rendered in {dt:.2f}s)")
        print(f"    hum     rms {m['hum_rms']}  peak {m['hum_peak']}  centroid {m['hum_centroid_hz']} Hz  "
              f"energy above 2.5 kHz {m['hum_hf_ratio'] * 100:.2f}%")
        print(f"    source  rms {m['source_rms']}  centroid {m['source_centroid_hz']} Hz  "
              f"energy above 2.5 kHz {m['source_hf_ratio'] * 100:.2f}%")
        if "median_cents_error" in m:
            print(f"    melody  tracked hum vs tracked source: median {m['median_cents_error']} cents, "
                  f"{m['pct_within_50_cents']}% within 50, {m['pct_within_100_cents']}% within 100, "
                  f"voiced-frame agreement {m['voiced_frame_agreement']}%")
        if "on_pitch_median_cents" in m:
            print(f"    comb    a harmonic series fits the hum near the melody it was handed on "
                  f"{m.get('on_pitch_matched_pct', 0.0)}% of the {m['fitted_frames']} frames it sings "
                  f"(a wrong melody, a fifth out or an octave out, fits on about none of them)")
            print(f"    on pitch (read off the hum's own spectrum, no tracker): "
                  f"median {m['on_pitch_median_cents']} cents from the melody it was given, "
                  f"{m['on_pitch_p90_cents']} at the 90th, "
                  f"{m['on_pitch_within_50_pct']}% within 50, "
                  f"aligned at {m.get('on_pitch_lag_ms')} ms (a portamento, not a drone: "
                  f"{m.get('on_pitch_median_cents_unshifted')} cents unaligned)")
            print(f"    strong  frames where 5 of the 8 partials are each unmistakable "
                  f"({m.get('on_pitch_strong_frames')} frames, {m.get('on_pitch_strong_pct')}% of the track): "
                  f"median {m.get('on_pitch_strong_median_cents')} cents, "
                  f"{m.get('on_pitch_strong_p90_cents')} at the 90th")
            print(f"    held notes ({m.get('on_pitch_held_frames', 0)} frames, the requested melody not moving): "
                  f"median {m.get('on_pitch_held_median_cents')} cents, "
                  f"{m.get('on_pitch_held_p90_cents')} at the 90th")
            print(f"    note vs sub-octave: the gaps where an octave-low hum would put its partials sit "
                  f"{m.get('suboctave_gap_db', 0.0)} dB below its real ones, "
                  f"so the fundamental wins in {m.get('fundamental_beats_suboctave_pct', 0.0)}% of frames")
        print(f"    wrote {out_path}")
        if "synth_median_cents" in m:
            print(f"    synth   the synthesizer's own claim: the pitch it says it rendered, "
                  f"read back off the audio it rendered -- median {m['synth_median_cents']} cents, "
                  f"{m['synth_p90_cents']} at the 90th, "
                  f"{m.get('synth_held_median_cents')} / {m.get('synth_held_p90_cents')} held")
        enough_held = (m.get("on_pitch_held_frames") or 0) >= 20
        held_label = "held notes" if enough_held else "all frames (too few held notes to measure in this take)"
        pitch_median = (m.get("on_pitch_held_median_cents") if enough_held else m.get("on_pitch_median_cents")) or 999.0
        pitch_p90 = (m.get("on_pitch_held_p90_cents") if enough_held else m.get("on_pitch_p90_cents")) or 999.0
        pitch_median_all = m.get("on_pitch_median_cents") or 999.0
        pitch_p90_all = m.get("on_pitch_p90_cents") or 999.0
        synth_median = m.get("synth_median_cents") or 999.0
        synth_p90 = m.get("synth_p90_cents") or 999.0
        print(f"    [checked over {held_label}]")
        checks = []
        checks.append(("hum is under the singer's level", m["hum_rms"] <= m["source_rms"] + 0.02))
        checks.append(("hum is dark (centroid under 1100 Hz)", m["hum_centroid_hz"] < 1100.0))
        checks.append(("hum has almost nothing above 2.5 kHz", m["hum_hf_ratio"] < 0.02))
        checks.append(("a harmonic series fits the hum where the melody is (over half the frames it sings)",
                       (m.get("on_pitch_matched_pct") or 0.0) >= 50.0))
        checks.append(("the hum sings the melody, portamento and all (median under 25 cents over every frame)",
                       pitch_median_all < 25.0))

        checks.append(("the synthesizer renders the pitch it was built on (median under 10 cents)",
                       synth_median < 10.0))
        checks.append(("...and does so at the 90th percentile too (under 25 cents)",
                       synth_p90 < 25.0))
        if enough_held:
            checks.append(("on the notes it holds it is in tune (median under 15 cents)",
                           pitch_median < 15.0))
            checks.append(("...and holds them there (90th under 25 cents)",
                           pitch_p90 < 25.0))
            checks.append(("and so is the synthesizer on its own, held (median under 10 cents)",
                           (m.get("synth_held_median_cents") or 999.0) < 10.0))
            checks.append(("...and the synthesizer alone, held, 90th percentile (under 20 cents)",
                           (m.get("synth_held_p90_cents") or 999.0) < 20.0))
        checks.append(("the note it sings is the fundamental, not an octave down",
                       m.get("fundamental_beats_suboctave_pct", 0.0) >= 95.0))
        checks.append(("no sub-octave partials worth speaking of (gaps 6 dB down)",
                       m.get("suboctave_gap_db", -99.0) >= 6.0))
        for label, ok in checks:
            print(f"    [{'ok ' if ok else 'FAIL'}] {label}")
            if not ok:
                failures += 1
    return 1 if failures else 0

def cfg_humming_sr() -> int:
    try:
        from config.config_loader import get_config
        return int(get_config()["audio"]["sample_rate"])
    except Exception:
        return 44100

if __name__ == "__main__":  # pragma: no cover
    import sys
    raise SystemExit(_selftest(sys.argv[1:] or None))
