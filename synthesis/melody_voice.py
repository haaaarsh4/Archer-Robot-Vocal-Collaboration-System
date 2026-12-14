from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

try:
    import librosa
    _HAS_LIBROSA = True
except Exception:  # pragma: no cover
    _HAS_LIBROSA = False

MIN_NOTE_HZ = 60.0
MAX_NOTE_HZ = 1100.0

FOLD_OVER_CLIP_SEMITONES = 6.0

NOTE_JUMP_CENTS = 55.0

NOTE_CONFIRM_FRAMES = 2

MIN_NOTE_S = 0.12

NOTE_PITCH_TRIM = 0.15

OCTAVE_TRUST_CENTS = 650.0

OCTAVE_INIT_FRAMES = 12

OCTAVE_JUMP_FRAMES = 10

OCTAVE_RECHECK_FRAMES = 16

OCTAVE_SUBHARMONIC_RATIO = 0.35

PITCH_MEDIAN_FRAMES = 3


def _fold_toward(hz: float, ref: float) -> float:
    if hz <= 0 or ref <= 0:
        return hz
    return float(hz * (2.0 ** math.floor(math.log2(ref / hz) + 0.5)))

def _octave_evidence(hz_high: float, seg: np.ndarray, sr: int) -> bool:
    seg = np.asarray(seg, dtype=np.float64)
    if seg.size < 256 or sr <= 0 or hz_high <= 0:
        return True
    low = hz_high / 2.0
    if low < 60.0 or hz_high * 1.5 >= 0.45 * sr:
        return True
    win = np.hanning(seg.size)
    spec = np.abs(np.fft.rfft(seg * win))
    freqs = np.fft.rfftfreq(seg.size, 1.0 / sr)

    def level(f: float) -> float:
        lo = f * (2.0 ** (-70.0 / 1200.0))
        hi = f * (2.0 ** (70.0 / 1200.0))
        m = (freqs >= lo) & (freqs <= hi)
        return float(spec[m].max()) if m.any() else 0.0

    own = max(level(hz_high), level(2.0 * hz_high), 1e-9)
    sub = min(level(low), level(1.5 * hz_high))
    return sub < own * OCTAVE_SUBHARMONIC_RATIO

def fold_octave_errors(hz: np.ndarray, voiced: np.ndarray,
                       audio: np.ndarray | None = None,
                       sr: int | None = None,
                       hop_samples: int | None = None,
                       init_frames: int = OCTAVE_INIT_FRAMES,
                       jump_frames: int = OCTAVE_JUMP_FRAMES,
                       recheck_frames: int = OCTAVE_RECHECK_FRAMES,
                       trust_cents: float = OCTAVE_TRUST_CENTS) -> np.ndarray:
    hz = np.asarray(hz, dtype=np.float64)
    voiced = np.asarray(voiced, dtype=bool)
    n = len(hz)
    out = hz.copy()
    if n == 0:
        return out
    ok = voiced & (hz > 0)
    if not ok.any():
        return out
    hop = int(hop_samples) if hop_samples else 0

    ref = 0.0
    init: list[float] = []
    up_run = 0
    low_run = 0
    adopt = False
    last_check = -10 ** 9

    for i in range(n):
        if not ok[i]:
            up_run = 0
            low_run = 0
            continue
        h = float(hz[i])
        if ref <= 0.0:
            init.append(h)
            out[i] = h
            if len(init) >= max(2, int(init_frames)):
                ref = float(np.exp(np.mean(np.log(init))))
                for j in range(0, i + 1):
                    if ok[j]:
                        out[j] = _fold_toward(float(hz[j]), ref)
            continue

        dev = 1200.0 * math.log2(h / ref)
        if abs(dev) <= trust_cents:
            out[i] = h
            ref *= 2.0 ** ((0.18 * dev) / 1200.0)
            up_run = 0
            low_run = 0
            adopt = False
            continue

        near = _fold_toward(h, ref)
        if dev < 0.0:
            low_run += 1
            if low_run >= max(1, int(jump_frames)):
                ref = h
                out[i] = h
                low_run = 0
            else:
                out[i] = near
            continue

        up_run += 1
        if up_run >= max(1, int(jump_frames)):
            if (i - last_check) >= max(1, int(recheck_frames)):
                last_check = i
                adopt = False
                if audio is not None and sr and hop:
                    c = i * hop + hop // 2
                    seg = np.asarray(audio)[max(0, c - 1024):c + 1024]
                    adopt = _octave_evidence(h, seg, int(sr))
            if adopt:
                ref = h
                out[i] = h
                up_run = 0
            else:
                out[i] = near
        else:
            out[i] = near
    return out

def _stable_pitch(vals: list[float], trim: float = NOTE_PITCH_TRIM) -> float:
    if not vals:
        return 0.0
    n = len(vals)
    lo = int(n * trim)
    hi = max(lo + 1, n - lo)
    core = vals[lo:hi] or vals
    med = float(np.median(core))
    if med <= 0:
        return med
    kept = [v for v in core if v > 0 and abs(1200.0 * math.log2(v / med)) <= 220.0]
    return float(np.median(kept)) if kept else med

def smooth_pitch(hz: np.ndarray, voiced: np.ndarray, k: int = PITCH_MEDIAN_FRAMES) -> np.ndarray:
    hz = np.asarray(hz, dtype=np.float64)
    voiced = np.asarray(voiced, dtype=bool)
    n = len(hz)
    out = hz.copy()
    half = max(0, int(k) // 2)
    for i in range(n):
        if not voiced[i]:
            continue
        lo = max(0, i - half); hi = min(n, i + half + 1)
        vals = hz[lo:hi][voiced[lo:hi] & (hz[lo:hi] > 0)]
        if len(vals):
            out[i] = float(np.median(vals))
    return out

@dataclass
class Note:
    start_s: float
    end_s: float
    f0_hz: float

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s

OCTAVE_OUTLIER_SEMITONES = 9.0

OCTAVE_OUTLIER_WINDOW_S = 2.0

OCTAVE_OUTLIER_MIN_NEIGHBOURS = 3


NOTE_FUNDAMENTAL_RATIO = 0.35


def _octave_support(hz: float, spec: np.ndarray, freqs: np.ndarray, cents: float = 70.0) -> float:
    if hz <= 0:
        return 0.0
    lo = hz * (2.0 ** (-cents / 1200.0))
    hi = hz * (2.0 ** (cents / 1200.0))
    m = (freqs >= lo) & (freqs <= hi)
    return float(spec[m].max()) if m.any() else 0.0

def correct_note_octave(hz: float, seg: np.ndarray, sr: int,
                        low_hz: float = MIN_NOTE_HZ, high_hz: float = MAX_NOTE_HZ,
                        ratio: float = NOTE_FUNDAMENTAL_RATIO,
                        prefer_hz: float = 0.0) -> float:
    seg = np.asarray(seg, dtype=np.float64)
    if hz <= 0 or seg.size < 512 or not sr:
        return hz
    window = seg * np.hanning(seg.size)
    n_fft = 8192
    spec = np.abs(np.fft.rfft(window, n_fft))
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    cands = [hz * (2.0 ** k) for k in range(-3, 4)]
    cands = [c for c in cands if low_hz <= c <= high_hz]
    if not cands:
        return hz
    sup = {c: _octave_support(c, spec, freqs) for c in cands}
    best = max(sup.values())
    if best <= 0.0:
        return hz
    supported = [c for c in sorted(sup) if sup[c] >= ratio * best]
    if not supported:
        return hz
    if prefer_hz > 0:
        return float(min(supported, key=lambda c: abs(math.log2(c / prefer_hz))))
    return float(supported[0])

def stabilize_note_octaves(notes: list[Note],
                           audio: np.ndarray | None = None,
                           sr: int | None = None,
                           window_s: float = OCTAVE_OUTLIER_WINDOW_S,
                           outlier_semitones: float = OCTAVE_OUTLIER_SEMITONES,
                           min_neighbours: int = OCTAVE_OUTLIER_MIN_NEIGHBOURS) -> int:
    judged = [n for n in notes if n.f0_hz > 0]
    if len(judged) < min_neighbours + 1:
        return 0
    logs = np.log2(np.asarray([n.f0_hz for n in judged], dtype=np.float64))
    starts = np.asarray([n.start_s for n in judged], dtype=np.float64)
    moved = 0
    for i, note in enumerate(judged):
        near = np.abs(starts - note.start_s) <= float(window_s)
        near[i] = False
        neigh = logs[near]
        if neigh.size < min_neighbours:
            continue
        dev_semitones = 12.0 * float(logs[i] - np.median(neigh))
        if abs(dev_semitones) <= float(outlier_semitones):
            continue
        trend_hz = float(2.0 ** float(np.median(neigh)))
        chosen = 0.0
        if audio is not None and sr:
            a = max(0, int(round(note.start_s * sr)))
            b = min(len(audio), int(round(note.end_s * sr)))
            if b - a >= 512:
                evidence_hz = correct_note_octave(note.f0_hz, np.asarray(audio)[a:b], int(sr),
                                                  prefer_hz=trend_hz)
                if evidence_hz > 0 and abs(12.0 * math.log2(evidence_hz / trend_hz)) < abs(dev_semitones):
                    chosen = evidence_hz
        if chosen <= 0.0:
            folds = int(round(dev_semitones / 12.0))
            if folds == 0:
                continue
            chosen = note.f0_hz * (2.0 ** -folds)
        logs[i] = math.log2(chosen)
        note.f0_hz = float(chosen)
        moved += 1
    return moved

TUNING_MIN_CONCENTRATION = 0.45
TUNING_MIN_NOTES = 6


def estimate_tuning_offset_cents(note_hz: list[float]) -> tuple[float, float]:
    vals = [h for h in note_hz if h and h > 0]
    if len(vals) < TUNING_MIN_NOTES:
        return 0.0, 0.0
    cents = np.asarray([1200.0 * math.log2(h / 440.0) for h in vals])
    offs = ((cents + 50.0) % 100.0) - 50.0
    z = np.mean(np.exp(2j * np.pi * offs / 100.0))
    return float(np.angle(z) * 100.0 / (2 * np.pi)), float(np.abs(z))

def snap_to_song_grid(hz: float, offset_cents: float) -> float:
    if hz <= 0:
        return hz
    cents = 1200.0 * math.log2(hz / 440.0)
    snapped = (cents - offset_cents) / 100.0
    snapped = round(snapped) * 100.0 + offset_cents
    return float(440.0 * (2.0 ** (snapped / 1200.0)))

def track_notes(hz: np.ndarray, voiced: np.ndarray, hop_s: float,
                jump_cents: float = NOTE_JUMP_CENTS,
                confirm_frames: int = NOTE_CONFIRM_FRAMES,
                min_note_s: float = MIN_NOTE_S,
                audio: np.ndarray | None = None, sr: int | None = None,
                hop_samples: int | None = None,
                snap_to_key: bool = True) -> tuple[np.ndarray, list[Note]]:
    hz = np.asarray(hz, dtype=np.float64)
    voiced = np.asarray(voiced, dtype=bool)
    corrected = fold_octave_errors(hz, voiced, audio=audio, sr=sr, hop_samples=hop_samples)
    corrected = smooth_pitch(corrected, voiced)
    notes: list[Note] = []

    cur_start: int | None = None
    cur_vals: list[float] = []
    pend_start: int | None = None
    pend_vals: list[float] = []

    def _flush(until: int):
        if cur_start is not None and cur_vals:
            notes.append(Note(cur_start * hop_s, until * hop_s, _stable_pitch(cur_vals)))

    for i in range(len(corrected)):
        v = bool(voiced[i]) and corrected[i] >= MIN_NOTE_HZ and corrected[i] <= MAX_NOTE_HZ
        if not v:
            _flush(i)
            cur_start, cur_vals = None, []
            pend_start, pend_vals = None, []
            continue

        h = float(corrected[i])
        if cur_start is None:
            cur_start, cur_vals = i, [h]
            pend_start, pend_vals = None, []
            continue

        ref = float(np.median(cur_vals))
        if abs(1200.0 * math.log2(h / ref)) > jump_cents:
            if pend_start is None:
                pend_start, pend_vals = i, [h]
            else:
                pend_vals.append(h)
                if len(pend_vals) >= confirm_frames:
                    notes.append(Note(cur_start * hop_s, pend_start * hop_s, _stable_pitch(cur_vals)))
                    cur_start, cur_vals = pend_start, pend_vals[:]
                    pend_start, pend_vals = None, []
        else:
            if pend_start is not None:
                cur_vals.extend(pend_vals)
                pend_start, pend_vals = None, []
            cur_vals.append(h)

    _flush(len(corrected))

    merged: list[Note] = []
    for note in notes:
        if merged and note.duration_s < min_note_s:
            prev = merged[-1]
            merged[-1] = Note(prev.start_s, note.end_s,
                              float(np.median([prev.f0_hz, note.f0_hz])))
        else:
            merged.append(note)

    if snap_to_key and merged:
        offset, confidence = estimate_tuning_offset_cents([n.f0_hz for n in merged])
        if confidence >= TUNING_MIN_CONCENTRATION:
            merged = [Note(n.start_s, n.end_s, snap_to_song_grid(n.f0_hz, offset))
                      for n in merged]
    return corrected, merged

def octave_placement(median_note_hz: float, base_hz: float) -> int:
    if median_note_hz <= 0 or base_hz <= 0:
        return 0
    return int(round(math.log2(base_hz / median_note_hz)))

def shift_for_note(note_hz: float, base_hz: float, octave_k: int,
                   max_semitones: float = 12.0) -> float:
    if note_hz <= 0 or base_hz <= 0:
        return 0.0
    semis = 12.0 * math.log2(note_hz / base_hz) + 12.0 * octave_k
    if abs(semis) > max_semitones + FOLD_OVER_CLIP_SEMITONES:
        semis -= 12.0 * round(semis / 12.0)
    return float(np.clip(semis, -max_semitones, max_semitones))

class FormantPreservingShifter:
    BUCKET_SEMITONES = 0.25

    def __init__(self, sample_rate: int, max_shift_semitones: float = 12.0):
        self.sample_rate = int(sample_rate)
        self.max_shift_semitones = float(max_shift_semitones)
        self._shifted: dict[tuple[int, int], np.ndarray] = {}

    def shift(self, take_id: int, audio: np.ndarray, n_steps: float) -> np.ndarray:
        audio = np.asarray(audio, dtype=np.float32)
        if abs(n_steps) < self.BUCKET_SEMITONES / 2:
            return audio
        n_steps = float(np.clip(n_steps, -self.max_shift_semitones, self.max_shift_semitones))
        bucket = int(round(n_steps / self.BUCKET_SEMITONES))
        key = (int(take_id), bucket)
        cached = self._shifted.get(key)
        if cached is not None:
            return cached

        shifted = _formant_preserving_shift(audio, self.sample_rate, bucket * self.BUCKET_SEMITONES)
        self._shifted[key] = shifted
        return shifted

def _formant_preserving_shift(audio: np.ndarray, sr: int, n_steps: float) -> np.ndarray:
    try:
        from synthesis.neural_vocable_bank import _formant_preserving_pitch_shift
        return _formant_preserving_pitch_shift(np.asarray(audio, dtype=np.float32), sr, n_steps)
    except Exception:
        if _HAS_LIBROSA:
            return librosa.effects.pitch_shift(np.asarray(audio, dtype=np.float32), sr=sr,
                                                n_steps=float(n_steps), n_fft=2048)
        return np.asarray(audio, dtype=np.float32)

def apply_cents_curve(audio: np.ndarray, sr: int, cents: np.ndarray) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32)
    n = len(audio)
    if n < 2 or len(cents) < 2:
        return audio
    ratio = np.exp2(np.asarray(cents, dtype=np.float64) / 1200.0)
    if len(ratio) != n:
        ratio = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(ratio)), ratio)
    warp = np.cumsum(ratio)
    if warp[-1] <= 0:
        return audio
    warp *= (n - 1) / warp[-1]
    out = np.interp(warp, np.arange(n, dtype=np.float64), audio.astype(np.float64))
    return out.astype(np.float32)

def cents_curve_for_note(n_samples: int, sr: int,
                         glide_from_cents: float = 0.0,
                         glide_s: float = 0.07,
                         vibrato_depth_cents: float = 0.0,
                         vibrato_rate_hz: float = 5.3,
                         vibrato_delay_s: float = 0.30,
                         vibrato_ramp_s: float = 0.25,
                         drift_depth_cents: float = 6.0,
                         drift_rate_hz: float = 0.7) -> np.ndarray:
    n = int(n_samples)
    if n <= 1:
        return np.zeros(max(1, n))
    t = np.arange(n, dtype=np.float64) / sr

    glide = np.zeros(n)
    if abs(glide_from_cents) > 0.5 and glide_s > 0:
        glide_len = max(1, min(n, int(glide_s * sr)))
        x = np.linspace(0.0, 1.0, glide_len)
        ease = 0.5 - 0.5 * np.cos(np.pi * x)
        glide[:glide_len] = glide_from_cents * (1.0 - ease)

    vib = np.zeros(n)
    if vibrato_depth_cents > 0:
        length_factor = float(np.clip(n_samples / sr / 1.2, 0.0, 1.0))
        depth = vibrato_depth_cents * length_factor
        if depth > 0.2:
            onset = min(n, int(vibrato_delay_s * sr))
            ramp = np.ones(n)
            if n > onset and vibrato_ramp_s > 0:
                ramp_len = max(1, min(n - onset, int(vibrato_ramp_s * sr)))
                ramp[:onset] = 0.0
                ramp[onset:onset + ramp_len] = np.linspace(0.0, 1.0, ramp_len)
            vib = depth * ramp * np.sin(2 * np.pi * vibrato_rate_hz * t)

    drift = np.zeros(n)
    if drift_depth_cents > 0 and n > 16:
        drift = drift_depth_cents * np.sin(2 * np.pi * drift_rate_hz * t + 0.7)

    return (glide + vib + drift).astype(np.float64)

def note_attack_samples(sr: int, fresh_attack: bool, duration_s: float) -> int:
    if not fresh_attack:
        return 0
    return max(8, min(int(0.022 * sr), int(0.45 * duration_s * sr)))

def apply_note_envelope(audio: np.ndarray, sr: int, fresh_attack: bool,
                        release_s: float = 0.0) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32)
    n = len(audio)
    if n == 0:
        return audio
    env = np.ones(n, dtype=np.float32)
    atk = note_attack_samples(sr, fresh_attack, n / sr)
    if atk > 1:
        env[:atk] = np.linspace(0.0, 1.0, atk, dtype=np.float32)
    if release_s > 0:
        rel = max(4, min(int(release_s * sr), n // 3))
        if rel > 1:
            env[-rel:] *= np.linspace(1.0, 0.0, rel, dtype=np.float32)
    return audio * env

LOUDNESS_FRAME_S = 0.02

LOUDNESS_FLOOR_RATIO = 0.05


def _sung_mask(audio: np.ndarray, sr: int) -> np.ndarray:
    n = len(audio)
    fr = max(64, int(round(LOUDNESS_FRAME_S * sr)))
    frames = n // fr
    if frames < 2:
        return np.ones(n, dtype=bool)
    block = np.asarray(audio[:frames * fr], dtype=np.float64).reshape(frames, fr)
    rms = np.sqrt(np.mean(block ** 2, axis=1))
    loud = float(np.percentile(rms, 90.0))
    if loud <= 1e-7:
        return np.ones(n, dtype=bool)
    keep = rms > loud * LOUDNESS_FLOOR_RATIO
    if not keep.any():
        return np.ones(n, dtype=bool)
    m = np.repeat(keep, fr)
    tail = n - m.shape[0]
    if tail > 0:
        m = np.concatenate([m, np.full(tail, bool(keep[-1]), dtype=bool)])
    return m

def normalize_loudness(audio: np.ndarray, sr: int, target_rms: float = 0.11,
                       peak_ceiling: float = 0.97, mask: np.ndarray | None = None) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32)
    if audio.size == 0:
        return audio
    if mask is not None:
        m = np.asarray(mask[:len(audio)], dtype=bool)
        if m.shape[0] < len(audio):
            m = np.concatenate([m, np.zeros(len(audio) - m.shape[0], dtype=bool)])
    else:
        m = _sung_mask(audio, sr)
    if not m.any():
        m = _sung_mask(audio, sr)
    measured = audio[m] if m.any() else audio
    rms = float(np.sqrt(np.mean(measured.astype(np.float64) ** 2)))
    if rms > 1e-7:
        audio = audio * (target_rms / rms)
    peak = float(np.max(np.abs(audio)))
    if peak > peak_ceiling:
        knee = 0.7 * peak_ceiling
        head = peak_ceiling - knee
        mag = np.abs(audio)
        over = mag > knee
        if over.any():
            audio = np.array(audio, dtype=np.float64, copy=True)
            audio[over] = (np.sign(audio[over])
                           * (knee + head * np.tanh((mag[over] - knee) / head)))
    return audio.astype(np.float32)

FLATTEN_HOP_S = 0.008
FLATTEN_WIN_S = 0.045
FLATTEN_MAX_CENTS = 380.0
FLATTEN_MIN_FRAMES = 4

FLATTEN_SLOW_S = 0.40

FLATTEN_FAST_KEEP = 0.6
FLATTEN_FAST_MAX_CENTS = 30.0


def measure_syllable_pitch(audio: np.ndarray, sr: int) -> tuple[np.ndarray, float]:
    audio = np.asarray(audio, dtype=np.float32)
    n = len(audio)
    frame = max(512, int(round(FLATTEN_WIN_S * sr)))
    hop = max(64, int(round(FLATTEN_HOP_S * sr)))
    if n < frame + hop or not _HAS_LIBROSA:
        return np.zeros(0, dtype=np.float64), 0.0
    try:
        yin = librosa.yin(audio, fmin=MIN_NOTE_HZ, fmax=min(MAX_NOTE_HZ, sr / 4),
                          sr=sr, frame_length=frame, hop_length=hop)
    except Exception:
        return np.zeros(0, dtype=np.float64), 0.0
    hz = np.asarray(yin, dtype=np.float64)
    peak = np.zeros(len(hz))
    for i in range(len(hz)):
        a = i * hop
        seg = audio[a:a + frame].astype(np.float64)
        if seg.size:
            peak[i] = float(np.sqrt(np.mean(seg ** 2)))
    loud = float(np.median(peak)) if peak.size else 0.0
    ok = np.isfinite(hz) & (hz >= MIN_NOTE_HZ) & (hz <= MAX_NOTE_HZ) & (peak > max(1e-4, 0.35 * loud))
    if ok.sum() < FLATTEN_MIN_FRAMES:
        return np.zeros(0, dtype=np.float64), 0.0
    hz = np.where(ok, hz, np.nan)
    median_hz = float(np.nanmedian(hz))
    if not (MIN_NOTE_HZ <= median_hz <= MAX_NOTE_HZ):
        return np.zeros(0, dtype=np.float64), 0.0
    return hz, median_hz

def is_pitched_syllable(audio: np.ndarray, sr: int, median_hz: float,
                        register_hz: float = 0.0,
                        min_s: float = 0.13) -> bool:
    audio = np.asarray(audio, dtype=np.float32)
    if median_hz <= 0 or len(audio) < min_s * sr:
        return False
    if register_hz > 0 and abs(1200.0 * math.log2(median_hz / register_hz)) > 1100.0:
        return False
    return True

def _moving_average(vals: np.ndarray, win: int) -> np.ndarray:
    win = max(1, int(win))
    if win <= 1 or vals.size <= 1:
        return vals.copy()
    pad = win // 2
    padded = np.pad(vals, (pad, pad), mode="edge")
    kernel = np.ones(win, dtype=np.float64) / win
    return np.convolve(padded, kernel, mode="valid")[:vals.size]

def flatten_syllable_pitch(audio: np.ndarray, sr: int,
                           max_correct_cents: float = FLATTEN_MAX_CENTS,
                           register_hz: float = 0.0
                           ) -> tuple[np.ndarray, float]:
    audio = np.asarray(audio, dtype=np.float32)
    hz, median_hz = measure_syllable_pitch(audio, sr)
    if hz.size < FLATTEN_MIN_FRAMES or median_hz <= 0:
        return audio, 0.0
    if not is_pitched_syllable(audio, sr, median_hz, register_hz):
        return audio, 0.0
    idx = np.arange(hz.size)
    good = np.isfinite(hz)
    filled = np.interp(idx, idx[good], hz[good])
    filled = np.clip(filled, median_hz * 0.5, median_hz * 2.0)
    if filled.size >= 5:
        pad = np.pad(filled, (2, 2), mode="edge")
        filled = np.median(np.stack([pad[i:i + filled.size] for i in range(5)], axis=0), axis=0)
    slow = _moving_average(filled, int(round(FLATTEN_SLOW_S / FLATTEN_HOP_S)))
    fast = 1200.0 * np.log2(filled / np.maximum(slow, 1e-6))
    kept = np.clip(fast * FLATTEN_FAST_KEEP,
                   -FLATTEN_FAST_MAX_CENTS, FLATTEN_FAST_MAX_CENTS)
    slow_off = 1200.0 * np.log2(np.maximum(slow, 1e-6) / median_hz)
    cents = kept - slow_off - fast
    cents = np.clip(cents, -max_correct_cents, max_correct_cents)
    if not np.any(np.abs(cents) > 5.0):
        return audio, median_hz
    per_sample = np.interp(np.linspace(0, 1, len(audio)),
                           np.linspace(0, 1, len(cents)), cents)
    flat = apply_cents_curve(audio, sr, per_sample)
    if np.max(np.abs(flat)) < 1e-6:
        return audio, median_hz
    return flat, median_hz

def take_f0(audio: np.ndarray, sr: int) -> float:
    audio = np.asarray(audio, dtype=np.float32)
    if audio.size < 256 or not _HAS_LIBROSA:
        return 0.0
    try:
        frame = int(min(2048, max(512, 2 ** int(math.floor(math.log2(audio.size))))))
        yin = librosa.yin(audio, fmin=MIN_NOTE_HZ, fmax=min(MAX_NOTE_HZ, sr / 4),
                          sr=sr, frame_length=frame, hop_length=128)
        voiced = yin[np.isfinite(yin) & (yin >= MIN_NOTE_HZ) & (yin <= MAX_NOTE_HZ)]
        return float(np.median(voiced)) if voiced.size else 0.0
    except Exception:
        return 0.0
