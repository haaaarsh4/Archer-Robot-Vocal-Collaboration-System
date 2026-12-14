from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import librosa
from loguru import logger


_SHIFT_N_FFT = 2048
_SHIFT_HOP = 512
_SHIFT_ENVELOPE_COEFFS = 24


def _pitch_resample(audio: np.ndarray, sample_rate: int, ratio: float) -> np.ndarray:
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    if x.size < 8 or not np.isfinite(ratio) or ratio <= 0:
        return x
    if abs(12.0 * np.log2(ratio)) < 0.02:
        return x
    target_sr = float(sample_rate) / float(ratio)
    try:
        out = librosa.resample(x, orig_sr=sample_rate, target_sr=target_sr,
                               res_type="soxr_hq")
        return np.asarray(out, dtype=np.float32)
    except Exception as e:  # pragma: no cover
        logger.warning(f"Band-limited resample failed ({e}); using linear interpolation")
        n = x.size
        n_out = max(1, int(round(n / ratio)))
        idx = np.linspace(0, n - 1, n_out)
        return np.interp(idx, np.arange(n), x).astype(np.float32)

def _per_frame_envelopes(log_magnitude: np.ndarray, n_fft: int, n_coeffs: int) -> np.ndarray:
    cepstrum = np.fft.irfft(log_magnitude, n=n_fft, axis=0)
    lifter = np.zeros(n_fft)
    lifter[:n_coeffs] = 1.0
    lifter[-(n_coeffs - 1):] = 1.0
    return np.fft.rfft(cepstrum * lifter[:, None], n=n_fft, axis=0).real

def _formant_preserving_pitch_shift(audio: np.ndarray, sr: int, n_steps: float) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32)
    shifted = librosa.effects.pitch_shift(audio, sr=sr, n_steps=float(n_steps),
                                           n_fft=_SHIFT_N_FFT, hop_length=_SHIFT_HOP,
                                           res_type="soxr_hq")
    if abs(n_steps) < 1.0:
        return shifted.astype(np.float32)

    try:
        orig_stft = librosa.stft(audio, n_fft=_SHIFT_N_FFT, hop_length=_SHIFT_HOP)
        shifted_stft = librosa.stft(shifted, n_fft=_SHIFT_N_FFT, hop_length=_SHIFT_HOP)
        n_frames = min(orig_stft.shape[1], shifted_stft.shape[1])
        if n_frames < 2:
            return shifted.astype(np.float32)

        log_orig = np.log(np.abs(orig_stft[:, :n_frames]) + 1e-8)
        log_shift = np.log(np.abs(shifted_stft[:, :n_frames]) + 1e-8)
        formant_keep = float(min(1.0, 0.6 + 0.05 * max(0.0, abs(n_steps) - 5.0)))
        env_orig = _per_frame_envelopes(log_orig, _SHIFT_N_FFT, _SHIFT_ENVELOPE_COEFFS)
        env_shift = _per_frame_envelopes(log_shift, _SHIFT_N_FFT, _SHIFT_ENVELOPE_COEFFS)
        corrected_log = log_shift + formant_keep * (env_orig - env_shift)
        corrected_stft = np.exp(corrected_log) * np.exp(1j * np.angle(shifted_stft[:, :n_frames]))
        corrected = librosa.istft(corrected_stft, hop_length=_SHIFT_HOP, length=len(audio))
        if not np.all(np.isfinite(corrected)):
            return shifted.astype(np.float32)

        shifted_rms = float(np.sqrt(np.mean(shifted.astype(np.float64) ** 2)))
        corrected_rms = float(np.sqrt(np.mean(corrected.astype(np.float64) ** 2)))
        if corrected_rms > 1e-8 and shifted_rms > 1e-8:
            corrected = corrected * (shifted_rms / corrected_rms)

        peak = float(np.max(np.abs(corrected))) if corrected.size else 0.0
        if peak > 3.0 or peak == 0.0:
            return shifted.astype(np.float32)
        return corrected.astype(np.float32)
    except Exception as e:
        logger.warning(f"Formant correction failed, using plain pitch shift instead: {e}")
        return shifted.astype(np.float32)

def _harmonic_emphasis(audio: np.ndarray, sr: int, semitones: float) -> np.ndarray:
    y = np.asarray(audio, dtype=np.float32).reshape(-1)
    if y.size < int(0.25 * sr):
        return y
    try:
        import librosa
        S = librosa.stft(y, n_fft=2048, hop_length=512)
        H, P = librosa.decompose.hpss(S, margin=2.0)
        keep = float(min(0.5, max(0.2, 0.5 - 0.02 * abs(semitones))))
        mag = np.abs(H) + keep * np.abs(P)
        out = librosa.istft(mag * np.exp(1j * np.angle(S)), hop_length=512, length=y.size)
        if not np.all(np.isfinite(out)):
            return y
        return out.astype(np.float32)
    except Exception as e:  # pragma: no cover
        logger.warning(f"Harmonic emphasis skipped: {e}")
        return y

def _voice_tone(audio: np.ndarray, sr: int, semitones: float) -> np.ndarray:
    y = np.asarray(audio, dtype=np.float32).reshape(-1)
    if y.size == 0 or abs(semitones) < 0.5:
        return y
    y = _harmonic_emphasis(y, sr, semitones)
    try:
        from scipy.signal import lfilter

        def _shelf(signal: np.ndarray, f_hz: float, gain_db: float, high: bool) -> np.ndarray:
            a_lin = 10.0 ** (gain_db / 40.0)
            w0 = 2.0 * np.pi * f_hz / sr
            cos_w, sin_w = np.cos(w0), np.sin(w0)
            alpha = sin_w / (2.0 * 0.707)
            two = 2.0 * np.sqrt(a_lin) * alpha
            if high:
                b = [a_lin * ((a_lin + 1) + (a_lin - 1) * cos_w + two),
                     -2 * a_lin * ((a_lin - 1) + (a_lin + 1) * cos_w),
                     a_lin * ((a_lin + 1) + (a_lin - 1) * cos_w - two)]
                a = [(a_lin + 1) - (a_lin - 1) * cos_w + two,
                     2 * ((a_lin - 1) - (a_lin + 1) * cos_w),
                     (a_lin + 1) - (a_lin - 1) * cos_w - two]
            else:
                b = [a_lin * ((a_lin + 1) - (a_lin - 1) * cos_w + two),
                     2 * a_lin * ((a_lin - 1) - (a_lin + 1) * cos_w),
                     a_lin * ((a_lin + 1) - (a_lin - 1) * cos_w - two)]
                a = [(a_lin + 1) + (a_lin - 1) * cos_w + two,
                     -2 * ((a_lin - 1) + (a_lin + 1) * cos_w),
                     (a_lin + 1) + (a_lin - 1) * cos_w - two]
            return lfilter(np.array(b) / a[0],
                           np.array([1.0, a[1] / a[0], a[2] / a[0]]),
                           np.asarray(signal, dtype=np.float64)).astype(np.float32)

        out = y
        if semitones < 0:
            out = _shelf(out, 260.0, min(4.0, abs(semitones) * 0.5), high=False)
        elif semitones > 0:
            out = _shelf(out, 240.0, min(2.0, semitones * 0.3), high=False)
        out = _shelf(out, 4200.0, 2.5, high=True)

        peak = float(np.max(np.abs(out))) if out.size else 0.0
        if peak > 0.98:
            out = (out * (0.98 / peak)).astype(np.float32)
        return out
    except Exception as e:  # pragma: no cover
        logger.warning(f"Voice tone stage skipped: {e}")
        return y

_ABSOLUTE_F0_FLOOR_HZ = 30.0

_WORLD_LOW_NOTE_HZ = 100.0


def _median_f0_hz(audio: np.ndarray, sr: int) -> float | None:
    try:
        y = np.asarray(audio, dtype=np.float32).reshape(-1)
        if y.size < 1024:
            return None
        mid = y[int(0.25 * y.size):int(0.75 * y.size)]
        if mid.size < 4096:
            mid = y
        f0 = librosa.yin(mid, fmin=_ABSOLUTE_F0_FLOOR_HZ, fmax=1000.0, sr=sr,
                         frame_length=4096, hop_length=512)
        energy = librosa.feature.rms(y=mid, frame_length=4096, hop_length=512)[0]
        n = min(f0.size, energy.size)
        if n < 4:
            return None
        f0, energy = f0[:n], energy[:n]
        keep = energy >= 0.3 * float(np.median(energy))
        good = f0[keep] if keep.any() else f0
        return float(np.median(good))
    except Exception as e:  # pragma: no cover
        logger.warning(f"Pitch measurement failed, keeping the estimate: {e}")
        return None

def _world_low_shift(audio: np.ndarray, sr: int, base_hz: float,
                     target_hz: float) -> np.ndarray | None:
    try:
        from synthesis import world_voice

        perf = world_voice.analyze_performance(
            np.asarray(audio, dtype=np.float32), int(sr),
            register_hz=float(base_hz) if base_hz and base_hz > 0 else 0.0,
        )
        if perf is None:
            return None
        out = world_voice.sing_along(perf, int(sr), len(audio),
                                     base_hz=float(target_hz))
        out = np.asarray(out, dtype=np.float32).reshape(-1)
        if out.size == 0 or not np.all(np.isfinite(out)):
            return None
        if float(np.max(np.abs(out))) <= 1e-6:
            return None
        return out
    except Exception as e:  # pragma: no cover
        logger.warning(f"WORLD low-note shift skipped ({e}); using the phase vocoder")
        return None

def _shift_to_note(audio: np.ndarray, sr: int, base_hz: float, target_hz: float,
                   rounds: int = 2, tolerance_cents: float = 6.0) -> np.ndarray:
    out = np.asarray(audio, dtype=np.float32).reshape(-1)
    if out.size == 0 or target_hz <= 0:
        return out
    if target_hz < _WORLD_LOW_NOTE_HZ:
        sung = _world_low_shift(out, sr, base_hz, target_hz)
        if sung is not None:
            measured = _median_f0_hz(sung, sr)
            if measured and measured > 0:
                residual_cents = 1200.0 * np.log2(max(target_hz, 1e-6) / measured)
                if abs(residual_cents) > tolerance_cents:
                    sung = _pitch_resample(sung, sr, float(target_hz) / float(measured))
            return np.asarray(sung, dtype=np.float32)
    ref = float(base_hz) if base_hz and base_hz > 0 else 220.0
    for _ in range(rounds + 1):
        steps = 12.0 * np.log2(max(target_hz, 1e-6) / max(ref, 1e-6))
        if abs(steps) >= 0.01:
            out = _formant_preserving_pitch_shift(out, sr, steps)
        measured = _median_f0_hz(out, sr)
        if measured is None:
            return out
        residual_cents = 1200.0 * np.log2(max(target_hz, 1e-6) / measured)
        if abs(residual_cents) <= tolerance_cents:
            return _voice_tone(out, sr, 12.0 * np.log2(max(target_hz, 1e-6) / max(base_hz, 1e-6)))
        ref = measured
    measured = _median_f0_hz(out, sr)
    if measured and measured > 0:
        ratio = float(target_hz) / float(measured)
        if abs(1200.0 * np.log2(ratio)) > 1.0:
            n = out.size
            moved = _pitch_resample(out, sr, ratio)
            if moved.size > 8 and abs(moved.size - n) > 8:
                moved = librosa.effects.time_stretch(moved, rate=float(moved.size) / float(n))
            if moved.size >= n:
                out = moved[:n]
            else:
                out = np.pad(moved, (0, n - moved.size))
            out = out.astype(np.float32)
    return _voice_tone(out, sr, 12.0 * np.log2(max(target_hz, 1e-6) / max(base_hz, 1e-6)))

def _flatten_pitch(audio: np.ndarray, sr: int, max_cents: float = 400.0) -> np.ndarray:
    try:
        y = np.asarray(audio, dtype=np.float32).reshape(-1)
        if y.size < 8192:
            return y
        for _ in range(2):
            y = _flatten_pitch_pass(y, sr, max_cents)
        return y.astype(np.float32)
    except Exception as e:  # pragma: no cover
        logger.warning(f"Pitch flattening skipped for this take: {e}")
        return np.asarray(audio, dtype=np.float32)

def _flatten_pitch_pass(audio: np.ndarray, sr: int, max_cents: float = 400.0) -> np.ndarray:
    try:
        from synthesis.vocable_synthesizer import _catmull_rom_read

        y = np.asarray(audio, dtype=np.float32).reshape(-1)
        n = y.size
        if n < 8192:
            return y
        hop = 512
        f0 = librosa.yin(y, fmin=55.0, fmax=1000.0, sr=sr, frame_length=4096, hop_length=hop)
        energy = librosa.feature.rms(y=y, frame_length=4096, hop_length=hop)[0]
        m = min(f0.size, energy.size)
        if m < 8:
            return y
        f0, energy = f0[:m], energy[:m]
        voiced = energy >= 0.3 * float(np.median(energy))
        if voiced.sum() < 4:
            return y
        median_hz = float(np.median(f0[voiced]))
        if median_hz <= 0:
            return y
        curve = np.where(voiced, f0, median_hz)
        if curve.size >= 11:
            padded = np.pad(curve, (5, 5), mode="edge")
            curve = np.median(np.stack([padded[i:i + curve.size] for i in range(11)]), axis=0)
        elif curve.size >= 3:
            padded = np.pad(curve, (1, 1), mode="edge")
            curve = np.median(np.stack([padded[:-2], padded[1:-1], padded[2:]]), axis=0)
        cents = 1200.0 * np.log2(np.clip(median_hz / np.clip(curve, 1e-6, None), 1e-6, None))
        cents = np.clip(cents, -max_cents, max_cents)
        ratio = np.exp2(cents / 1200.0)
        frame_times = (np.arange(curve.size) + 0.5) * (hop / sr)
        sample_times = np.arange(n) / float(sr)
        ratio = np.interp(sample_times, frame_times, ratio, left=ratio[0], right=ratio[-1])
        pos = np.cumsum(ratio)
        pos -= pos[0]
        pos = np.clip(pos, 0, n - 1)
        out = _catmull_rom_read(y, pos)[:n]
        if out.size < n:
            out = np.pad(out, (0, n - out.size))
        return out.astype(np.float32)
    except Exception as e:  # pragma: no cover
        logger.warning(f"Pitch flattening skipped for this take: {e}")
        return np.asarray(audio, dtype=np.float32)

def _spectral_brightness(audio: np.ndarray, sr: int) -> float:
    try:
        centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)
        return float(np.median(centroid))
    except Exception:
        return 1500.0

class _BaseSample:
    __slots__ = ("audio", "f0_hz", "name", "brightness_hz", "brightness")

    def __init__(self, audio: np.ndarray, f0_hz: float, name: str, brightness_hz: float = 1500.0):
        self.audio = audio
        self.f0_hz = f0_hz
        self.name = name
        self.brightness_hz = brightness_hz
        self.brightness = 0.5

class NeuralVocableBank:
    SEMITONE_BUCKET = 1.0

    def __init__(self, samples_dir: str | Path, sample_rate: int, max_workers: int = 2):
        self.sample_rate = sample_rate
        self._bases: dict[str, list[_BaseSample]] = {}
        self._cache: dict[tuple[str, int], tuple[np.ndarray, bool, float]] = {}
        self._cache_lock = threading.Lock()
        self._inflight: set[tuple[str, int]] = set()
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="vocable-shift")

        self._load_bases(Path(samples_dir))

    @property
    def available(self) -> bool:
        return bool(self._bases)

    def _load_bases(self, samples_dir: Path) -> None:
        if not samples_dir.exists():
            logger.warning(
                f"Neural vocable bank: {samples_dir} doesn't exist yet. "
                "Run build_vocable_bank.py first, or the synthesizer will "
                "fall back to the plain sinusoidal engine."
            )
            return

        for wav_path in sorted(samples_dir.glob("*.wav")):
            vocable = wav_path.stem.split("_")[0].strip().lower()
            try:
                audio, _ = librosa.load(str(wav_path), sr=self.sample_rate, mono=True)
                audio = _flatten_pitch(audio, self.sample_rate)
                measured_hz = _median_f0_hz(audio, self.sample_rate)
                if measured_hz is None:
                    f0_track = librosa.yin(audio, fmin=60, fmax=800, sr=self.sample_rate)
                    voiced = f0_track[f0_track > 0]
                    measured_hz = float(np.nanmedian(voiced)) if len(voiced) else 220.0
                f0_hz = float(measured_hz)
                brightness_hz = _spectral_brightness(audio, self.sample_rate)

                self._bases.setdefault(vocable, []).append(
                    _BaseSample(audio.astype(np.float32), f0_hz, wav_path.stem, brightness_hz)
                )
                logger.info(
                    f"Neural vocable bank: loaded {wav_path.name} "
                    f"(f0 about {f0_hz:.0f} Hz, brightness centroid about {brightness_hz:.0f} Hz)"
                )
            except Exception as e:
                logger.error(f"Neural vocable bank: failed to load {wav_path.name}: {e}")

        for vocable, bases in self._bases.items():
            bases.sort(key=lambda s: s.f0_hz)
            logger.info(f"Neural vocable bank: '{vocable}' has {len(bases)} register(s) loaded")

        self._tag_relative_brightness()

    def _tag_relative_brightness(self) -> None:
        if not self._bases:
            return
        all_centroids = [s.brightness_hz for bases in self._bases.values() for s in bases]
        lo, hi = min(all_centroids), max(all_centroids)
        span = hi - lo
        for bases in self._bases.values():
            for s in bases:
                s.brightness = 0.5 if span < 1e-6 else float(np.clip((s.brightness_hz - lo) / span, 0.0, 1.0))

    def vocable_brightness_map(self) -> dict[str, float]:
        return {
            vocable: float(np.mean([s.brightness for s in bases]))
            for vocable, bases in self._bases.items()
            if bases
        }

    def _nearest_base(self, vocable: str, target_hz: float) -> _BaseSample | None:
        vocable = vocable.strip().lower()
        candidates = self._bases.get(vocable)
        if not candidates:
            any_list = next(iter(self._bases.values()), None)
            candidates = any_list
        if not candidates:
            return None
        return min(candidates, key=lambda s: abs(np.log2(target_hz / s.f0_hz)))

    def _bucket(self, target_hz: float, base_f0: float) -> int:
        semitones = 12.0 * np.log2(target_hz / base_f0)
        return int(round(semitones / self.SEMITONE_BUCKET))

    def get(self, vocable: str, target_hz: float, n_samples: int,
            hold: bool = False) -> np.ndarray | None:
        base = self._nearest_base(vocable, target_hz)
        if base is None:
            return None

        bucket = self._bucket(target_hz, base.f0_hz)
        key = (vocable.strip().lower(), bucket)

        with self._cache_lock:
            cached = self._cache.get(key)

        if cached is not None:
            return self._serve(cached, target_hz, n_samples, hold)

        fast_audio = self._fast_resample_shift(base.audio, base.f0_hz, target_hz,
                                              self.sample_rate)
        with self._cache_lock:
            self._cache[key] = (fast_audio, True, float(target_hz))
        self._queue_high_quality_shift(key, base, target_hz)

        return self._fit_length(fast_audio, n_samples, self.sample_rate, hold=hold, f0_hz=target_hz)

    def get_blocking(self, vocable: str, target_hz: float, n_samples: int,
                     hold: bool = False) -> np.ndarray | None:
        base = self._nearest_base(vocable, target_hz)
        if base is None:
            return None

        bucket = self._bucket(target_hz, base.f0_hz)
        key = (vocable.strip().lower(), bucket)

        with self._cache_lock:
            cached = self._cache.get(key)

        if cached is not None and not cached[1]:
            return self._serve(cached, target_hz, n_samples, hold)

        try:
            shifted = _shift_to_note(base.audio, self.sample_rate, base.f0_hz, target_hz)
        except Exception as e:
            logger.error(f"Vocable pitch-shift failed for {key}: {e}")
            return None

        rendered_hz = _median_f0_hz(shifted, self.sample_rate) or float(target_hz)
        entry = (shifted, False, float(rendered_hz))
        with self._cache_lock:
            self._cache[key] = entry
        return self._serve(entry, target_hz, n_samples, hold)

    def _queue_high_quality_shift(self, key: tuple[str, int], base: _BaseSample, target_hz: float) -> None:
        with self._cache_lock:
            if key in self._inflight:
                return
            self._inflight.add(key)

        def work():
            try:
                shifted = _shift_to_note(base.audio, self.sample_rate, base.f0_hz, target_hz)
                rendered_hz = _median_f0_hz(shifted, self.sample_rate) or float(target_hz)
                with self._cache_lock:
                    self._cache[key] = (shifted.astype(np.float32), False, float(rendered_hz))
            except Exception as e:
                logger.error(f"Vocable pitch-shift cache fill failed for {key}: {e}")
            finally:
                with self._cache_lock:
                    self._inflight.discard(key)

        self._executor.submit(work)

    def prewarm(self, vocable: str, target_hzs: list[float]) -> None:
        base = self._nearest_base(vocable, target_hzs[0]) if target_hzs else None
        if base is None:
            return
        for hz in target_hzs:
            if hz < _WORLD_LOW_NOTE_HZ:
                continue
            bucket = self._bucket(hz, base.f0_hz)
            key = (vocable, bucket)
            with self._cache_lock:
                already = key in self._cache or key in self._inflight
            if not already:
                self._queue_high_quality_shift(key, base, hz)

    def prewarm_range(self, fmin: float, fmax: float, step_semitones: int = 1) -> None:
        if not self.available:
            return
        hzs = []
        freq = fmin
        while freq <= fmax:
            hzs.append(freq)
            freq *= 2 ** (step_semitones / 12.0)
        for vocable in self._bases.keys():
            self.prewarm(vocable, hzs)

    @staticmethod
    def _fast_resample_shift(audio: np.ndarray, base_hz: float, target_hz: float,
                             sample_rate: int = 44100) -> np.ndarray:
        return _pitch_resample(audio, sample_rate, target_hz / base_hz)

    def _serve(self, entry, target_hz: float, n_samples: int, hold: bool) -> np.ndarray:
        audio, _is_fast, rendered_hz = entry[0], entry[1], entry[2]
        out = self._tune_sample(audio, rendered_hz, target_hz, self.sample_rate)
        return self._fit_length(out, n_samples, self.sample_rate, hold=hold, f0_hz=target_hz)

    @staticmethod
    def _tune_sample(audio: np.ndarray, rendered_hz: float, target_hz: float,
                     sample_rate: int) -> np.ndarray:
        out = np.asarray(audio, dtype=np.float32).reshape(-1)
        if out.size == 0 or rendered_hz <= 0 or target_hz <= 0:
            return out
        cents = 1200.0 * np.log2(target_hz / rendered_hz)
        if abs(cents) < 0.5:
            return out
        return _pitch_resample(out, sample_rate, target_hz / rendered_hz)

    @staticmethod
    def _make_loop_safe(segment: np.ndarray, crossfade_len: int) -> np.ndarray:
        n = len(segment)
        if crossfade_len <= 0 or crossfade_len * 2 >= n:
            return segment
        head = segment[:crossfade_len]
        tail = segment[n - crossfade_len:]
        t = np.linspace(0, np.pi / 2, crossfade_len)
        fade_in = np.sin(t)
        fade_out = np.cos(t)
        blended_head = tail * fade_out + head * fade_in
        body = segment[crossfade_len:n - crossfade_len]
        return np.concatenate([blended_head, body]).astype(np.float32)

    @staticmethod
    def _phase_aligned_loop_length(audio: np.ndarray, approx_len: int, search: int) -> int:
        n = len(audio)
        win = int(min(256, max(32, n // 8)))
        lo = max(win + 1, approx_len - search)
        hi = min(n - win - 1, approx_len + search)
        if hi <= lo:
            return max(win + 1, min(approx_len, n - 1))
        head = audio[:win].astype(np.float64)
        head = head - head.mean()
        head_norm = float(np.linalg.norm(head)) + 1e-12
        best_len, best_score = approx_len, -2.0
        for cand in range(lo, hi + 1):
            tail = audio[cand:cand + win].astype(np.float64)
            tail = tail - tail.mean()
            score = float(np.dot(head, tail)) / (head_norm * (float(np.linalg.norm(tail)) + 1e-12))
            if score > best_score:
                best_score, best_len = score, cand
        return best_len

    @staticmethod
    def _retune_unit(unit: np.ndarray, sample_rate: int, f0_hz: float | None) -> np.ndarray:
        if not f0_hz or f0_hz <= 0 or unit.size < 1024:
            return unit
        period = sample_rate / float(f0_hz)
        frame_length = min(4096, 1 << (unit.size.bit_length() - 1))
        if frame_length < max(1024, int(2.0 * period)):
            return unit
        try:
            f = librosa.yin(unit.astype(np.float32),
                            fmin=max(_ABSOLUTE_F0_FLOOR_HZ, f0_hz * 0.75),
                            fmax=min(1200.0, f0_hz * 1.35), sr=sample_rate,
                            frame_length=frame_length, hop_length=512)
            measured = float(np.median(f))
        except Exception:
            return unit
        if not np.isfinite(measured) or measured <= 0:
            return unit
        cents = 1200.0 * float(np.log2(f0_hz / measured))
        if abs(cents) < 3.0 or abs(cents) > 150.0:
            return unit
        return _pitch_resample(unit, sample_rate, f0_hz / measured)

    @staticmethod
    def _steady_span(audio: np.ndarray, sample_rate: int) -> tuple[int, int]:
        n = len(audio)
        hop = max(1, int(0.01 * sample_rate))
        n_frames = n // hop
        if n_frames < 6:
            return 0, n
        frames = np.asarray(audio[:n_frames * hop], dtype=np.float64).reshape(n_frames, hop)
        rms = np.sqrt(np.mean(frames * frames, axis=1))
        top = float(np.max(rms))
        if top <= 1e-9:
            return int(0.30 * n), int(0.80 * n)
        loud = rms >= 0.45 * top
        lo = int(0.12 * n_frames)
        hi = int(0.90 * n_frames)
        best_len, best_start, run_start = 0, lo, lo
        for k in range(lo, hi):
            if loud[k]:
                if k == lo or not loud[k - 1]:
                    run_start = k
                if k - run_start + 1 > best_len:
                    best_len = k - run_start + 1
                    best_start = run_start
        if best_len < 4:
            return int(0.30 * n), int(0.80 * n)
        return best_start * hop, min(n, (best_start + best_len) * hop)

    @staticmethod
    def _steady_core(audio: np.ndarray, sample_rate: int) -> np.ndarray:
        start, end = NeuralVocableBank._steady_span(audio, sample_rate)
        core = audio[start:end]
        if core.size >= 8:
            return core
        return audio[int(0.30 * len(audio)):int(0.80 * len(audio))]

    @staticmethod
    def _fit_length(audio: np.ndarray, n_samples: int, sample_rate: int = 44100,
                    hold: bool = False, f0_hz: float | None = None) -> np.ndarray:
        n_orig = len(audio)
        if n_orig == 0:
            return np.zeros(n_samples, dtype=np.float32)
        if n_orig == n_samples:
            return audio.astype(np.float32)

        if hold:
            core = NeuralVocableBank._steady_core(audio, sample_rate)
            if len(core) == 0:
                core = audio
            period = (sample_rate / float(f0_hz)) if (f0_hz and f0_hz > 0) else 0.0
            if period >= 2.0:
                if len(core) >= n_samples:
                    m = max(1, int(round(n_samples / period)))
                    seg = min(int(round(m * period)), len(core))
                    start = (len(core) - seg) // 2
                    out = core[start:start + seg]
                    if out.size >= n_samples:
                        return out[:n_samples].astype(np.float32)
                    return np.pad(out, (0, n_samples - out.size)).astype(np.float32)
                m = max(1, int(len(core) / period))
                target_len = int(round(m * period))
                target_len = NeuralVocableBank._phase_aligned_loop_length(
                    core, target_len, int(round(period * 1.5))
                )
                unit = core[:target_len]
                if len(unit) < 8:
                    unit = core
            else:
                if len(core) >= n_samples:
                    start = (len(core) - n_samples) // 2
                    return core[start:start + n_samples].astype(np.float32)
                cf = min(len(core) // 6, int(0.12 * sample_rate))
                unit = NeuralVocableBank._make_loop_safe(core, cf) if cf >= 8 else core
                if len(unit) == 0:
                    unit = core
            reps = max(1, int(np.ceil(n_samples / max(1, len(unit)))))
            out = np.tile(unit, reps)[:n_samples]
            if len(out) < n_samples:
                out = np.pad(out, (0, n_samples - len(out)))
            return out.astype(np.float32)

        MAX_STRETCH_RATIO = 2.5
        MIN_SQUEEZE_RATIO = 0.4

        def _stretch(y: np.ndarray, rate: float) -> np.ndarray:
            try:
                return librosa.effects.time_stretch(y.astype(np.float32), rate=rate)
            except Exception as e:
                logger.warning(f"Vocable time-stretch failed ({e}); falling back to raw audio")
                return y

        target_stretch = n_samples / n_orig

        if target_stretch < 1.0:
            stretch_rate = min(1.0 / target_stretch, 1.0 / MIN_SQUEEZE_RATIO)
            out = _stretch(audio, stretch_rate)
            if len(out) >= n_samples:
                return out[:n_samples].astype(np.float32)
            return np.pad(out, (0, n_samples - len(out))).astype(np.float32)

        if target_stretch <= MAX_STRETCH_RATIO:
            stretch_rate = 1.0 / target_stretch
            out = _stretch(audio, stretch_rate)
            if len(out) >= n_samples:
                return out[:n_samples].astype(np.float32)
            return np.pad(out, (0, n_samples - len(out))).astype(np.float32)

        stretched_once = _stretch(audio, 1.0 / MAX_STRETCH_RATIO)
        if len(stretched_once) == 0:
            stretched_once = audio
        if len(stretched_once) >= n_samples:
            return stretched_once[:n_samples].astype(np.float32)

        core_start, core_end = NeuralVocableBank._steady_span(stretched_once, sample_rate)
        join_at = max(core_start + int(0.02 * sample_rate), int(0.2 * sample_rate))
        join_at = min(join_at, len(stretched_once) - 2)
        head = stretched_once[:join_at]
        xf = min(int(0.05 * sample_rate), head.size // 3)
        rest = n_samples - len(head) + xf
        if rest <= 0:
            return head[:n_samples].astype(np.float32)

        core = NeuralVocableBank._steady_core(stretched_once, sample_rate)
        if core.size < 8:
            core = stretched_once
        cf = min(core.size // 4, int(0.06 * sample_rate))
        unit = (NeuralVocableBank._make_loop_safe(core, cf)
                if cf >= 8 else core)
        if unit.size == 0:
            unit = core
        unit = NeuralVocableBank._retune_unit(unit, sample_rate, f0_hz)
        period = (sample_rate / float(f0_hz)) if (f0_hz and f0_hz > 0) else 0.0
        if period >= 2.0 and unit.size > 4 * period:
            want = min(unit.size - 1, int(round((rest + cf) / period) * period))
            chosen = NeuralVocableBank._phase_aligned_loop_length(
                unit, max(want, int(period)), int(round(period * 1.5)))
            unit = unit[:max(int(period), min(chosen, unit.size))]

        n_repeats = max(1, int(np.ceil(rest / max(1, unit.size))))
        body = np.tile(unit, n_repeats)[:rest]

        xf = min(xf, body.size // 3)
        if xf >= 8:
            t = np.linspace(0.0, np.pi / 2.0, xf)
            blend = head[-xf:] * np.cos(t) + body[:xf] * np.sin(t)
            out = np.concatenate([head[:-xf], blend, body[xf:]])
        else:
            out = np.concatenate([head, body])
        if len(out) < n_samples:
            out = np.pad(out, (0, n_samples - len(out)))
        return out[:n_samples].astype(np.float32)
