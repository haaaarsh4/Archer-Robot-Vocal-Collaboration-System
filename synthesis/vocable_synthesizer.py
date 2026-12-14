import numpy as np
import os
from pathlib import Path
from loguru import logger
from config.config_loader import get_config
from synthesis.harmony_engine import HarmonyDecision
from synthesis.accompaniment_modes import AccompanimentMode
import librosa
from scipy.signal import lfilter, butter, iirnotch, iirpeak


def apply_pitch_curve_follow(audio: np.ndarray, sample_rate: int, base_hz: float,
                              pitch_curve_hz: np.ndarray, frame_hop_s: float,
                              max_cents: float = 250.0) -> np.ndarray:
    n = len(audio)
    if n == 0 or pitch_curve_hz.size == 0 or base_hz <= 0:
        return audio
    if pitch_curve_hz.size == 1:
        return audio

    curve_frames = np.asarray(pitch_curve_hz, dtype=np.float64).reshape(-1)
    if curve_frames.size >= 3:
        padded = np.pad(curve_frames, (1, 1), mode="edge")
        curve_frames = np.median(
            np.stack([padded[:-2], padded[1:-1], padded[2:]]), axis=0
        )
    if curve_frames.size >= 2:
        alpha = 1.0 - np.exp(-2.0 * np.pi * 12.0 * frame_hop_s)
        smoothed = np.empty_like(curve_frames)
        acc = curve_frames[0]
        for k, value in enumerate(curve_frames):
            acc += alpha * (value - acc)
            smoothed[k] = acc
        curve_frames = smoothed

    frame_times = (np.arange(curve_frames.size) + 0.5) * frame_hop_s
    sample_times = np.arange(n) / float(sample_rate)
    curve = np.interp(sample_times, frame_times, curve_frames,
                       left=curve_frames[0], right=curve_frames[-1])

    cents_offset = 1200.0 * np.log2(np.clip(curve, 1e-6, None) / base_hz)
    cents_offset = np.clip(cents_offset, -max_cents, max_cents)
    ratio = 2.0 ** (cents_offset / 1200.0)

    warped_pos = np.cumsum(ratio)
    warped_pos -= warped_pos[0]

    need = int(np.ceil(warped_pos[-1] - (n - 1)))
    source = audio
    if need > 0:
        tail_len = max(1, min(n, int(0.05 * sample_rate)))
        tail = np.asarray(audio[-tail_len:], dtype=np.float64)
        reps = int(np.ceil(need / tail_len)) + 1
        source = np.concatenate([np.asarray(audio, dtype=np.float64), np.tile(tail, reps)])
    warped_pos = np.clip(warped_pos, 0, len(source) - 1)

    followed = _catmull_rom_read(source, warped_pos)[:n]
    if followed.size < n:
        followed = np.pad(followed, (0, n - followed.size))
    return followed.astype(np.float32)

def _catmull_rom_read(audio: np.ndarray, pos: np.ndarray) -> np.ndarray:
    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    n = x.size
    if n < 4:
        return np.interp(pos, np.arange(n), x).astype(np.float32)
    i = np.floor(pos).astype(np.int64)
    t = pos - i
    i0 = np.clip(i - 1, 0, n - 1)
    i1 = np.clip(i, 0, n - 1)
    i2 = np.clip(i + 1, 0, n - 1)
    i3 = np.clip(i + 2, 0, n - 1)
    p0, p1, p2, p3 = x[i0], x[i1], x[i2], x[i3]
    t2 = t * t
    t3 = t2 * t
    out = 0.5 * ((2.0 * p1)
                 + (-p0 + p2) * t
                 + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                 + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3)
    return out

def apply_amplitude_curve_follow(audio: np.ndarray, sample_rate: int,
                                  amplitude_curve: np.ndarray, frame_hop_s: float,
                                  min_gain: float = 0.15, max_gain: float = 1.6,
                                  attack_ms: float = 15.0, release_ms: float = 45.0) -> np.ndarray:
    n = len(audio)
    if n == 0 or amplitude_curve.size == 0:
        return audio
    if amplitude_curve.size == 1:
        return audio

    voiced = amplitude_curve[amplitude_curve > 0]
    reference = float(np.median(voiced)) if voiced.size else 0.0
    if reference <= 1e-9:
        return audio

    frame_gain = np.clip(amplitude_curve / reference, min_gain, max_gain)

    attack_coeff = float(np.exp(-frame_hop_s / max(1e-4, attack_ms / 1000.0)))
    release_coeff = float(np.exp(-frame_hop_s / max(1e-4, release_ms / 1000.0)))
    smoothed = np.empty_like(frame_gain)
    level = float(frame_gain[0])
    for i in range(len(frame_gain)):
        target = float(frame_gain[i])
        coeff = attack_coeff if target > level else release_coeff
        level = coeff * level + (1.0 - coeff) * target
        smoothed[i] = level
    frame_gain = smoothed

    frame_times = (np.arange(len(frame_gain)) + 0.5) * frame_hop_s
    sample_times = np.arange(n) / float(sample_rate)
    gain = np.interp(sample_times, frame_times, frame_gain,
                      left=frame_gain[0], right=frame_gain[-1])

    return (audio * gain).astype(np.float32)

class VocableSynthesizer:
    def __init__(self):
        cfg = get_config()
        self.engine = cfg["synthesis"]["engine"]
        self.sample_rate = cfg["audio"]["sample_rate"]
        self.crossfade_ms = cfg["synthesis"]["crossfade_ms"]
        self.ddsp_model_path = cfg["synthesis"]["ddsp_model_path"]
        self.vocable_set = cfg["synthesis"]["vocable_set"]
        self.volume = cfg["output"]["volume"]

        self._ddsp_model = None
        self._wavetable_samples: dict[str, np.ndarray] = {}
        self._neural_bank = None
        self._warned_unknown_vocables: set = set()

        self._crossfade_samples = int(self.crossfade_ms * self.sample_rate / 1000)
        self._prev_audio: np.ndarray | None = None
        self._prev_vocable: str | None = None
        self._identity_crossfade_samples = max(
            self._crossfade_samples, int(cfg["synthesis"].get("vocable_change_crossfade_ms", 90) * self.sample_rate / 1000)
        )

        self._max_voice_layers = 12

        self._rng = np.random.default_rng()

        self._locked_ensemble_params: tuple | None = None
        self._locked_note_key: tuple | None = None

        self._octave_shift_semitones = 0.0

        self._init_engine()

    def set_octave_shift(self, semitones: float):
        self._octave_shift_semitones = float(semitones)

    def get_vocable_brightness_map(self) -> dict[str, float] | None:
        if self.engine != "neural_wavetable" or self._neural_bank is None:
            return None
        try:
            brightness_map = self._neural_bank.vocable_brightness_map()
        except Exception as e:
            logger.warning(f"Could not read vocable brightness map: {e}")
            return None
        return brightness_map or None

    def _init_engine(self):
        if self.engine == "ddsp":
            self._load_ddsp_model()
        elif self.engine == "wavetable":
            self._load_wavetable_samples()
        elif self.engine == "neural_wavetable":
            self._load_neural_bank()
            if self._neural_bank is not None and self._neural_bank.available:
                try:
                    cfg = get_config()
                    fmin = cfg["pitch"]["min_frequency"]
                    fmax = cfg["pitch"]["max_frequency"]
                    self._neural_bank.prewarm_range(fmin, fmax)
                    logger.info(f"Neural vocable bank prewarmed from {fmin}Hz to {fmax}Hz")
                except Exception as e:
                    logger.warning(f"Neural vocable bank prewarm failed: {e}, will warm up lazily on first notes")
        logger.info(f"Vocable synthesizer engine: {self.engine}")

    def _load_ddsp_model(self):
        try:
            from synthesis.ddsp_synthesizer import DDSPVocoder
            if os.path.exists(self.ddsp_model_path):
                self._ddsp_model = DDSPVocoder(self.ddsp_model_path, self.sample_rate)
                logger.info(f"DDSP model loaded from {self.ddsp_model_path}")
            else:
                logger.error(f"DDSP model not found at {self.ddsp_model_path}")
        except Exception as e:
            logger.error(f"DDSP model load error: {e}")

    def _load_neural_bank(self):
        try:
            from synthesis.neural_vocable_bank import NeuralVocableBank
        except ImportError as e:
            logger.error(
                f"neural_wavetable engine selected but neural_vocable_bank.py couldn't "
                f"be imported ({e}). Singing is DISABLED (silent) until this is fixed, "
                "not substituting a different-sounding synth engine."
            )
            return

        samples_dir = Path(__file__).parent / "samples" / "neural"
        self._neural_bank = NeuralVocableBank(samples_dir, self.sample_rate)

        if not self._neural_bank.available:
            logger.error(
                "neural_wavetable engine selected but no converted samples were found "
                f"at {samples_dir}. Run synthesis/build_vocable_bank.py first (see its "
                "docstring). Singing is DISABLED (silent) until this is fixed, not "
                "substituting a different-sounding synth engine."
            )
            self._neural_bank = None

    def _load_wavetable_samples(self):
        try:
            samples_dir = Path(__file__).parent / "samples"
            if not samples_dir.exists():
                logger.error(
                    f"No samples directory at {samples_dir}. Add WAV files named "
                    "aah.wav, ooo.wav, mmm.wav, hey.wav to synthesis/samples/ for "
                    "wavetable mode. Singing is DISABLED (silent) until this is fixed "
                    ", not substituting a different-sounding synth engine."
                )
                return

            for vocable in self.vocable_set:
                path = samples_dir / f"{vocable}.wav"
                if path.exists():
                    audio, _ = librosa.load(str(path), sr=self.sample_rate, mono=True)
                    self._wavetable_samples[vocable] = audio
                    logger.info(f"Loaded sample: {vocable}.wav ({len(audio)} samples)")
                else:
                    logger.warning(f"Sample not found: {path}")

            if not self._wavetable_samples:
                logger.error(
                    "No wavetable samples loaded. Singing is DISABLED (silent) until "
                    "this is fixed, not substituting a different-sounding synth engine."
                )

        except Exception as e:
            logger.error(
                f"Wavetable load error: {e}. Singing is DISABLED (silent) until this "
                "is fixed, not substituting a different-sounding synth engine."
            )

    def synthesize(self, decision, blocking: bool = False, legato: bool = False, apply_crossfade: bool = True):
        if decision.action == "rest" or decision.target_hz <= 0:
            n_samples = int(0.1 * self.sample_rate)
            return np.zeros(n_samples, dtype=np.float32)

        n_samples = int(decision.duration_s * self.sample_rate)
        if n_samples <= 0:
            return np.zeros(1024, dtype=np.float32)

        if getattr(decision, "mode", None) == AccompanimentMode.HUM:
            return self._render_hum(decision, n_samples, legato=legato,
                                    apply_crossfade=apply_crossfade)

        num_voices = max(1, int(getattr(decision, "num_voices", 1)))

        if num_voices <= 1:
            audio = self._render_voice(decision, n_samples, voice_index=0,
                                        f0_hz=decision.target_hz, formant_scale=1.0,
                                        blocking=blocking)
        else:
            audio = self._render_ensemble(decision, n_samples, num_voices,
                                        blocking=blocking, legato=legato)

        audio = self._apply_envelope(audio, legato=legato)
        audio = self._apply_phoneme_shaping(audio, decision)

        reverb_amount = float(getattr(decision, "reverb_amount", 0.08))
        if reverb_amount > 0:
            audio = self._apply_reverb(audio, reverb_amount)

        audio = audio * self.volume
        audio = np.tanh(audio * 1.15) / np.tanh(1.15)

        level_trim_db = float(getattr(decision, "level_trim_db", 0.0) or 0.0)
        if level_trim_db:
            audio = audio * (10.0 ** (level_trim_db / 20.0))

        if apply_crossfade:
            audio = self._crossfade(audio, vocable=getattr(decision, "vocable", None))
            self._prev_audio = audio
            self._prev_vocable = getattr(decision, "vocable", None)

        return audio.astype(np.float32)

    def _render_hum(self, decision, n_samples: int, legato: bool = False,
                    apply_crossfade: bool = True) -> np.ndarray:
        from synthesis.hum_voice import HumConfig, synthesize_hum_note

        cfg = getattr(self, "_hum_cfg", None)
        if cfg is None:
            cfg = HumConfig.from_config()
            self._hum_cfg = cfg
        target = float(decision.target_hz)
        prev = None if legato else getattr(self, "_prev_hum_hz", None)
        sustain = str(getattr(decision, "action", "")).lower() == "sustain"
        cont = legato or sustain
        state = getattr(self, "_hum_state", None)
        if state is None or not cont:
            state = {}
            self._hum_state = state
        audio = synthesize_hum_note(target, n_samples, self.sample_rate, cfg=cfg,
                                    prev_hz=prev, legato=legato, state=state, hold=cont)
        self._prev_hum_hz = target
        audio = (np.asarray(audio, dtype=np.float32) * self.volume).astype(np.float32)
        if apply_crossfade:
            if not cont:
                audio = self._crossfade(audio, vocable="__hum__")
            self._prev_audio = audio
            self._prev_vocable = "__hum__"
        return audio.astype(np.float32)

    def synthesize_stems(self, decision, blocking: bool = False, legato: bool = False,
                          apply_crossfade: bool = False) -> list[np.ndarray]:
        if decision.action == "rest" or decision.target_hz <= 0:
            return [np.zeros(int(0.1 * self.sample_rate), dtype=np.float32)]

        n_samples = int(decision.duration_s * self.sample_rate)
        if n_samples <= 0:
            return [np.zeros(1024, dtype=np.float32)]

        if getattr(decision, "mode", None) == AccompanimentMode.HUM:
            return [self._render_hum(decision, n_samples, legato=legato,
                                     apply_crossfade=apply_crossfade)]

        num_voices = max(1, int(getattr(decision, "num_voices", 1)))
        raw = self._ensemble_stems(decision, n_samples, num_voices, blocking=blocking,
                                   legato=legato)

        mix = np.zeros(n_samples, dtype=np.float64)
        for stem in raw:
            mix += stem
        peak = float(np.max(np.abs(mix))) if mix.size else 0.0
        target_peak = min(0.98, 0.82 + 0.025 * num_voices)
        scale = (target_peak / peak) if peak > 0 else 1.0

        reverb_amount = float(getattr(decision, "reverb_amount", 0.08))
        level_trim_db = float(getattr(decision, "level_trim_db", 0.0) or 0.0)
        trim = 10.0 ** (level_trim_db / 20.0) if level_trim_db else 1.0

        out: list[np.ndarray] = []
        for stem in raw:
            audio = np.asarray(stem, dtype=np.float64) * scale
            audio = self._apply_envelope(audio, legato=legato)
            audio = self._apply_phoneme_shaping(audio, decision, normalize=False)
            if reverb_amount > 0:
                audio = self._apply_reverb(audio, reverb_amount, normalize=False)
            audio = audio * self.volume
            audio = np.tanh(audio * 1.15) / np.tanh(1.15)
            if trim != 1.0:
                audio = audio * trim
            out.append(np.asarray(audio, dtype=np.float32))

        if apply_crossfade and out:
            out = [self._crossfade(s, vocable=getattr(decision, "vocable", None)) for s in out]
            self._prev_audio = np.sum(out, axis=0)
            self._prev_vocable = getattr(decision, "vocable", None)
        return out

    def _render_ensemble(self, decision, n_samples: int, num_voices: int,
                        blocking: bool = False, legato: bool = False) -> np.ndarray:
        stems = self._ensemble_stems(decision, n_samples, num_voices, blocking=blocking,
                                     legato=legato)
        mix = np.zeros(n_samples, dtype=np.float64)
        for voice in stems:
            mix += voice
        peak = np.max(np.abs(mix))
        if peak > 0:
            target_peak = min(0.98, 0.82 + 0.025 * num_voices)
            mix = mix / peak * target_peak
        return mix.astype(np.float64)

    def _ensemble_stems(self, decision, n_samples: int, num_voices: int,
                        blocking: bool = False, legato: bool = False) -> list[np.ndarray]:
        detune_spread = float(getattr(decision, "detune_spread_cents", 10.0))
        jitter_ms = float(getattr(decision, "timing_jitter_ms", 15.0))
        formant_spread = float(getattr(decision, "formant_spread", 0.1))
        max_jitter_samples = int(jitter_ms * self.sample_rate / 1000)

        note_key = (round(float(decision.target_hz), 3), decision.vocable, num_voices,
                    round(detune_spread, 2), round(jitter_ms, 2), round(formant_spread, 3))

        if legato and self._locked_ensemble_params is not None and self._locked_note_key == note_key:
            detune_offsets, jitter_shifts, formant_scales = self._locked_ensemble_params
        else:
            if num_voices == 1:
                detune_offsets = np.array([0.0])
            else:
                base = np.linspace(-detune_spread, detune_spread, num_voices)
                detune_offsets = base + self._rng.normal(0, detune_spread * 0.15, num_voices)
                detune_offsets[0] = 0.0

            jitter_shifts = np.zeros(num_voices, dtype=int)
            if max_jitter_samples > 0:
                for i in range(1, num_voices):
                    jitter_shifts[i] = int(self._rng.integers(-max_jitter_samples, max_jitter_samples + 1))

            formant_scales = np.ones(num_voices)
            for i in range(1, num_voices):
                formant_scales[i] = 1.0 + self._rng.uniform(-1, 1) * formant_spread

            self._locked_ensemble_params = (detune_offsets, jitter_shifts, formant_scales)
            self._locked_note_key = note_key

        stems: list[np.ndarray] = []
        for i in range(num_voices):
            cents = float(detune_offsets[i])
            f0 = decision.target_hz * (2 ** (cents / 1200.0))
            f_scale = float(formant_scales[i])

            voice = self._render_voice(decision, n_samples, voice_index=i,
                                        f0_hz=f0, formant_scale=f_scale,
                                        blocking=blocking)

            voice = np.asarray(voice, dtype=np.float64).reshape(-1)
            if voice.size != n_samples:
                if voice.size > n_samples:
                    voice = voice[:n_samples]
                else:
                    voice = np.pad(voice, (0, n_samples - voice.size))

            shift = int(jitter_shifts[i])
            if shift != 0:
                voice = self._shift_samples(voice, shift)

            gain = 1.0 / (1.0 + 0.12 * abs(cents) / max(detune_spread, 1.0))
            stems.append(voice * gain)
        return stems

    def _shift_samples(self, audio: np.ndarray, shift: int) -> np.ndarray:
        if shift == 0:
            return audio
        out = np.zeros_like(audio)
        if shift > 0:
            out[shift:] = audio[:len(audio) - shift]
        else:
            out[:shift] = audio[-shift:]
        return out

    def _render_voice(self, decision, n_samples: int, voice_index: int,
                    f0_hz: float, formant_scale: float,
                    blocking: bool = False) -> np.ndarray:
        shifted_f0 = f0_hz

        if self.engine == "neural_wavetable":
            if self._neural_bank is None:
                return np.zeros(n_samples, dtype=np.float32)

            hold = (getattr(decision, "action", "") == "sustain"
                    or decision.mode == AccompanimentMode.DRONE)
            if blocking:
                audio = self._neural_bank.get_blocking(decision.vocable, shifted_f0, n_samples, hold=hold)
            else:
                audio = self._neural_bank.get(decision.vocable, shifted_f0, n_samples, hold=hold)

            if audio is not None:
                return audio

            return np.zeros(n_samples, dtype=np.float32)

        if self.engine == "wavetable":
            if not self._wavetable_samples:
                if "__no_wavetable__" not in self._warned_unknown_vocables:
                    self._warned_unknown_vocables.add("__no_wavetable__")
                    logger.error(
                        "wavetable engine has no samples loaded, singing is silent "
                        "until this is fixed (see the startup error above)."
                    )
                return np.zeros(n_samples, dtype=np.float32)
            return self._synthesize_wavetable(decision, n_samples, shifted_f0)

        if self.engine == "ddsp":
            if self._ddsp_model is None:
                if "__no_ddsp_model__" not in self._warned_unknown_vocables:
                    self._warned_unknown_vocables.add("__no_ddsp_model__")
                    logger.error(
                        "ddsp engine has no model loaded, singing is silent until "
                        "this is fixed (see the startup error above)."
                    )
                return np.zeros(n_samples, dtype=np.float32)
            try:
                return self._ddsp_model.synthesize(decision, n_samples, shifted_f0)
            except Exception as e:
                if "__ddsp_error__" not in self._warned_unknown_vocables:
                    self._warned_unknown_vocables.add("__ddsp_error__")
                    logger.error(f"DDSP synthesis failed: {e}, resting this note "
                                 "instead of substituting a different-sounding synth voice.")
                return np.zeros(n_samples, dtype=np.float32)

        logger.error(
            f"synthesis.engine={self.engine!r} isn't a recognized engine "
            "(expected neural_wavetable, wavetable, or ddsp), singing is silent."
        )
        return np.zeros(n_samples, dtype=np.float32)

    def _synthesize_wavetable(self, decision, n_samples, f0_hz):
        try:
            sample = self._wavetable_samples.get(
                decision.vocable,
                next(iter(self._wavetable_samples.values()))
            )

            f0_orig, _, _ = librosa.pyin(
                sample, fmin=60, fmax=800, sr=self.sample_rate
            )
            f0_orig_mean = float(np.nanmedian(f0_orig)) if f0_orig is not None else 220.0

            n_steps = 12 * np.log2(f0_hz / f0_orig_mean)

            shifted = librosa.effects.pitch_shift(
                sample, sr=self.sample_rate, n_steps=float(n_steps)
            )

            if len(shifted) < n_samples:
                repeats = int(np.ceil(n_samples / len(shifted)))
                shifted = np.tile(shifted, repeats)
            audio = shifted[:n_samples]

            return audio.astype(np.float32)

        except Exception as e:
            logger.error(f"Wavetable synthesis error: {e}, resting this note")
            return np.zeros(n_samples, dtype=np.float32)

    def _apply_envelope(self, audio, legato: bool = False):
        envelope = np.ones(len(audio))

        if legato:
            declick_samples = min(int(0.002 * self.sample_rate), len(audio) // 4)
            if declick_samples > 0:
                envelope[:declick_samples] = np.linspace(0, 1, declick_samples)
                envelope[-declick_samples:] = np.linspace(1, 0, declick_samples)
            return audio * envelope

        attack_samples = min(int(0.01 * self.sample_rate), len(audio) // 4)
        release_samples = min(int(0.03 * self.sample_rate), len(audio) // 4)

        envelope[:attack_samples] = np.linspace(0, 1, attack_samples)
        envelope[-release_samples:] = np.linspace(1, 0, release_samples)

        return audio * envelope

    _TARGET_NOTE_RMS = 0.165
    _PEAK_CEILING = 0.98

    def _match_note_level(self, audio):
        x = np.asarray(audio, dtype=np.float64).reshape(-1)
        if x.size < 256:
            return audio
        frame = 2048
        if x.size >= 2 * frame:
            frames = np.lib.stride_tricks.sliding_window_view(x, frame)[:: frame // 2]
            frame_rms = np.sqrt(np.mean(frames * frames, axis=1))
            loudest = float(np.max(frame_rms)) if frame_rms.size else 0.0
            if loudest > 1e-9:
                active = frame_rms[frame_rms >= 0.25 * loudest]
                rms = float(np.sqrt(np.mean(active * active))) if active.size else loudest
            else:
                rms = 0.0
        else:
            rms = float(np.sqrt(np.mean(x * x)))
        if rms < 1e-6:
            return audio
        gain = self._TARGET_NOTE_RMS / rms
        peak = float(np.max(np.abs(x))) * gain
        if peak > self._PEAK_CEILING:
            gain *= self._PEAK_CEILING / peak
        return (x * gain).astype(np.float32)

    def _apply_phoneme_shaping(self, audio, decision, normalize: bool = True):
        try:
            if decision.brightness > 0.55:
                gain_db = (decision.brightness - 0.55) * 10.0
                audio = self._high_shelf(audio, corner_hz=3200.0, gain_db=gain_db)
            elif decision.brightness < 0.45:
                gain_db = (decision.brightness - 0.45) * 10.0
                audio = self._high_shelf(audio, corner_hz=3200.0, gain_db=gain_db)

            if abs(decision.vowel_color - 0.5) > 0.05:
                formant_hz = 2400.0 - decision.vowel_color * 1500.0
                depth = min(1.0, (abs(decision.vowel_color - 0.5) - 0.05) / 0.45) * 0.55
                b_formant, a_formant = iirpeak(formant_hz, 3.0, fs=self.sample_rate)
                formant_shaped = lfilter(b_formant, a_formant, audio)
                audio = audio * (1 - depth) + formant_shaped * depth

            if decision.nasality > 0.3:
                notch_freq = 1000.0
                q = 4.0
                depth = decision.nasality * 0.6
                b_notch, a_notch = iirnotch(notch_freq, q, fs=self.sample_rate)
                notched = lfilter(b_notch, a_notch, audio)
                audio = audio * (1 - depth) + notched * depth

                b_peak, a_peak = iirpeak(250.0, 2.0, fs=self.sample_rate)
                nasal_boost = lfilter(b_peak, a_peak, audio)
                audio = audio * (1 - depth * 0.3) + nasal_boost * (depth * 0.3)

            if normalize:
                audio = self._match_note_level(audio)

            return audio

        except Exception as e:
            logger.error(f"Phoneme shaping error: {e}")
            return audio

    def _high_shelf(self, audio: np.ndarray, corner_hz: float, gain_db: float) -> np.ndarray:
        if gain_db == 0:
            return audio
        try:
            A = 10 ** (gain_db / 40.0)
            w0 = 2 * np.pi * corner_hz / self.sample_rate
            alpha = np.sin(w0) / 2 * np.sqrt((A + 1 / A) * (1 / 0.9 - 1) + 2)
            cos_w0 = np.cos(w0)
            sqrt_A = np.sqrt(A)

            b0 = A * ((A + 1) + (A - 1) * cos_w0 + 2 * sqrt_A * alpha)
            b1 = -2 * A * ((A - 1) + (A + 1) * cos_w0)
            b2 = A * ((A + 1) + (A - 1) * cos_w0 - 2 * sqrt_A * alpha)
            a0 = (A + 1) - (A - 1) * cos_w0 + 2 * sqrt_A * alpha
            a1 = 2 * ((A - 1) - (A + 1) * cos_w0)
            a2 = (A + 1) - (A - 1) * cos_w0 - 2 * sqrt_A * alpha

            b = np.array([b0, b1, b2]) / a0
            a = np.array([a0, a1, a2]) / a0
            return lfilter(b, a, audio)
        except Exception as e:
            logger.error(f"High-shelf filter error: {e}")
            return audio

    _COMB_DELAYS_MS   = (29.7, 37.1, 41.4, 43.7)
    _COMB_FEEDBACK    = (0.805, 0.827, 0.783, 0.764)
    _ALLPASS_DELAYS_MS = (5.0, 1.7)
    _ALLPASS_FEEDBACK  = 0.7

    def _comb_filter(self, signal: np.ndarray, delay_samples: int, feedback: float) -> np.ndarray:
        if delay_samples < 1 or delay_samples >= len(signal):
            return signal
        a = np.zeros(delay_samples + 1)
        a[0] = 1.0
        a[delay_samples] = -feedback
        return lfilter([1.0], a, signal)

    def _allpass_filter(self, signal: np.ndarray, delay_samples: int, feedback: float) -> np.ndarray:
        if delay_samples < 1 or delay_samples >= len(signal):
            return signal
        b = np.zeros(delay_samples + 1)
        b[0] = -feedback
        b[delay_samples] = 1.0
        a = np.zeros(delay_samples + 1)
        a[0] = 1.0
        a[delay_samples] = -feedback
        return lfilter(b, a, signal)

    def _apply_reverb(self, audio: np.ndarray, wet_amount: float,
                       normalize: bool = True) -> np.ndarray:
        if wet_amount <= 0 or len(audio) < 64:
            return audio
        try:
            wet = np.zeros_like(audio, dtype=np.float64)
            for delay_ms, fb in zip(self._COMB_DELAYS_MS, self._COMB_FEEDBACK):
                d = int(delay_ms * self.sample_rate / 1000)
                wet += self._comb_filter(audio, d, fb)
            wet /= len(self._COMB_DELAYS_MS)

            for delay_ms in self._ALLPASS_DELAYS_MS:
                d = int(delay_ms * self.sample_rate / 1000)
                wet = self._allpass_filter(wet, d, self._ALLPASS_FEEDBACK)

            if normalize:
                dry_rms = float(np.sqrt(np.mean(np.asarray(audio, dtype=np.float64) ** 2)))
                wet_rms = float(np.sqrt(np.mean(wet * wet)))
                if wet_rms > 1e-9:
                    wet *= dry_rms / wet_rms

            wet_amount = float(np.clip(wet_amount, 0.0, 1.0))
            return audio * (1 - wet_amount) + wet * wet_amount
        except Exception as e:
            logger.error(f"Reverb error: {e}, returning dry signal")
            return audio

    def _crossfade(self, new_audio: np.ndarray, vocable: str | None = None) -> np.ndarray:
        if self._prev_audio is None:
            return new_audio

        identity_changed = (
            vocable is not None and self._prev_vocable is not None and vocable != self._prev_vocable
        )
        cf = self._identity_crossfade_samples if identity_changed else self._crossfade_samples

        if len(new_audio) < cf:
            cf = len(new_audio)
        if cf <= 0:
            return new_audio

        prev_tail = self._prev_audio[-cf:] if len(self._prev_audio) >= cf else self._prev_audio
        overlap_len = min(cf, len(prev_tail), len(new_audio))
        if overlap_len <= 0:
            return new_audio

        if identity_changed:
            t = np.linspace(0, np.pi / 2, overlap_len)
            fade_in = np.sin(t)
            fade_out = np.cos(t)
        else:
            fade_in = np.linspace(0, 1, overlap_len)
            fade_out = np.linspace(1, 0, overlap_len)

        new_audio = new_audio.copy()
        new_audio[:overlap_len] = (
            new_audio[:overlap_len] * fade_in
            + prev_tail[:overlap_len] * fade_out
        )
        return new_audio
