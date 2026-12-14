import time
import random
import collections
from dataclasses import dataclass
from typing import Optional

import numpy as np
from loguru import logger

from config.config_loader import get_config
from analysis.phonetic_analysis import PhonemeProfile
from core.protocol_guard import ProtocolGuard
from synthesis.accompaniment_modes import (
    AccompanimentMode,
    ModeProposal,
    MusicalContext,
    ModeFunctions,
    AccompanimentModeSelector,
    VoiceTexture,
    TextureParams,
    DEFAULT_TEXTURE,
)
import librosa


@dataclass
class HarmonyDecision:
    target_hz  : float
    vocable    : str
    duration_s : float
    vowel_color: float
    nasality   : float
    brightness : float
    action     : str
    mode       : AccompanimentMode
    mode_note  : str = ""
    texture         : str   = "solo"
    num_voices      : int   = 1
    detune_spread_cents: float = 0.0
    timing_jitter_ms: float = 0.0
    formant_spread   : float = 0.0
    reverb_amount    : float = 0.08
    level_trim_db    : float = 0.0

class HarmonyEngine:
    INTERVALS = {
        "unison": 0,
        "third":  4,
        "fifth":  7,
        "octave": 12,
    }

    MAJOR_SCALE = [0, 2, 4, 5, 7, 9, 11]
    MINOR_SCALE = [0, 2, 3, 5, 7, 8, 10]

    def __init__(self):
        cfg = get_config()
        harmony_cfg = cfg["harmony"]
        self.detune_cents = harmony_cfg["detune_cents"]
        self.scale_lock = harmony_cfg["scale_lock"]
        self.sample_rate = cfg["audio"]["sample_rate"]

        self.protocol = ProtocolGuard(cfg)

        self.mode_selector = AccompanimentModeSelector(cfg)
        self.mode_functions = ModeFunctions(cfg)
        self.ctx = MusicalContext()
        self.ctx.phrase_gap_s = float((cfg.get("modes", {}) or {}).get("drone_phrase_gap_s", 0.35))
        self._fusion_third_semitones = harmony_cfg.get("fusion_third_semitones", 4)

        self.texture_params = TextureParams(cfg)
        self._texture_override: Optional[VoiceTexture] = None

        synth_cfg = cfg.get("synthesis", {})
        self._vocable_common = synth_cfg.get("vocable_set", ["aah", "ooo", "mmm", "hey"])
        self._timbral_detune_cents = float(synth_cfg.get("timbral_detune_cents", 6.0))
        self._drone_detune_cents = float(synth_cfg.get("drone_detune_cents", 3.0))
        _contour_brightness_default = float(synth_cfg.get("contour_brightness_amount", 0.45))
        _contour_vowel_color_default = float(synth_cfg.get("contour_vowel_color_amount", 0.45))
        self._contour_brightness_amount_up = _contour_brightness_default
        self._contour_brightness_amount_down = _contour_brightness_default
        self._contour_vowel_color_amount_up = _contour_vowel_color_default
        self._contour_vowel_color_amount_down = _contour_vowel_color_default
        self._contour_baseline_brightness_shift = float(synth_cfg.get("contour_baseline_brightness_shift", 0.18))
        self._default_vocable_name = next(
            (v for v in self._vocable_common if "oh" in v.lower()),
            (self._vocable_common[0] if self._vocable_common else "aah"),
        )
        self._drone_vocable_name = synth_cfg.get("drone_vocable", self._default_vocable_name)
        self._vocable_rare = synth_cfg.get("vocable_rare_set", [])
        self._vocable_rare_chance = float(synth_cfg.get("vocable_rare_chance", 0.0))
        self._locked_vocable: str | None = None

        self._vocable_max_notes_per_word = int(synth_cfg.get("vocable_max_notes_per_word", 8))
        self._notes_since_vocable_change: int = 0
        self._last_used_vocable: str | None = None
        self._vocable_rng = np.random.default_rng()
        self._vocable_override: str | None = None

        self._pitch_history: collections.deque = collections.deque(maxlen=256)
        self._current_key_root: int = 0
        self._current_scale: list = self.MAJOR_SCALE

        self._key_infer_counter: int = 0
        self._key_update_interval: int = 43

        self._current_decision: HarmonyDecision | None = None
        self._frames_on_current_note: int = 0
        self._max_frames_per_note: int = 200

        self._pending_note_hz: float | None = None
        self._pending_note_frames: int = 0

        self._last_good_hz: float | None = None
        self._default_start_hz: float = 220.0

        self._manual_override = False
        self._current_interval: str = "fifth"

        self._forced_mode: AccompanimentMode | None = None

        self._synthesizer = None

        self._t0 = time.monotonic()

        logger.info(
            f"HarmonyEngine ready, default_mode={self.mode_selector.default_mode.value}, "
            f"protocol_enabled={self.protocol.enabled}, fusion_mode={self.mode_selector.fusion_mode}"
        )

    def set_synthesizer(self, synthesizer):
        self._synthesizer = synthesizer

    def set_octave_shift(self, semitones: float):
        if self._synthesizer is not None:
            self._synthesizer.set_octave_shift(semitones)
        else:
            logger.warning("Cannot set octave shift: synthesizer not initialized")

    def decide(
        self,
        archer_hz: float | None,
        phrase_state: str,
        tempo_bpm: float,
        phoneme_profile: PhonemeProfile,
    ) -> HarmonyDecision:
        now_s = time.monotonic() - self._t0
        beat_duration_s = (60.0 / tempo_bpm) if tempo_bpm > 0 else 0.5
        phrase_just_ended = phrase_state == "phrase_end"

        if archer_hz:
            self._last_good_hz = archer_hz
            self._pitch_history.append(archer_hz)
            self._key_infer_counter += 1
            if self._key_infer_counter >= self._key_update_interval:
                self._key_infer_counter = 0
                self._infer_key()
        elif phrase_state == "singing" and self._last_good_hz is not None:
            archer_hz = self._last_good_hz
        elif phrase_state == "singing":
            archer_hz = self._default_start_hz

        key_root_hz = self._key_root_hz()

        octave_shift = 0.0
        if self._synthesizer is not None:
            octave_shift = self._synthesizer._octave_shift_semitones

        self.ctx.update(
            archer_hz=archer_hz,
            now_s=now_s,
            beat_duration_s=beat_duration_s,
            key_root_hz=key_root_hz,
            phrase_just_ended=phrase_just_ended,
            octave_shift_semitones=octave_shift,
        )

        is_protocol_sensitive = (
            phoneme_profile is not None
            and phoneme_profile.detected_class in self.protocol.sensitive_phoneme_classes
        )

        if self._manual_override:
            proposal = self._manual_proposal(archer_hz)
            mode = AccompanimentMode.UNISON
        elif self._forced_mode is not None:
            if not self.protocol.enabled or is_protocol_sensitive:
                mode = AccompanimentMode.SILENT
                proposal = self.mode_functions.silent(
                    "protocol is off or the current phoneme is protocol-sensitive"
                )
            else:
                mode = self._forced_mode
                proposal = self._invoke_mode(mode, self.ctx)
        else:
            mode = self.mode_selector.select(
                protocol_enabled=self.protocol.enabled,
                is_protocol_sensitive=is_protocol_sensitive,
                archer_hz=archer_hz,
                phrase_state=phrase_state,
                phrase_just_ended=phrase_just_ended,
                tempo_bpm=tempo_bpm,
                frames_on_current_note=self._frames_on_current_note,
            )
            proposal = self._invoke_mode(mode, self.ctx)

        target_hz = self._finalize_pitch(proposal, mode)

        if target_hz is not None and target_hz > 0 and self._synthesizer is not None:
            octave_shift = self._synthesizer._octave_shift_semitones
            if octave_shift != 0:
                target_hz = target_hz * (2 ** (octave_shift / 12.0))

        duration = min(max(proposal.hold_beats, 0.25) * beat_duration_s, 4.0)

        action = self._resolve_action(proposal, target_hz)

        if action == "sing":
            if mode == AccompanimentMode.DRONE:
                self._locked_vocable = self._drone_vocable_name
                self._notes_since_vocable_change = 0
            elif self._last_good_hz is None:
                self._locked_vocable = self._default_vocable_name
                self._notes_since_vocable_change = 0
            else:
                self._notes_since_vocable_change += 1
                is_new_phrase = self._locked_vocable is None
                word_overstayed = self._notes_since_vocable_change > self._vocable_max_notes_per_word
                if is_new_phrase or word_overstayed:
                    self._locked_vocable = self._choose_vocable(phoneme_profile)
                    self._notes_since_vocable_change = 0
        elif action == "rest":
            self._locked_vocable = None
            self._notes_since_vocable_change = 0
        vocable = self._locked_vocable or self._choose_vocable(phoneme_profile)

        influence = getattr(phoneme_profile, "influence", 0.0) or 0.0
        vowel_color = 0.5 * (1 - influence) + phoneme_profile.vowel_color * influence
        nasality    = phoneme_profile.nasality * influence
        brightness  = 0.5 * (1 - influence) + phoneme_profile.brightness * influence

        texture = self._texture_override or DEFAULT_TEXTURE.get(mode, VoiceTexture.SOLO)
        layer = self.texture_params.get(texture)

        num_voices = layer.num_voices
        detune_spread_cents = layer.detune_spread_cents
        timing_jitter_ms = layer.timing_jitter_ms
        formant_spread = layer.formant_spread
        reverb_amount = layer.reverb_amount

        if mode == AccompanimentMode.TIMBRAL:
            num_voices = max(2, num_voices)
            detune_spread_cents = self._timbral_detune_cents
            timing_jitter_ms = min(timing_jitter_ms, 6.0)
            formant_spread = max(formant_spread, 0.08)
            reverb_amount = max(reverb_amount, 0.12)

        if mode == AccompanimentMode.DRONE:
            num_voices = max(2, num_voices)
            detune_spread_cents = self._drone_detune_cents
            timing_jitter_ms = min(timing_jitter_ms, 4.0)
            formant_spread = min(formant_spread, 0.06)
            reverb_amount = max(reverb_amount, 0.18)

        if mode == AccompanimentMode.CONTOUR:
            lean = self.mode_functions._contour_timbre_lean
            brightness_amount = self._contour_brightness_amount_up if lean >= 0 else self._contour_brightness_amount_down
            vowel_color_amount = self._contour_vowel_color_amount_up if lean >= 0 else self._contour_vowel_color_amount_down
            brightness = float(np.clip(
                brightness + self._contour_baseline_brightness_shift
                + lean * brightness_amount,
                0.0, 1.0,
            ))
            vowel_color = float(np.clip(
                vowel_color - self._contour_baseline_brightness_shift
                - lean * vowel_color_amount,
                0.0, 1.0,
            ))

        level_trim_db = 0.0
        if mode == AccompanimentMode.OCTAVE and self.mode_functions.octave_semitones < 0:
            depth = float(np.clip(abs(self.mode_functions.octave_semitones) / 12.0, 0.0, 1.5))
            brightness = float(np.clip(
                brightness + self.mode_functions.octave_low_bright_amount * depth, 0.0, 1.0))
            vowel_color = float(np.clip(
                vowel_color - self.mode_functions.octave_low_narrow_amount * depth, 0.0, 1.0))
            trim = self.mode_functions.octave_low_trim_db * depth
            floor_hz = self.mode_functions.octave_low_floor_hz
            if target_hz and floor_hz > 0 and target_hz < floor_hz:
                trim += float(np.clip((floor_hz - target_hz) / floor_hz, 0.0, 1.0)) \
                    * self.mode_functions.octave_low_floor_extra_db
            level_trim_db = -trim
        elif mode == AccompanimentMode.DRONE:
            level_trim_db = -self.mode_functions.drone_level_trim_db

        decision = HarmonyDecision(
            target_hz=target_hz or 0.0,
            vocable=vocable,
            duration_s=duration if action != "rest" else 0.0,
            vowel_color=vowel_color,
            nasality=nasality,
            brightness=brightness,
            action=action,
            mode=mode,
            mode_note=proposal.note,
            level_trim_db=level_trim_db if action != "rest" else 0.0,
            texture=texture.value,
            num_voices=num_voices,
            detune_spread_cents=detune_spread_cents,
            timing_jitter_ms=timing_jitter_ms,
            formant_spread=formant_spread,
            reverb_amount=reverb_amount,
        )

        self._current_decision = decision
        return decision

    def _invoke_mode(self, mode: AccompanimentMode, ctx: MusicalContext) -> ModeProposal:
        fn = self.mode_functions
        if mode == AccompanimentMode.UNISON:
            return fn.unison(ctx)
        if mode == AccompanimentMode.OCTAVE:
            return fn.octave(ctx)
        if mode == AccompanimentMode.DELAYED:
            return fn.delayed(ctx)
        if mode == AccompanimentMode.TIMBRAL:
            return fn.timbral(ctx)
        if mode == AccompanimentMode.CONTOUR:
            return fn.contour(ctx)
        if mode == AccompanimentMode.DRONE:
            return fn.drone(ctx)
        if mode == AccompanimentMode.CALL_RESPONSE:
            return fn.call_response(ctx)
        if mode == AccompanimentMode.TRIADIC:
            return fn.triadic(ctx, self._fusion_third_semitones)
        if mode == AccompanimentMode.HUM:
            return fn.hum(ctx)
        return fn.silent("protocol is off or the current phoneme is protocol-sensitive")

    def _manual_proposal(self, archer_hz: Optional[float]) -> ModeProposal:
        if archer_hz is None:
            return ModeProposal(AccompanimentMode.UNISON, None, "rest",
                                 note="manual interval mode, waiting for a pitch")
        semitones = self.INTERVALS.get(self._current_interval, 7)
        target = archer_hz * (2 ** (semitones / 12.0))
        return ModeProposal(AccompanimentMode.UNISON, target, "sing",
                             note=f"manual interval override ({self._current_interval})")

    _EXACT_COPY_MODES = frozenset({
        AccompanimentMode.UNISON,
        AccompanimentMode.OCTAVE,
        AccompanimentMode.DELAYED,
        AccompanimentMode.TIMBRAL,
        AccompanimentMode.DRONE,
    })

    def _finalize_pitch(self, proposal: ModeProposal, mode: AccompanimentMode) -> Optional[float]:
        target_hz = proposal.target_hz
        if target_hz is None or target_hz <= 0:
            return target_hz

        is_exact_copy = mode in self._EXACT_COPY_MODES
        if mode == AccompanimentMode.CONTOUR and self.mode_functions._contour_state == "unison":
            is_exact_copy = True

        if self.scale_lock and not is_exact_copy:
            target_hz = self._snap_to_scale(target_hz)

        if self.detune_cents and mode not in (AccompanimentMode.UNISON, AccompanimentMode.DRONE):
            target_hz *= 2 ** (self.detune_cents / 1200.0)

        return target_hz

    NOTE_CHANGE_THRESHOLD_CENTS = 70.0

    def _resolve_action(self, proposal: ModeProposal, target_hz: Optional[float]) -> str:
        if proposal.action == "rest" or target_hz is None or target_hz <= 0:
            self._frames_on_current_note = 0
            self._pending_note_hz = None
            self._pending_note_frames = 0
            return "rest"

        no_prior_note = (
            self._current_decision is None
            or self._current_decision.action == "rest"
            or self._current_decision.target_hz is None
            or self._current_decision.target_hz <= 0
        )

        if no_prior_note:
            self._frames_on_current_note = 0
            self._pending_note_hz = None
            self._pending_note_frames = 0
            return "sing"

        cents_diff = abs(1200.0 * np.log2(target_hz / self._current_decision.target_hz))
        pitch_moved = cents_diff > self.NOTE_CHANGE_THRESHOLD_CENTS

        if pitch_moved:
            if self._pending_note_hz is not None and \
                    abs(1200.0 * np.log2(target_hz / self._pending_note_hz)) <= self.NOTE_CHANGE_THRESHOLD_CENTS:
                self._pending_note_frames += 1
            else:
                self._pending_note_hz = target_hz
                self._pending_note_frames = 1
        else:
            self._pending_note_hz = None
            self._pending_note_frames = 0

        is_new_note = (
            self._pending_note_frames >= 2
            or self._frames_on_current_note >= self._max_frames_per_note
        )

        if is_new_note:
            self._frames_on_current_note = 0
            self._pending_note_hz = None
            self._pending_note_frames = 0
            return "sing"

        self._frames_on_current_note += 1
        return "sustain"

    def _snap_to_scale(self, freq_hz: float) -> float:
        try:
            midi = librosa.hz_to_midi(freq_hz)
            note_class = int(round(midi)) % 12

            distances = [abs(note_class - (self._current_key_root + d) % 12)
                         for d in self._current_scale]
            nearest_degree = self._current_scale[int(np.argmin(distances))]
            snapped_note_class = (self._current_key_root + nearest_degree) % 12

            octave = int(midi) // 12
            snapped_midi = octave * 12 + snapped_note_class
            return float(librosa.midi_to_hz(snapped_midi))

        except Exception as e:
            logger.error(f"Scale snap error: {e}")
            return freq_hz

    def _key_root_hz(self) -> Optional[float]:
        if not self._pitch_history:
            return None
        try:
            ref_midi = librosa.hz_to_midi(self._pitch_history[-1])
            octave = int(ref_midi) // 12
            root_midi = octave * 12 + self._current_key_root
            return float(librosa.midi_to_hz(root_midi))
        except Exception as e:
            logger.error(f"Key-root Hz conversion error: {e}")
            return None

    def _infer_key(self):
        if len(self._pitch_history) < 8:
            return
        try:
            midi_notes = [int(round(librosa.hz_to_midi(hz)))
                          for hz in self._pitch_history if hz > 0]
            if not midi_notes:
                return

            chroma = np.zeros(12)
            for n in midi_notes:
                chroma[n % 12] += 1
            chroma /= chroma.sum()

            major_profile = np.array([6.35,2.23,3.48,2.33,4.38,4.09,
                                       2.52,5.19,2.39,3.66,2.29,2.88])
            minor_profile = np.array([6.33,2.68,3.52,5.38,2.60,3.53,
                                       2.54,4.75,3.98,2.69,3.34,3.17])

            best_corr = -np.inf
            best_root = 0
            best_scale = self.MAJOR_SCALE

            for root in range(12):
                shifted_chroma = np.roll(chroma, -root)
                major_corr = float(np.corrcoef(shifted_chroma, major_profile)[0, 1])
                minor_corr = float(np.corrcoef(shifted_chroma, minor_profile)[0, 1])

                if major_corr > best_corr:
                    best_corr, best_root = major_corr, root
                    best_scale = self.MAJOR_SCALE
                if minor_corr > best_corr:
                    best_corr, best_root = minor_corr, root
                    best_scale = self.MINOR_SCALE

            if best_root != self._current_key_root or best_scale != self._current_scale:
                self._current_key_root = best_root
                self._current_scale = best_scale
                logger.debug(f"Key updated: root={best_root}, scale={best_scale}")

        except Exception as e:
            logger.error(f"Key inference error: {e}")

    def _choose_vocable(self, profile: PhonemeProfile) -> str:
        if self._vocable_override:
            self._last_used_vocable = self._vocable_override
            return self._vocable_override

        if self._vocable_rare and self._vocable_rare_chance > 0 and random.random() < self._vocable_rare_chance:
            choice = random.choice(self._vocable_rare)
            self._last_used_vocable = choice
            return choice

        if not self._vocable_common:
            return "aah"
        if len(self._vocable_common) == 1:
            self._last_used_vocable = self._vocable_common[0]
            return self._vocable_common[0]

        brightness_map = self._synthesizer.get_vocable_brightness_map() if self._synthesizer else None
        usable_brightness_map = None
        if brightness_map:
            usable_brightness_map = {v: b for v, b in brightness_map.items() if v in self._vocable_common}

        if usable_brightness_map:
            target = self._melodic_target_brightness(profile)
            return self._pick_by_melodic_fit(usable_brightness_map, target)

        if profile is not None and profile.influence >= 0.1:
            ordered = ["hey", "aah", "ooo", "mmm"]
            thresholds = [0.25, 0.5, 0.75]
            start = next((i for i, t in enumerate(thresholds) if profile.vowel_color < t), len(thresholds))
            rotated = ordered[start:] + ordered[:start]
            candidate = next((n for n in rotated if n in self._vocable_common), None)
            if candidate is not None:
                self._last_used_vocable = candidate
                return candidate

        idx = len(self._pitch_history) % len(self._vocable_common)
        candidate = self._vocable_common[idx]
        if candidate == self._last_used_vocable:
            idx = (idx + 1) % len(self._vocable_common)
            candidate = self._vocable_common[idx]
        self._last_used_vocable = candidate
        return candidate

    def _melodic_target_brightness(self, profile: PhonemeProfile) -> float:
        target = 0.5
        archer_hz = self.ctx.archer_hz
        if archer_hz and len(self._pitch_history) >= 2:
            history = np.array([h for h in self._pitch_history if h and h > 0], dtype=np.float64)
            if len(history) >= 2:
                log_hist = np.log2(history)
                median_log = float(np.median(log_hist))
                spread = float(np.std(log_hist)) or 1e-6
                register_lean = float(np.clip((np.log2(archer_hz) - median_log) / (spread * 2.0), -1.0, 1.0))

                trend_semitones = self.ctx.pitch_trend_semitones(0.8) if hasattr(self.ctx, "pitch_trend_semitones") else 0.0
                trend_lean = float(np.clip(trend_semitones / 6.0, -1.0, 1.0))

                target = 0.5 + 0.3 * register_lean + 0.25 * trend_lean

        influence = (getattr(profile, "influence", 0.0) or 0.0) if profile is not None else 0.0
        if profile is not None and influence > 0:
            vowel_target = float(np.clip(1.0 - profile.vowel_color, 0.0, 1.0))
            target = target * (1.0 - influence) + vowel_target * influence

        return float(np.clip(target, 0.0, 1.0))

    def _pick_by_melodic_fit(self, brightness_map: dict[str, float], target: float) -> str:
        names = list(brightness_map.keys())
        distances = {n: abs(brightness_map[n] - target) for n in names}
        best = min(distances.values())

        tolerance = 0.18
        candidates = [n for n in names if distances[n] <= best + tolerance]

        if self._last_used_vocable in candidates and len(candidates) > 1:
            candidates = [n for n in candidates if n != self._last_used_vocable]

        if len(candidates) == 1:
            choice = candidates[0]
        else:
            weights = np.array([1.0 / (distances[n] + 0.05) for n in candidates])
            weights = weights / weights.sum()
            choice = str(self._vocable_rng.choice(candidates, p=weights))

        self._last_used_vocable = choice
        return choice

    def set_interval(self, interval: str):
        if interval in self.INTERVALS:
            self._current_interval = interval
            self._manual_override = True
            logger.info(f"Manual interval override engaged: {interval}")
        else:
            logger.warning(f"Unknown interval '{interval}'. Options: {list(self.INTERVALS)}")

    def clear_manual_override(self):
        self._manual_override = False
        logger.info("Manual interval override cleared")

    def set_fusion_mode(self, enabled: bool):
        self.mode_selector.fusion_mode = bool(enabled)
        logger.info(f"Fusion mode {'ENABLED' if enabled else 'DISABLED'}")

    def set_texture(self, texture_name: str):
        try:
            self._texture_override = VoiceTexture(texture_name)
            logger.info(f"Voice texture pinned to: {texture_name}")
        except ValueError:
            logger.warning(f"Unknown texture '{texture_name}'. Options: {[t.value for t in VoiceTexture]}")

    def clear_texture_override(self):
        self._texture_override = None
        logger.info("Voice texture back to per-mode defaults")

    def set_vocable_override(self, vocable: str | None):
        vocable = (vocable or "").strip().lower() or None
        self._vocable_override = vocable
        if vocable:
            self._locked_vocable = vocable
            logger.info(f"Vocable locked to single word: '{vocable}' (accompaniment mode selection bypassed)")
        else:
            logger.info("Vocable override cleared, back to normal rotation")

    def set_contour_brightness_db(self, baseline_db: float, max_bright_db: float, max_dark_db: float):
        self._contour_baseline_brightness_shift = baseline_db / 10.0
        self._contour_brightness_amount_up = max(0.0, (max_bright_db - baseline_db) / 10.0)
        self._contour_brightness_amount_down = max(0.0, (baseline_db + max_dark_db) / 10.0)
        self._contour_vowel_color_amount_up = self._contour_brightness_amount_up
        self._contour_vowel_color_amount_down = self._contour_brightness_amount_down
        logger.info(
            f"Contour brightness overridden: baseline={baseline_db:+.1f}dB, "
            f"max_brighten={max_bright_db:+.1f}dB, max_darken=-{max_dark_db:.1f}dB"
        )

    def set_forced_mode(self, mode_name: str | None):
        if mode_name is None:
            self._forced_mode = None
            logger.info("Forced accompaniment mode cleared")
            return
        try:
            self._forced_mode = AccompanimentMode(mode_name)
            logger.info(f"Accompaniment mode forced to: {mode_name}")
        except ValueError:
            logger.warning(f"Unknown accompaniment mode '{mode_name}'")

    def set_default_mode(self, mode_name: str):
        try:
            self.mode_selector.default_mode = AccompanimentMode(mode_name)
            logger.info(f"Default accompaniment mode set to {mode_name}")
        except ValueError:
            logger.warning(f"Unknown accompaniment mode '{mode_name}'")
