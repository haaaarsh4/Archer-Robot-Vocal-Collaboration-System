from __future__ import annotations

import collections
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np
import librosa

from synthesis.call_response import CallResponseCfg, LiveCallResponder


class AccompanimentMode(str, Enum):
    UNISON        = "unison_shadowing"
    OCTAVE        = "octave_reinforcement"
    DELAYED       = "delayed_response"
    TIMBRAL       = "timbral_thickening"
    CONTOUR       = "contour_following"
    DRONE         = "drone_support"
    CALL_RESPONSE = "call_and_response"
    TRIADIC       = "triadic_harmony"
    HUM           = "solo_humming"
    SILENT        = "protocol_silence"

class VoiceTexture(str, Enum):
    SOLO   = "solo"
    DUET   = "duet"
    CHOIR  = "choir"

DEFAULT_TEXTURE = {
    AccompanimentMode.UNISON:        VoiceTexture.CHOIR,
    AccompanimentMode.OCTAVE:        VoiceTexture.DUET,
    AccompanimentMode.DELAYED:       VoiceTexture.SOLO,
    AccompanimentMode.TIMBRAL:       VoiceTexture.DUET,
    AccompanimentMode.CONTOUR:       VoiceTexture.DUET,
    AccompanimentMode.DRONE:         VoiceTexture.DUET,
    AccompanimentMode.CALL_RESPONSE: VoiceTexture.SOLO,
    AccompanimentMode.TRIADIC:       VoiceTexture.CHOIR,
    AccompanimentMode.HUM:           VoiceTexture.SOLO,
    AccompanimentMode.SILENT:        VoiceTexture.SOLO,
}


@dataclass
class ModeProposal:
    mode: AccompanimentMode
    target_hz: Optional[float]
    action: str
    hold_beats: float = 1.0
    note: str = ""              

class MusicalContext:
    def __init__(self, sample_history_len: int = 128):
        self.archer_hz: Optional[float] = None
        self.key_root_hz: Optional[float] = None
        self._timed_pitches: collections.deque = collections.deque(maxlen=sample_history_len)
        self._phrase_final_pitches: collections.deque = collections.deque(maxlen=8)
        self._beat_duration_s: float = 0.5
        self._last_voiced_hz: Optional[float] = None
        self.octave_shift_semitones: float = 0.0
        self.phrase_started: bool = False
        self.phrase_gap_s: float = 0.35
        self._last_pitch_time: Optional[float] = None
        self.now_s: float = 0.0
        self.phrase_just_ended: bool = False

    def update(self, *, archer_hz: Optional[float], now_s: float,
            beat_duration_s: float, key_root_hz: Optional[float],
            phrase_just_ended: bool,
            octave_shift_semitones: float = 0.0) -> None:
        self.archer_hz = archer_hz
        self.key_root_hz = key_root_hz
        self.now_s = now_s
        self.phrase_just_ended = phrase_just_ended
        self._beat_duration_s = beat_duration_s if beat_duration_s > 0 else 0.5
        self.octave_shift_semitones = octave_shift_semitones
        self.phrase_started = False
        if archer_hz:
            gap = None if self._last_pitch_time is None else (now_s - self._last_pitch_time)
            self.phrase_started = (gap is None) or (gap > self.phrase_gap_s)
            self._last_pitch_time = now_s
            self._timed_pitches.append((now_s, archer_hz))
            self._last_voiced_hz = archer_hz
        elif (self._last_pitch_time is not None
                and now_s - self._last_pitch_time > self.phrase_gap_s):
            self._last_pitch_time = None
        if phrase_just_ended and self._last_voiced_hz is not None:
            self._phrase_final_pitches.append(self._last_voiced_hz)

    def pitch_at_delay(self, beats: float) -> Optional[float]:
        if not self._timed_pitches:
            return None
        now = self._timed_pitches[-1][0]
        target_time = now - beats * self._beat_duration_s
        best_hz, best_diff = None, float("inf")
        for t, hz in self._timed_pitches:
            diff = abs(t - target_time)
            if diff < best_diff:
                best_diff, best_hz = diff, hz
        return best_hz

    def pitch_trend_semitones(self, lookback_s: float) -> float:
        if not self._timed_pitches:
            return 0.0
        now = self._timed_pitches[-1][0]
        recent = [(t, hz) for t, hz in self._timed_pitches if now - t <= lookback_s]
        if len(recent) < 2:
            return 0.0
        times = np.array([t for t, _ in recent], dtype=np.float64)
        hz = np.array([h for _, h in recent], dtype=np.float64)
        if np.any(hz <= 0):
            return 0.0
        semis = 12.0 * np.log2(hz / hz[0])
        span = times[-1] - times[0]
        if span <= 1e-6:
            return 0.0
        slope = np.polyfit(times, semis, 1)[0]
        return float(slope * span)

    def last_phrase_final_pitch(self) -> Optional[float]:
        return self._phrase_final_pitches[-1] if self._phrase_final_pitches else None

class ModeFunctions:
    def __init__(self, cfg: dict):
        mcfg = cfg.get("modes", {})
        self.octave_semitones = float(mcfg.get("octave_semitones", -12.0))
        self.delay_beats         = mcfg.get("delay_beats", 1.0)

        legacy_divisor = mcfg.get("drone_divisor", None)
        default_octaves_below = float(np.log2(legacy_divisor)) if legacy_divisor else 1.0
        self.drone_octaves_below = float(mcfg.get("drone_octaves_below", default_octaves_below))
        self.drone_phrase_gap_s = float(mcfg.get("drone_phrase_gap_s", 0.35))
        self.drone_hold_beats = float(mcfg.get("drone_hold_beats", 8.0))
        self.drone_level_trim_db = float(mcfg.get("drone_level_trim_db", 2.5))

        self.octave_low_bright_amount = float(mcfg.get("octave_low_bright_amount", 0.30))
        self.octave_low_narrow_amount = float(mcfg.get("octave_low_narrow_amount", 0.22))
        self.octave_low_trim_db = float(mcfg.get("octave_low_trim_db", 3.0))
        self.octave_low_floor_hz = float(mcfg.get("octave_low_floor_hz", 170.0))
        self.octave_low_floor_extra_db = float(mcfg.get("octave_low_floor_extra_db", 2.0))
        self.drone_min_hz = float(mcfg.get("drone_min_hz", 70.0))
        self.drone_max_hz = float(mcfg.get("drone_max_hz", 262.0))
        self._drone_locked_hz: float | None = None
        self._drone_note_class: int | None = None

        self.contour_lookback_s = float(mcfg.get("contour_lookback_seconds", 0.6))
        self.contour_move_threshold_semis = float(mcfg.get("contour_move_threshold_semitones", 1.5))
        self.contour_release_threshold_semis = float(mcfg.get("contour_release_threshold_semitones", 0.5))
        self.contour_step_semis = float(mcfg.get("contour_step_semitones", 2.0))
        self.contour_fast_threshold_semis = float(mcfg.get("contour_fast_threshold_semitones", 4.0))
        self.contour_fast_step_semis = float(mcfg.get("contour_fast_step_semitones", 4.0))
        self.contour_glide_alpha = float(mcfg.get("contour_glide_alpha", 0.22))
        self._contour_offset_smoothed = 0.0
        self._contour_state = "unison"

        self.contour_window      = mcfg.get("contour_window", 6)

        self._live_responder = LiveCallResponder(CallResponseCfg.from_config(cfg))

        self.contour_trend_scale_semis = float(mcfg.get("contour_trend_scale_semitones", 1.2))
        self.contour_timbre_glide_alpha = float(mcfg.get("contour_timbre_glide_alpha", 0.5))
        self._contour_timbre_lean = 0.0

    def unison(self, ctx: MusicalContext) -> ModeProposal:
        return ModeProposal(AccompanimentMode.UNISON, ctx.archer_hz, "sing",
                             note="matching Archer's pitch exactly")

    def octave(self, ctx: MusicalContext) -> ModeProposal:
        if ctx.archer_hz is None:
            return ModeProposal(AccompanimentMode.OCTAVE, None, "rest",
                                note="no pitch to shift octave")
        target = ctx.archer_hz * (2.0 ** (self.octave_semitones / 12.0))
        return ModeProposal(AccompanimentMode.OCTAVE, target, "sing",
                            note=f"{abs(self.octave_semitones):.0f} semitones {'below' if self.octave_semitones < 0 else 'above'}")

    def delayed(self, ctx: MusicalContext) -> ModeProposal:
        target = ctx.pitch_at_delay(self.delay_beats)
        if target is None:
            return ModeProposal(AccompanimentMode.DELAYED, None, "rest",
                                 note="not enough pitch history yet for a delayed echo")
        return ModeProposal(AccompanimentMode.DELAYED, target, "sing",
                             hold_beats=self.delay_beats,
                             note=f"echoing what Archer sang {self.delay_beats} beat(s) ago")

    def timbral(self, ctx: MusicalContext) -> ModeProposal:
        return ModeProposal(AccompanimentMode.TIMBRAL, ctx.archer_hz, "sing",
                             note="same pitch, different timbre, thickens rather than harmonizes")

    def contour(self, ctx: MusicalContext) -> ModeProposal:
        if ctx.archer_hz is None:
            self._contour_offset_smoothed *= (1.0 - self.contour_glide_alpha)
            self._contour_timbre_lean *= (1.0 - self.contour_timbre_glide_alpha)
            self._contour_state = "unison"
            return ModeProposal(AccompanimentMode.CONTOUR, None, "rest",
                                note="no pitch to track contour")

        trend = ctx.pitch_trend_semitones(self.contour_lookback_s)
        abs_trend = abs(trend)

        target_lean = float(np.clip(trend / self.contour_trend_scale_semis, -1.0, 1.0))
        self._contour_timbre_lean += self.contour_timbre_glide_alpha * (
            target_lean - self._contour_timbre_lean
        )

        if abs_trend >= self.contour_move_threshold_semis:
            self._contour_state = "up" if trend > 0 else "down"
        elif abs_trend <= self.contour_release_threshold_semis:
            self._contour_state = "unison"

        if self._contour_state == "unison":
            target_offset = 0.0
        else:
            step = (self.contour_fast_step_semis
                    if abs_trend >= self.contour_fast_threshold_semis
                    else self.contour_step_semis)
            target_offset = step if self._contour_state == "up" else -step

        self._contour_offset_smoothed += self.contour_glide_alpha * (
            target_offset - self._contour_offset_smoothed
        )

        target = ctx.archer_hz * (2 ** (self._contour_offset_smoothed / 12.0))

        if self._contour_state == "unison":
            shape = "level (locked to unison while the note holds)"
        else:
            interval_word = "a third" if step >= self.contour_fast_threshold_semis - 1e-6 else "a step"
            direction_word = "above" if self._contour_state == "up" else "below"
            verb = "rising" if self._contour_state == "up" else "falling"
            shape = f"{verb}, shadowing {interval_word} {direction_word} ({self._contour_offset_smoothed:+.1f} st)"
        return ModeProposal(AccompanimentMode.CONTOUR, target, "sing",
                            note=f"tracking melodic shape ({shape}, timbre lean {self._contour_timbre_lean:+.2f})")

    def drone(self, ctx: MusicalContext) -> ModeProposal:
        if ctx.archer_hz is None:
            self._drone_locked_hz = None
            self._drone_note_class = None
            return ModeProposal(AccompanimentMode.DRONE, None, "rest",
                                 note="silent while the singer breathes, so the drone breathes with the song")

        note_class = self._drone_reference_class(ctx)
        new_phrase = bool(ctx.phrase_started) or self._drone_locked_hz is None

        if new_phrase:
            candidate = self._drone_pitch_for_class(ctx.archer_hz, note_class)
            if candidate is None:
                return ModeProposal(AccompanimentMode.DRONE, None, "rest",
                                     note="no pitch reference yet for a drone root")
            self._drone_locked_hz = candidate
            self._drone_note_class = note_class
            return ModeProposal(AccompanimentMode.DRONE, candidate, "sing",
                                 hold_beats=self.drone_hold_beats,
                                 note=f"one word, once, then held: {candidate:.0f} Hz under this phrase")

        return ModeProposal(AccompanimentMode.DRONE, self._drone_locked_hz, "sustain",
                             hold_beats=self.drone_hold_beats,
                             note="holding that one note under the phrase")

    def _drone_reference_class(self, ctx: MusicalContext) -> Optional[int]:
        for ref in (ctx.key_root_hz, ctx.archer_hz):
            if not ref:
                continue
            try:
                return int(round(librosa.hz_to_midi(ref))) % 12
            except Exception:
                continue
        return None

    def _drone_pitch_for_class(self, sung_hz: Optional[float],
                                note_class: Optional[int]) -> Optional[float]:
        if not sung_hz or sung_hz <= 0:
            return self._drone_locked_hz
        try:
            midi_ref = float(librosa.hz_to_midi(sung_hz))
        except Exception:
            return self._drone_locked_hz
        octaves = self.drone_octaves_below if self.drone_octaves_below > 0 else 1.0
        target = midi_ref - 12.0 * octaves
        window_lo, window_hi = midi_ref - 12.0, midi_ref - 4.0
        midi = None
        if note_class is not None:
            for candidate in range(int(np.floor(window_lo)) - 1, int(np.ceil(window_hi)) + 2):
                if candidate % 12 != int(note_class) % 12:
                    continue
                if not (window_lo <= candidate <= window_hi):
                    continue
                if midi is None or abs(candidate - target) < abs(midi - target):
                    midi = candidate
        if midi is None:
            midi = int(round(target))
        while librosa.midi_to_hz(midi) < self.drone_min_hz:
            midi += 12
        while librosa.midi_to_hz(midi) > self.drone_max_hz:
            midi -= 12
        return float(librosa.midi_to_hz(midi))

    def call_response(self, ctx: MusicalContext) -> ModeProposal:
        hz, remaining_s, reason = self._live_responder.step(
            now_s=ctx.now_s,
            hz=ctx.archer_hz,
            beat_s=ctx._beat_duration_s,
        )
        if hz is None:
            return ModeProposal(AccompanimentMode.CALL_RESPONSE, None, "rest", note=reason)
        return ModeProposal(
            AccompanimentMode.CALL_RESPONSE, hz, "sing",
            hold_beats=max(0.25, remaining_s / max(ctx._beat_duration_s, 1e-3)),
            note=reason,
        )

    def triadic(self, ctx: MusicalContext, third_semitones: int) -> ModeProposal:
        if ctx.archer_hz is None:
            return ModeProposal(AccompanimentMode.TRIADIC, None, "rest",
                                note="no pitch for triadic harmony")
        target = ctx.archer_hz * (2 ** (third_semitones / 12.0))
        return ModeProposal(AccompanimentMode.TRIADIC, target, "sing",
                            note="fusion-mode triadic harmony (explicit opt-in only)")

    def hum(self, ctx: MusicalContext) -> ModeProposal:
        return ModeProposal(AccompanimentMode.HUM, ctx.archer_hz, "sing",
                             hold_beats=1.5,
                             note="one voice humming quietly alongside him")

    def silent(self, reason: str) -> ModeProposal:
        return ModeProposal(AccompanimentMode.SILENT, None, "rest", note=reason)

@dataclass
class VoiceLayerParams:
    num_voices: int
    detune_spread_cents: float
    timing_jitter_ms: float
    formant_spread: float
    reverb_amount: float
    stereo_spread: float

class TextureParams:
    def __init__(self, cfg: dict):
        tcfg = cfg.get("synthesis", {}).get("texture", {})

        solo = tcfg.get("solo", {})
        duet = tcfg.get("duet", {})
        choir = tcfg.get("choir", {})

        self._by_texture = {
            VoiceTexture.SOLO: VoiceLayerParams(
                num_voices=1,
                detune_spread_cents=0.0,
                timing_jitter_ms=0.0,
                formant_spread=0.0,
                reverb_amount=solo.get("reverb_amount", 0.08),
                stereo_spread=0.0,
            ),
            VoiceTexture.DUET: VoiceLayerParams(
                num_voices=duet.get("num_voices", 2),
                detune_spread_cents=duet.get("detune_spread_cents", 9.0),
                timing_jitter_ms=duet.get("timing_jitter_ms", 12.0),
                formant_spread=duet.get("formant_spread", 0.12),
                reverb_amount=duet.get("reverb_amount", 0.16),
                stereo_spread=duet.get("stereo_spread", 0.4),
            ),
            VoiceTexture.CHOIR: VoiceLayerParams(
                num_voices=choir.get("num_voices", 7),
                detune_spread_cents=choir.get("detune_spread_cents", 16.0),
                timing_jitter_ms=choir.get("timing_jitter_ms", 28.0),
                formant_spread=choir.get("formant_spread", 0.22),
                reverb_amount=choir.get("reverb_amount", 0.34),
                stereo_spread=choir.get("stereo_spread", 1.0),
            ),
        }

    def get(self, texture: "VoiceTexture") -> VoiceLayerParams:
        return self._by_texture[texture]

class AccompanimentModeSelector:
    def __init__(self, cfg: dict):
        hcfg = cfg.get("harmony", {})
        self.fusion_mode = bool(hcfg.get("fusion_mode", False))
        self.default_mode = AccompanimentMode(hcfg.get("default_mode", AccompanimentMode.UNISON.value))
        self.fast_tempo_bpm = hcfg.get("fast_tempo_threshold_bpm", 120)
        self.sustain_frames_for_timbral = hcfg.get("sustain_frames_for_timbral", 30)
        self.silence_when_no_singer = bool(hcfg.get("silence_when_no_singer", False))

    def select(self, *, protocol_enabled: bool, is_protocol_sensitive: bool,
               archer_hz: Optional[float], phrase_state: str,
               phrase_just_ended: bool, tempo_bpm: float,
               frames_on_current_note: int) -> AccompanimentMode:

        if not protocol_enabled:
            return AccompanimentMode.SILENT

        if is_protocol_sensitive:
            return AccompanimentMode.SILENT

        if archer_hz is None:
            if phrase_just_ended or phrase_state == "phrase_end":
                return AccompanimentMode.CALL_RESPONSE
            return AccompanimentMode.SILENT if self.silence_when_no_singer else AccompanimentMode.DRONE

        if self.fusion_mode:
            return AccompanimentMode.TRIADIC

        if tempo_bpm >= self.fast_tempo_bpm:
            return AccompanimentMode.CONTOUR

        if frames_on_current_note >= self.sustain_frames_for_timbral:
            return AccompanimentMode.TIMBRAL

        return self.default_mode
