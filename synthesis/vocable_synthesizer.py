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
    """
    Nudges an already-rendered, single-pitch buffer to continuously
    track a real performance's own pitch curve across the length of one
    held note, instead of staying frozen at whatever pitch was detected
    the instant the note first triggered.

    Why this exists: a "run" of frames belonging to one sustained note
    only ever gets ONE synthesize() call, at the pitch measured on the
    run's very first frame (see _render_track_offline in server.py).
    Everything measured on every later frame of that same note, a
    singer's natural vibrato, a slow bend into the next phrase, just the
    ordinary micro-wobble of a real human voice holding a note, was
    being thrown away entirely. The note was accurate at the instant it
    started and then went perfectly, robotically flat for its whole
    duration, however long that was. That mismatch between "the exact
    pitch the moment it happened" and "a static pitch held afterward" is
    a large part of why a held note can sound like it doesn't actually
    track the real performance.

    The fix is a variable-rate resample: reading faster through the
    already-rendered buffer raises its momentary pitch, reading slower
    lowers it (same principle neural_vocable_bank.py's own
    _fast_resample_shift already uses for a full shift, just applied
    continuously here instead of once). `pitch_curve_hz` is one f0
    reading per source frame across the run; it gets interpolated up to
    per-sample resolution, turned into a per-sample instantaneous
    speed ratio against `base_hz` (the pitch the buffer was actually
    rendered at), integrated into a warped read position, and the
    buffer is re-read along that warped position.

    `max_cents` bounds how far this is allowed to pull, it's meant for
    the natural wobble within a note (typically well under a semitone),
    not for correcting a genuinely wrong onset pitch, which is what note
    re-triggering already handles. A big, sustained deviation gets
    clamped rather than dragging the buffer arbitrarily far, since sign-
    ificant pitch movement should already have re-triggered a new note
    (see HarmonyEngine.NOTE_CHANGE_THRESHOLD_CENTS) rather than showing
    up here.
    """
    n = len(audio)
    if n == 0 or pitch_curve_hz.size == 0 or base_hz <= 0:
        return audio
    if pitch_curve_hz.size == 1:
        return audio  # nothing to follow, the note never moved

    # THE TRACKER'S JITTER IS NOT THE SINGER'S VIBRATO.
    #
    # The curve arrives at one reading per 23 ms frame, and a detector's reading
    # on a real voice moves by tens of cents from frame to frame even on a held
    # note. Following that literally made the robot wander +-60 cents on a note
    # the singer held dead steady -- measured on this project's own controlled
    # phrase. A three-frame median removes the single-frame outliers, and a
    # one-pole smoother at 12 Hz keeps everything a voice actually does (vibrato
    # is 4.5-6.5 Hz) while removing what only the detector does.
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

    # THE NOTE KEEPS ITS LENGTH, AND ITS PITCH.
    #
    # A curve that sits above the base pitch for a while reads the buffer faster
    # than it is long, so the read head runs off the end. The old code clamped
    # it there, which froze the last sample -- a click and a hole at the end of
    # every note that bent upward. Rescaling the whole read path to fit (the
    # obvious alternative) is worse: it divides out the curve's own average, so
    # a note held 20 cents flat came back at exactly the base pitch, and every
    # constant offset the singer had was silently thrown away. What is done
    # instead is to give the read head more material: the take's own tail is
    # repeated past its end, so the read path is followed exactly as computed
    # and the output is simply cut back to the note's length.
    need = int(np.ceil(warped_pos[-1] - (n - 1)))
    source = audio
    if need > 0:
        tail_len = max(1, min(n, int(0.05 * sample_rate)))
        tail = np.asarray(audio[-tail_len:], dtype=np.float64)
        reps = int(np.ceil(need / tail_len)) + 1
        source = np.concatenate([np.asarray(audio, dtype=np.float64), np.tile(tail, reps)])
    warped_pos = np.clip(warped_pos, 0, len(source) - 1)

    # CUBIC, NOT LINEAR. Linear interpolation between neighbouring samples is
    # a low-pass filter whose corner moves with the read speed, and on a voice
    # it is audible as a dull, slightly gritty edge -- the read head is moving
    # every sample here, so the whole note is being interpolated. Catmull-Rom
    # costs three extra multiplies per sample and removes that edge.
    followed = _catmull_rom_read(source, warped_pos)[:n]
    if followed.size < n:
        followed = np.pad(followed, (0, n - followed.size))
    return followed.astype(np.float32)


def _catmull_rom_read(audio: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """Read `audio` at fractional positions `pos` with a Catmull-Rom spline."""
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
    """
    Continuously reshapes an already-rendered note's own loudness to track
    the real performance's dynamics across the note, the amplitude
    counterpart of apply_pitch_curve_follow above.

    Why this exists: every note synth.synthesize() renders comes out at
    one fixed loudness (self.volume, plus whatever the envelope/limiter
    already do to it), set once and held for the note's whole duration.
    Everything the real singer's own volume did across that same stretch
    of time, swelling into a held note, trailing off at the end of a
    phrase, the ordinary breath-driven rise and fall of an actual human
    voice, was thrown away entirely. A robot part that sings at the
    same loudness whether the input was a belt or a whisper doesn't read
    as "following" a real performance nearly as much as one that actually
    swells and recedes with it.

    `amplitude_curve` is one RMS reading per source frame across the
    run (see _render_track_offline), same cadence as the pitch curve.
    It's normalized against its OWN median rather than some fixed
    absolute loudness, so a steadily-sung note ends up close to unity
    gain throughout and only genuine relative swells/dips in the real
    performance move the output up or down from there, this is a
    dynamics shape, not a volume control. Clamped to [min_gain, max_gain]
    so a brief quiet moment inside an otherwise-sung note doesn't fall to
    total silence (that would read as a dropout, not as dynamics) and a
    loud moment doesn't blow past a sane ceiling.

    FIX (was a flat, symmetric moving-average smoother, see below):
    smoothing is now an ASYMMETRIC attack/release envelope-follower (the
    same idea a compressor's detector uses), applied at FRAME rate
    instead of a box average applied at sample rate. That distinction is
    what was actually causing an audible "start stop start stop" pumping
    on real singing. Ordinary word structure, a consonant, a breath,
    the closure between two syllables of the SAME word, e.g. every "l" in
    a run of "la-la-la", drives the raw RMS to near-zero for a few tens
    of milliseconds at a time, even in the middle of one continuous,
    intentionally-unbroken phrase. The old 30ms symmetric box average
    barely rounds off a dip that brief (a box filter's response time is
    on the same order as its own window, and syllables repeat faster than
    that), so the OUTPUT gain was still riding those same near-silent
    troughs almost as sharply as the raw RMS did, all the way down to
    whatever min_gain was configured, audible as the robot cutting out
    and snapping back at roughly syllable rate, not as musical dynamics.
    A slower release (default 45ms here; a caller chasing
    syllable-by-syllable dynamics closely, e.g. a raw locked-vocable
    render, should pass something longer, see
    _render_track_single_vocable_offline in server.py, which now also
    raises its own min_gain floor for the same reason) lets a brief
    consonant-driven dip get bridged instead of ever fully registering,
    while a fast attack (default 15ms) keeps the robot responsive to a
    genuine new swell instead of smearing it out.
    """
    n = len(audio)
    if n == 0 or amplitude_curve.size == 0:
        return audio
    if amplitude_curve.size == 1:
        return audio  # only one reading for the whole note, nothing to follow

    voiced = amplitude_curve[amplitude_curve > 0]
    reference = float(np.median(voiced)) if voiced.size else 0.0
    if reference <= 1e-9:
        return audio  # the whole run measured as silence, leave it alone rather than dividing by ~0

    frame_gain = np.clip(amplitude_curve / reference, min_gain, max_gain)

    # Envelope-follow at FRAME rate, cheap (hundreds to a few thousand
    # elements even for a whole multi-minute track) rather than running a
    # stateful attack/release loop at per-sample resolution, which would
    # mean an unvectorizable Python loop over potentially millions of
    # samples. One analysis frame (frame_hop_s, typically ~10-25ms) is
    # short enough that following at frame rate instead of sample rate
    # changes nothing audible, and this is what actually keeps a
    # whole-track offline render fast.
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
        # Which vocable the last rendered chunk actually was, lets
        # _crossfade tell "the pitch moved within the same word" apart
        # from "we just switched from singing one word to a completely
        # different one", which need very different blending (see
        # _crossfade for why).
        self._prev_vocable: str | None = None
        # A longer, gentler blend used only when the vocable identity
        # itself changes, on top of the ordinary crossfade_ms used for
        # same-word note-to-note transitions. Two unrelated recorded
        # words don't share any waveform structure to align, so a short
        # linear blend between them reads as a hard cut with a slight
        # dip rather than an actual transition, a longer, equal-power
        # (constant-perceived-loudness) blend gives the ear enough time
        # to register it as one sound handing off to another instead of
        # one stopping and a different one starting.
        self._identity_crossfade_samples = max(
            self._crossfade_samples, int(cfg["synthesis"].get("vocable_change_crossfade_ms", 90) * self.sample_rate / 1000)
        )

        self._max_voice_layers = 12

        self._rng = np.random.default_rng()

        # Cache of the per-voice detune/timing-jitter/formant "fingerprint"
        # for whatever note is currently being sustained, so legato
        # top-ups of the SAME held note reuse it instead of redrawing
        # fresh randomness every refill, see _render_ensemble.
        self._locked_ensemble_params: tuple | None = None
        self._locked_note_key: tuple | None = None

        # NEW: live octave shift in semitones
        self._octave_shift_semitones = 0.0

        self._init_engine()

    # NEW method
    def set_octave_shift(self, semitones: float):
        """Update the octave shift offset in real-time."""
        self._octave_shift_semitones = float(semitones)

    def get_vocable_brightness_map(self) -> dict[str, float] | None:
        """
        Exposes the neural vocable bank's own measured, audio-derived
        brightness score (0=warmest loaded vocable, 1=brightest) per
        vocable, so HarmonyEngine._choose_vocable can pick a word whose
        actual recorded tone matches the melody's register/trend instead
        of rotating through vocable_set with no regard for what any of
        the words actually sound like. Returns None (not an empty dict)
        when there's nothing to report, wrong engine, bank not loaded,
        or bank failed to load, so the caller can tell "no data" apart
        from "loaded, but somehow empty" and fall back cleanly either way.
        """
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
            # Prewarm the neural bank if it loaded successfully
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
        """
        legato=True says "this chunk is a mid-note continuation, not a real
        note onset or a real note ending", see _apply_envelope for why
        that matters. Callers doing one-shot renders (offline bounce,
        single-note preview) should leave this False, which is also the
        default so existing call sites don't change behavior.

        apply_crossfade=True (the default) blends this call's start
        against whatever the LAST synthesize() call on this instance
        produced, correct for the live, one-call-follows-the-next-in-
        real-time streaming path, where "last call" and "immediately
        before this, on the timeline" are the same thing. They are NOT
        the same thing for an offline batch render that places each
        note by its own absolute sample position (see
        _render_track_offline in server.py): two calls can be seconds
        apart on the real timeline while still being back-to-back calls
        into this shared, reused synthesizer instance. Blending against
        self._prev_audio there would smear in whatever unrelated word
        happened to render last, not whatever's actually adjacent on the
        timeline. Batch callers that do their own timeline-aware
        stitching should pass apply_crossfade=False and handle blending
        themselves once they know each note's real placement.
        """
        if decision.action == "rest" or decision.target_hz <= 0:
            n_samples = int(0.1 * self.sample_rate)
            return np.zeros(n_samples, dtype=np.float32)

        n_samples = int(decision.duration_s * self.sample_rate)
        if n_samples <= 0:
            return np.zeros(1024, dtype=np.float32)

        # HUMMING IS A VOICE, NOT A VOCABLE. When the engine is humming, none
        # of the word machinery below runs at all: no vocable is chosen, no
        # recorded take is looked up, no wavetable or bank is touched, and the
        # phoneme shaping that turns a vowel into "aah"/"ohh" is skipped, because
        # a closed mouth has no vowel to shape. The hum renders itself, with its
        # own source and its own vocal tract (see synthesis/hum_voice.py), so
        # every caller that can ask this synthesizer for a note -- a live mic
        # frame, a held note, an offline chunk -- gets the same hum.
        if getattr(decision, "mode", None) == AccompanimentMode.HUM:
            return self._render_hum(decision, n_samples, legato=legato,
                                    apply_crossfade=apply_crossfade)

        num_voices = max(1, int(getattr(decision, "num_voices", 1)))

        if num_voices <= 1:
            audio = self._render_voice(decision, n_samples, voice_index=0,
                                        f0_hz=decision.target_hz, formant_scale=1.0,
                                        blocking=blocking)          # ADD blocking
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

        # A MODE'S OWN LEVEL, applied last on purpose. _apply_phoneme_shaping
        # normalises every rendered note to its own peak, so anything a mode
        # asked for through its timbre fields would be scaled away before the
        # note ever reached the mix; a level has to be applied after that
        # normalisation to survive it. See HarmonyEngine.decide's octave/drone
        # block for what asks for it (the third low-note rule: less volume as
        # the harmony goes lower) and HarmonyDecision.level_trim_db.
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
        """One note of the closed-mouth hum, rendered by the hum voice itself.

        `legato` means the caller is topping up a note that is already sounding
        rather than starting a new one (the live loop refills a held note every
        second or two), so the glide only happens at a real note start, and a
        mid-note top-up continues at the pitch it is already on -- not just at
        the same pitch but at the same phase, loudness and level, because the
        top-up carries the note's state (`_hum_state`) into the hum voice. A
        held note is one continuous mouth, not a row of short ones.
        """
        from synthesis.hum_voice import HumConfig, synthesize_hum_note

        cfg = getattr(self, "_hum_cfg", None)
        if cfg is None:
            cfg = HumConfig.from_config()
            self._hum_cfg = cfg
        target = float(decision.target_hz)
        prev = None if legato else getattr(self, "_prev_hum_hz", None)
        # THE NOTE TELLS US WHETHER IT IS HOLDING. `legato` means this chunk
        # continues the last one (the loop refilling a note); a "sustain"
        # decision is the engine saying the note is still sounding, so even a
        # chunk that starts one has more of itself coming and must not fade its
        # own end out from under the top-up that follows it.
        sustain = str(getattr(decision, "action", "")).lower() == "sustain"
        cont = legato or sustain
        state = getattr(self, "_hum_state", None)
        if state is None or not cont:
            state = {}                       # a new note starts its own mouth
            self._hum_state = state
        # `legato` still decides the GLIDE (a sustain on a new pitch slides to
        # it); the state decides whether the mouth itself continues.
        audio = synthesize_hum_note(target, n_samples, self.sample_rate, cfg=cfg,
                                    prev_hz=prev, legato=legato, state=state, hold=cont)
        self._prev_hum_hz = target
        audio = (np.asarray(audio, dtype=np.float32) * self.volume).astype(np.float32)
        # A NEW note goes through the same door every other voice does, so the
        # hand-off from whatever was playing before it is unchanged. A
        # continuation does not, and must not: _crossfade exists to hide the seam
        # between two renders that do not know about each other, by blending the
        # new one's start with the previous one's tail -- but this voice carries
        # its own phase, level and filter state across the top-up, so its seam is
        # already exact, and blending the previous tail back in on top of it
        # would only reintroduce the discontinuity the state exists to remove.
        if apply_crossfade:
            if not cont:
                audio = self._crossfade(audio, vocable="__hum__")
            self._prev_audio = audio
            self._prev_vocable = "__hum__"
        return audio.astype(np.float32)

    def synthesize_stems(self, decision, blocking: bool = False, legato: bool = False,
                          apply_crossfade: bool = False) -> list[np.ndarray]:
        """The same note as `synthesize`, but ONE STEM PER VOICE.

        A duet or a choir is several voices sung at once, and the neural stage
        has to hear each of them on its own: the voice model estimates one f0
        curve per call, so a mixed ensemble hands it several pitches at once and
        it can answer none of them. `NeuralTimbreConverter.convert_stems` and the
        config's own note on `max_ensemble_voices` describe that design; what was
        missing was this method and the caller that uses it (see
        `_render_track_offline` in server.py), so the ensemble was still mixed
        down before the one conversion call.

        THE LAYERS KEEP THEIR BALANCE. Every voice is rendered at its own detune,
        jitter and formant scale exactly as `_render_ensemble` renders it, the SUM
        is normalised to the same peak that method uses, and all stems are scaled
        by that one factor. A quiet harmony voice therefore stays quiet -- which
        per-stem peak normalisation would have destroyed, turning the whole
        ensemble into voices of equal loudness.

        What differs from the mixed note, and why it is not a level change: the
        two normalisations inside the chain (the phoneme shaper's own peak, and
        the reverb's wet peak) are skipped here (`normalize=False`) because each
        one is a per-buffer scale that would break that shared factor, so the
        wet/dry weighting of the reverb is the same in every stem but its wet
        peak is not re-scaled per layer. `np.tanh` is applied per stem rather
        than to the sum, which is a fraction of a dB on layers this far below
        full scale. Returning stems to the CALLER is what makes the conversion
        possible at all; a single-voice texture returns a list of one.
        """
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
        """Every voice of one note, before they are summed (see _render_ensemble).

        `legato` carries the "this chunk continues the held note" flag, which is
        what keeps a sustained ensemble's detune/jitter/formant draws locked for
        the length of the note instead of being re-rolled on every top-up.
        """
        detune_spread = float(getattr(decision, "detune_spread_cents", 10.0))
        jitter_ms = float(getattr(decision, "timing_jitter_ms", 15.0))
        formant_spread = float(getattr(decision, "formant_spread", 0.1))
        max_jitter_samples = int(jitter_ms * self.sample_rate / 1000)

        # Identifies "the note currently being held", pitch, vocable,
        # and the texture parameters that shape it. When a note is truly
        # just continuing (legato=True, same signature as last time),
        # reuse the exact same per-voice detune offsets, jitter shifts,
        # and formant scales as last call instead of redrawing them.
        #
        # Before this: a held multi-voice note (duet/choir texture
        # drone_support's whole identity, for instance) got its ensemble
        # re-randomized on every single legato top-up (server.py refills
        # the queue roughly every 1-2s while sustaining). The pitch
        # wasn't moving, but which way each voice leaned in cents, how
        # far its onset was offset, and its formant "size" all silently
        # reshuffled underneath it, an otherwise-static pad kept
        # subtly shimmering/warping every refill instead of holding one
        # stable chord. A genuine new note (legato=False, or the
        # signature actually changed) still draws fresh randomness, same
        # as before, this only stops re-rolling a note that hasn't
        # actually changed.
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
                                        blocking=blocking)          # PASS blocking

            # ONE VOICE, ONE LENGTH. A renderer may hand back a few tens of
            # samples more or less than it was asked for (a held drone's loop is
            # quantised to whole periods, for one), and the mix below is a plain
            # array sum, which does not fit two lengths together: that mismatch
            # was the drone's HTTP 500. Every voice is fitted to this note's own
            # buffer here, so no renderer can make the ensemble fail by returning
            # a length nobody agreed on.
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
                    blocking: bool = False) -> np.ndarray:   # ADD blocking param
        shifted_f0 = f0_hz

        if self.engine == "neural_wavetable":
            if self._neural_bank is None:
                # ... error handling ...
                return np.zeros(n_samples, dtype=np.float32)

            # A SUSTAINED note (drone_support) is held, not
            # re-said: the bank has to give back one continuous vowel for the
            # whole duration instead of repeating the word to fill it. That
            # repetition is what a listener heard as the drone dropping out and
            # starting again every few seconds, see
            # NeuralVocableBank._fit_length's hold branch.
            #
            # The MODE counts, not just the action: an offline run's stored
            # decision is the one that opened it, and a drone opens with
            # action='sing' (a real onset) and only continues as 'sustain'
            # afterward. Keying this on the action alone therefore missed the
            # drone completely, it was still repeating the word 'cold' every
            # few seconds under the whole track.
            hold = (getattr(decision, "action", "") == "sustain"
                    or decision.mode == AccompanimentMode.DRONE)
            # Use the correct retrieval method based on blocking flag
            if blocking:
                audio = self._neural_bank.get_blocking(decision.vocable, shifted_f0, n_samples, hold=hold)
            else:
                audio = self._neural_bank.get(decision.vocable, shifted_f0, n_samples, hold=hold)

            if audio is not None:
                return audio

            # ... warning if unknown vocable ...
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
        """
        Synthesize from wavetable samples using phase vocoder pitch shifting.
        The key fix: librosa.effects.pitch_shift() preserves duration while
        changing pitch.
        """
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

            # Phase vocoder pitch shift (preserves duration!)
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
        """
        Attack/release ramp for a genuinely new note onset or a genuine
        note ending. Skipped (down to a hairline 2ms declick) for legato
        continuation chunks.

        Why this matters: every synthesize() call already gets stitched to
        the one before it by _crossfade(), which does its own 30ms
        fade-out-of-old / fade-in-of-new blend. That's the right place for
        smoothing a real transition. But when a note is just being
        *continued*, same pitch, same vocable, singer still holding the
        note, another chunk queued up because the previous one is about to
        run out (see the sustain handling in server.py's live pipeline)
        this envelope used to fade the audio down toward silence and back
        up on every single one of those chunks too. Stacked on top of
        _crossfade()'s own fade, that produced two multiplied fades
        instead of one: the tail fades out roughly quadratically instead
        of linearly (audibly faster/deeper), and the new chunk's rise to
        full volume gets smeared out to ~30ms instead of reaching volume
        by 10ms. The audible result is a soft "pulse" or "breath" every
        time a held note gets topped up, which, over a multi-second
        sustained note refilled several times, sounds exactly like the
        voice periodically starting and stopping instead of holding one
        continuous tone.

        A true onset (a brand new "sing" action) still gets its full
        attack, and a true one-shot render (preview endpoint, offline
        bounce) still gets its full attack+release, legato is only
        for the "there is more of this same note coming" case.
        """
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

    def _apply_phoneme_shaping(self, audio, decision, normalize: bool = True):
        """Vowel/tone shaping. `normalize=False` keeps the buffer's level.

        The final peak division is a per-buffer scale. On a mixed note it is what
        sets that note's level; on a stem it would set every voice of an ensemble
        to the same peak, so `synthesize_stems` skips it and the stems are scaled
        together instead.
        """
        try:
            if decision.brightness > 0.55:
                gain_db = (decision.brightness - 0.55) * 10.0
                audio = self._high_shelf(audio, corner_hz=3200.0, gain_db=gain_db)
            elif decision.brightness < 0.45:
                # Was boost-only, brightness had no way to darken the
                # tone at all, only ever brighten it or do nothing. Fine
                # when nothing ever pushed brightness DOWN from neutral,
                # but contour_following now does exactly
                # that on a falling phrase (see HarmonyEngine.decide),
                # and with no cut available that half of its effect would
                # have been completely silent, audibly identical to
                # sitting at neutral. Mirrors the boost side: same
                # corner, same 10x scale, just negative gain (a cut).
                gain_db = (decision.brightness - 0.45) * 10.0
                audio = self._high_shelf(audio, corner_hz=3200.0, gain_db=gain_db)

            # vowel_color has carried a real value through PhonemeProfile
            # -> HarmonyDecision this whole time (0=bright front vowel
            # like "ee", 1=dark back vowel like "oh/oo", see
            # CREE_PHONEME_PROFILES in phonetic_analysis.py) but nothing
            # here ever actually read it, it reached this function and
            # was simply never used. brightness's shelf is a broad tilt
            # across everything above ~3.2kHz; this is different and
            # complementary, a single resonant peak that actually SLIDES
            # in frequency with vowel_color, from a bright ~2400Hz "ee"-
            # ish formant down to a dark ~900Hz "oh/oo"-ish one, which
            # reads as the vowel itself shifting rather than a tone
            # control moving. Skipped near dead-center (0.45-0.55) so an
            # ordinary, unremarkable vowel doesn't get colored for no
            # reason, this is for when something (contour_following's
            # continuous lean, or the Cree phoneme classifier itself)
            # has actually pushed it toward one end or the other.
            if abs(decision.vowel_color - 0.5) > 0.05:
                formant_hz = 2400.0 - decision.vowel_color * 1500.0  # 0 -> 2400Hz, 1 -> 900Hz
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
                peak = np.max(np.abs(audio))
                if peak > 0:
                    audio /= peak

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
        """Schroeder-style room. `normalize=False` keeps the wet signal's level.

        The wet buffer is divided by its own peak so that `wet_amount` means the
        same blend at any input level. That is a per-buffer scale, so a stem
        (see `synthesize_stems`) is given the same wet/dry weighting without it.
        """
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
                peak = np.max(np.abs(wet))
                if peak > 0:
                    wet /= peak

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
            # Equal-power (constant perceived loudness through the
            # blend) rather than the plain linear ramp used for a
            # same-word pitch move. A linear crossfade between two
            # DIFFERENT recorded words has an audible dip in the middle
            # (loudness bottoms out around 0.5+0.5 instead of staying
            # constant), which reads as a little gap between "one sound
            # stopping" and "another starting", exactly the abrupt
            # jump-cut this exists to avoid. The sin/cos pair keeps
            # combined energy roughly constant throughout the blend.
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