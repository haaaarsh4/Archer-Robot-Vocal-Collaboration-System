import asyncio
import concurrent.futures
import dataclasses
import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from collections import OrderedDict
from typing import Optional
import threading
import time
import queue as _queue
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf
import uvicorn
from scipy.signal import butter, lfilter
from fastapi import FastAPI, File, Form, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

_archer_home = os.environ.get("ARCHER_HOME")
if _archer_home and os.path.isdir(_archer_home):
    os.chdir(_archer_home)

app = FastAPI()
FRONTEND_DIR = Path(__file__).parent / "frontend"
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.middleware("http")
async def fresh_frontend(request: Request, call_next):
    response = await call_next(request)
    if request.url.path.startswith("/static/") or \
            response.headers.get("content-type", "").startswith("text/html"):
        response.headers["Cache-Control"] = "no-cache, must-revalidate"
    return response

@app.on_event("startup")
async def _prewarm_rmvpe():
    from config.config_loader import get_config
    cfg = get_config()
    if not cfg.get("pitch", {}).get("rmvpe", {}).get("prewarm", True):
        return

    def _load():
        try:
            from analysis.pitch_detector import PitchDetector
            pd = PitchDetector()
            active = pd.set_method("rmvpe")
            if active == "rmvpe":
                print("[startup] RMVPE pre-warmed and ready.")
            else:
                print("[startup] RMVPE pre-warm skipped (see error above, "
                      "check pitch.rmvpe.model_path in config.yaml).")
        except Exception as e:
            print(f"[startup] RMVPE pre-warm failed: {e}")

        threading.Thread(target=_load, daemon=True).start()

@app.on_event("startup")
async def _warm_chat_model():
    try:
        from config.config_loader import get_config
        if not get_config().get("chat", {}).get("warm_on_startup", True):
            print("[startup] chat model warm-up off (chat.warm_on_startup: false).")
            return
    except Exception as e:  # noqa: BLE001
        print(f"[startup] could not read chat.warm_on_startup: {e}")

    def _load():
        try:
            from chat.chat_api import warm_chat_model
            if warm_chat_model():
                print("[startup] Archer chat model loaded and held.")
            else:
                print("[startup] Archer chat model not warmed (see the log above).")
        except Exception as e:  # noqa: BLE001
            print(f"[startup] chat model warm-up failed: {e}")

    threading.Thread(target=_load, daemon=True).start()

broadcast_queue: _queue.Queue = _queue.Queue(maxsize=64)
pipeline_running = False
pipeline_stop_event = threading.Event()

AUDIO_AVAILABLE = False
try:
    import pyaudio as _pyaudio
    _p = _pyaudio.PyAudio()
    _p.terminate()
    AUDIO_AVAILABLE = True
except Exception:
    pass

translator = None
translator_load_error = None
try:
    from translation.translate_transformer import NeuralTranslator
    translator = NeuralTranslator()
    print("Translation model loaded successfully.")
except Exception as e:
    translator_load_error = str(e)
    print(f"Translation model not loaded: {translator_load_error}")
    print("Check that data/models/transformer_mt.pt, spm.model, and "
          "spm_config.json exist relative to your project root.")

sentiment_analyzer = None
sentiment_load_error = None
roberta_sentiment = None
roberta_load_error = None

SENTIMENT_MODEL_DIR = "data/models/sentiment-roberta"

sentiment_analyzer = None
sentiment_load_error = None
roberta_sentiment = None
roberta_load_error = None

if not os.path.isdir(SENTIMENT_MODEL_DIR):
    roberta_load_error = (
        f"{SENTIMENT_MODEL_DIR} not found. Run 'python scripts/downloads/download_sentiment_model.py' once "
        "first (needs internet access to huggingface.co, one-time only) to populate it. "
        "server.py itself never downloads this model or makes any network call for it."
    )
    print(f"RoBERTa sentiment model not loaded: {roberta_load_error}")
    print("Falling back to VADER in the meantime.")
else:
    try:
        from transformers import pipeline as _hf_pipeline
        roberta_sentiment = _hf_pipeline(
            "sentiment-analysis",
            model=SENTIMENT_MODEL_DIR,
            tokenizer=SENTIMENT_MODEL_DIR,
            top_k=None,
            local_files_only=True,
        )
        print(f"Sentiment analyzer (RoBERTa) loaded from local files at {SENTIMENT_MODEL_DIR}.")
    except Exception as e:
        roberta_load_error = str(e)
        print(f"RoBERTa sentiment model failed to load from {SENTIMENT_MODEL_DIR}: {roberta_load_error}")
        print("Falling back to VADER. If the directory looks right but this still fails, "
              "try re-running scripts/downloads/download_sentiment_model.py, it may be an incomplete download.")

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    sentiment_analyzer = SentimentIntensityAnalyzer()
    print("Sentiment analyzer (VADER, fallback) loaded successfully.")
except Exception as e:
    sentiment_load_error = str(e)
    print(f"VADER fallback not loaded either: {sentiment_load_error}")
    print("Run: pip install vaderSentiment")

_INTENSIFIERS = {
    "very", "extremely", "so", "really", "deeply", "utterly", "completely",
    "totally", "absolutely", "incredibly", "always", "never", "forever",
}


def _roberta_valence(text: str):
    if roberta_sentiment is None:
        return None
    scores = {row["label"].lower(): row["score"] for row in roberta_sentiment(text)[0]}
    pos = scores.get("positive", 0.0)
    neg = scores.get("negative", 0.0)
    neu = scores.get("neutral", 0.0)
    valence = max(-1.0, min(1.0, pos - neg))
    emotional_charge = max(0.0, min(1.0, 1.0 - neu))
    return valence, emotional_charge

def score_sentiment(text: str, vocal: dict = None) -> dict:
    text = (text or "").strip()
    if not text:
        return {"error": "No text provided"}

    roberta_result = _roberta_valence(text)
    if roberta_result is not None:
        valence, model_charge = roberta_result
        engine = "roberta"
    elif sentiment_analyzer is not None:
        scores = sentiment_analyzer.polarity_scores(text)
        valence = max(-1.0, min(1.0, scores["compound"]))
        model_charge = scores["pos"] + scores["neg"]
        engine = "vader-fallback"
    else:
        return {"error": f"No sentiment backend loaded. RoBERTa: {roberta_load_error}. VADER: {sentiment_load_error}"}

    words = text.split()
    intensifier_hits = sum(1 for w in words if w.strip(".,!?").lower() in _INTENSIFIERS)
    exclaim = text.count("!")
    caps_words = sum(1 for w in words if len(w) > 2 and w.isupper())
    length_factor = 1.0 if len(words) <= 6 else max(0.4, 6 / len(words))

    text_arousal_raw = (
        0.55 * model_charge
        + 0.12 * min(intensifier_hits, 3)
        + 0.12 * min(exclaim, 2)
        + 0.10 * min(caps_words, 2)
    ) * length_factor
    text_arousal = max(0.0, min(1.0, text_arousal_raw))

    audio_arousal = None
    if vocal:
        pitch_component = max(0.0, min(1.0, (vocal.get("pitch_range_semitones") or 0.0) / 24.0))
        loudness_component = max(0.0, min(1.0, vocal.get("rms_mean") or 0.0))
        dynamics_component = max(0.0, min(1.0, (vocal.get("rms_variance") or 0.0) * 8.0))
        audio_arousal = round(
            0.40 * loudness_component + 0.40 * pitch_component + 0.20 * dynamics_component, 3
        )

    arousal = round((text_arousal + audio_arousal) / 2.0, 3) if audio_arousal is not None else round(text_arousal, 3)

    if valence > 0.15:
        emotion = "joy"
        desc = "Positive tone detected in the translation."
        interval = "+4 (major 3rd)" if arousal > 0.5 else "+7 (5th)"
        osc = "triangle"
    elif valence < -0.15:
        emotion = "grief"
        desc = "Negative/sorrowful tone detected in the translation."
        interval = "+3 (minor 3rd)"
        osc = "sine"
    else:
        emotion = "neutral"
        desc = "No strong positive or negative tone detected."
        interval = "+7 (5th)"
        osc = "sine"

    vibrato = "3.5 Hz" if valence < -0.15 else "off"

    led_by_emotion = {
        "joy":     {"color": "#059669", "border": "#059669", "bg": "rgba(5,150,105,0.12)",  "pupil": "18px"},
        "grief":   {"color": "#818cf8", "border": "#818cf8", "bg": "rgba(129,140,248,0.10)", "pupil": "12px"},
        "neutral": {"color": "var(--muted)", "border": "var(--border)", "bg": "var(--bg3)",  "pupil": "14px"},
    }
    led = led_by_emotion[emotion]

    return {
        "text": text,
        "engine": engine,
        "valence": round(valence, 3),
        "arousal": arousal,
        "text_arousal": round(text_arousal, 3),
        "audio_arousal": audio_arousal,
        "emotion": emotion,
        "description": desc,
        "interval": interval,
        "osc": osc,
        "vibrato": vibrato,
        "led": led,
        "vader_raw": scores if engine == "vader-fallback" else None,
    }

WHISPER_MODEL_DIR = "data/models/whisper"

MIC_WHISPER_MODEL_SIZE = "small.en"
MIC_WHISPER_MODEL_DIR = "data/models/faster-whisper-small.en"
TRACK_WHISPER_MODEL_SIZE = "large-v3-turbo"
TRACK_WHISPER_MODEL_DIR = "data/models/faster-whisper-large-v3-turbo"


def _whisper_compute_device() -> tuple:
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda", "float16"
    except Exception as e:
        print(f"[transcribe] CUDA check failed, staying on CPU ({e})")
    return "cpu", "int8"

def _load_faster_whisper_backend(model_size: str, model_dir: str, legacy_checkpoint: str,
                                  num_workers: int = 1, max_cpu_fraction: float = 1.0):
    if os.path.isdir(model_dir):
        try:
            from faster_whisper import WhisperModel
            device, compute_type = _whisper_compute_device()
            extra_kwargs = {}
            if num_workers > 1:
                cpu_count = os.cpu_count() or 4
                budget = max(num_workers, int(cpu_count * max_cpu_fraction))
                extra_kwargs["num_workers"] = num_workers
                extra_kwargs["cpu_threads"] = max(1, budget // num_workers)
            try:
                model = WhisperModel(model_size, device=device, compute_type=compute_type,
                                      download_root=model_dir, local_files_only=True, **extra_kwargs)
            except Exception as e:
                if device == "cuda":
                    print(f"faster-whisper ({model_size}) failed to load on CUDA ({e}); falling back to CPU/int8.")
                    model = WhisperModel(model_size, device="cpu", compute_type="int8",
                                          download_root=model_dir, local_files_only=True, **extra_kwargs)
                    device, compute_type = "cpu", "int8"
                else:
                    raise
            print(f"faster-whisper ({model_size}, {compute_type}, {device.upper()}, "
                  f"num_workers={num_workers}) loaded from local files at {model_dir}.")
            return model, "faster", None
        except Exception as e:
            print(f"faster-whisper ({model_size}) failed to load ({e}); trying legacy openai-whisper.")

    if os.path.isfile(legacy_checkpoint):
        try:
            import whisper as _whisper
            model = _whisper.load_model(legacy_checkpoint)
            print(f"[legacy backend] openai-whisper loaded from local files at {legacy_checkpoint}.")
            return model, "openai", None
        except Exception as e:
            return None, None, str(e)

    error = (
        f"Neither faster-whisper ({model_dir}) nor the legacy checkpoint ({legacy_checkpoint}) "
        f"were found. Run 'python scripts/downloads/download_whisper_model.py' once (needs internet, one-time "
        f"only)."
    )
    print(f"Whisper model not loaded ({model_size}): {error}")
    return None, None, error

_legacy_whisper_checkpoint = os.path.join(WHISPER_MODEL_DIR, "base.en.pt")

VOICE_ONLY = os.environ.get("ARCHER_VOICE_ONLY") == "1"

if VOICE_ONLY:
    whisper_model_mic = whisper_backend_mic = whisper_model_track = whisper_backend_track = None
    whisper_load_error_mic = whisper_load_error_track = "voice-only startup"
else:
    whisper_model_mic, whisper_backend_mic, whisper_load_error_mic = _load_faster_whisper_backend(
      MIC_WHISPER_MODEL_SIZE, MIC_WHISPER_MODEL_DIR, _legacy_whisper_checkpoint
    )
    whisper_model_track, whisper_backend_track, whisper_load_error_track = _load_faster_whisper_backend(
      TRACK_WHISPER_MODEL_SIZE, TRACK_WHISPER_MODEL_DIR, _legacy_whisper_checkpoint,
      num_workers=min(4, os.cpu_count() or 1)
    )
if whisper_model_track is None and whisper_model_mic is not None:
    print("Track-upload model not available; falling back to the mic model for /api/transcribe/annotated too "
          "(less accurate than large-v3-turbo would be, run scripts/downloads/download_whisper_model.py to fix this).")
    whisper_model_track, whisper_backend_track = whisper_model_mic, whisper_backend_mic

whisper_model = whisper_model_mic or whisper_model_track
whisper_backend = whisper_backend_mic or whisper_backend_track
whisper_load_error = whisper_load_error_mic or whisper_load_error_track

_track_whisper_lock = threading.Lock()


def _ensure_track_whisper():
    global whisper_model_track, whisper_backend_track, whisper_load_error_track
    if whisper_model_track is not None:
        return whisper_model_track
    with _track_whisper_lock:
        if whisper_model_track is not None:
            return whisper_model_track
        model, backend, error = _load_faster_whisper_backend(
            TRACK_WHISPER_MODEL_SIZE, TRACK_WHISPER_MODEL_DIR,
            _legacy_whisper_checkpoint,
            num_workers=min(4, os.cpu_count() or 1))
        if model is None and whisper_model_mic is not None:
            print("Track-upload model not available; falling back to the mic model for "
                  "/api/transcribe/annotated too (less accurate than large-v3-turbo).")
            model, backend = whisper_model_mic, whisper_backend_mic
            error = None
        whisper_model_track, whisper_backend_track = model, backend
        whisper_load_error_track = error
        return model

_mic_whisper_lock = threading.Lock()


def _ensure_mic_whisper():
    global whisper_model_mic, whisper_backend_mic, whisper_load_error_mic
    if whisper_model_mic is not None:
        return whisper_model_mic
    with _mic_whisper_lock:
        if whisper_model_mic is not None:
            return whisper_model_mic
        model, backend, error = _load_faster_whisper_backend(
            MIC_WHISPER_MODEL_SIZE, MIC_WHISPER_MODEL_DIR,
            _legacy_whisper_checkpoint)
        if model is None and whisper_model_track is not None:
            model, backend = whisper_model_track, whisper_backend_track
            error = None
        whisper_model_mic, whisper_backend_mic = model, backend
        whisper_load_error_mic = error
        return model

VOSK_MODEL_DIR = "data/models/vosk-model-en-us-0.22"
vosk_model = None
vosk_load_error = None
if os.path.isdir(VOSK_MODEL_DIR) and not VOICE_ONLY:
    try:
        from vosk import Model as VoskModel, SetLogLevel as _vosk_set_log_level
        _vosk_set_log_level(-1)
        vosk_model = VoskModel(VOSK_MODEL_DIR)
        print(f"Vosk streaming model loaded from local files at {VOSK_MODEL_DIR} (instant local live captions enabled).")
    except Exception as e:
        vosk_load_error = str(e)
        print(f"Vosk failed to load: {vosk_load_error}")
else:
    vosk_load_error = (
        f"{VOSK_MODEL_DIR} not found. Run 'python scripts/downloads/download_vosk_model.py' once (needs internet, "
        "one-time only) to enable instant local live captions. Optional, everything else in this "
        "file works without it."
    )
    print(f"Vosk not loaded: {vosk_load_error}")

harmony_engine = None
harmony_load_error = None
try:
    from synthesis.harmony_engine import HarmonyEngine
    harmony_engine = HarmonyEngine()
    print("Shared HarmonyEngine initialized (sovereignty + mode selection live here).")
except Exception as e:
    harmony_load_error = str(e)
    print(f"HarmonyEngine not loaded: {harmony_load_error}")

synthesizer = None
synthesizer_load_error = None
try:
    from synthesis.vocable_synthesizer import VocableSynthesizer
    synthesizer = VocableSynthesizer()
    if harmony_engine is not None:
        harmony_engine.set_synthesizer(synthesizer)
        print("Shared VocableSynthesizer initialized and wired to HarmonyEngine.")
    else:
        print("VocableSynthesizer created but HarmonyEngine not loaded yet.")
except Exception as e:
    synthesizer_load_error = str(e)
    print(f"VocableSynthesizer not loaded: {synthesizer_load_error}")

neural_timbre = None
neural_timbre_load_error = None
try:
    from synthesis.neural_timbre import NeuralTimbreConverter
    neural_timbre = NeuralTimbreConverter()
    if neural_timbre.enabled:
        print("NeuralTimbreConverter loaded and enabled.")
    else:
        print("NeuralTimbreConverter loaded but disabled/inactive "
              "(see synthesis.neural in config.yaml), using pure DSP voice output.")
except Exception as e:
    neural_timbre_load_error = str(e)
    print(f"NeuralTimbreConverter not loaded: {neural_timbre_load_error}")
    print("This is non-fatal, the pipeline runs on pure DSP synthesis without it.")

try:
    from chat.chat_api import router as chat_router
    app.include_router(chat_router)
    print("Chat router mounted at /api/chat (backend readiness checked lazily on first call).")
except Exception as e:
    print(f"Chat router not mounted: {e}")
    print("This is non-fatal, the rest of the app runs without the chatbot.")

_sing_song_engine = None
_sing_song_engine_error = None


def _get_sing_song_engine():
    global _sing_song_engine, _sing_song_engine_error
    if _sing_song_engine is not None:
        return _sing_song_engine
    try:
        from sing_song import SingSongEngine
        from sing_song.config import load_sing_song_config

        cfg = load_sing_song_config()
        _sing_song_engine = SingSongEngine(cfg)
        _sing_song_engine_error = None
        return _sing_song_engine
    except Exception as e:  # noqa: BLE001
        _sing_song_engine_error = str(e)
        raise

def _wav_bytes(audio, sample_rate: int) -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, audio, sample_rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()

def _load_take(raw: bytes, sample_rate: int):
    import librosa

    take, _ = librosa.load(io.BytesIO(raw), sr=sample_rate, mono=True)
    return np.asarray(take, dtype=np.float32)

SINGSONG_BUILTIN_BAND = "round_dance"


_singsong_render_cache: dict[str, dict] = {}
_SINGSONG_RENDER_CACHE_LIMIT = 4


_REFERENCE_KEY_CACHE: dict[str, tuple[str | None, float | None]] = {}
_REFERENCE_TEMPO_CACHE: dict[str, tuple[float, float] | None] = {}
_TAKE_TEMPO_CACHE: dict[str, tuple[float, float] | None] = {}
_REFERENCE_GROOVE_CACHE: dict[str, tuple[float, ...] | None] = {}
_REFERENCE_CACHE_LIMIT = 8


def _reference_music(reference: bytes | None) -> tuple[str | None, float | None]:
    if not reference:
        return None, None
    digest = hashlib.sha256(reference).hexdigest()
    if digest in _REFERENCE_KEY_CACHE:
        return _REFERENCE_KEY_CACHE[digest]
    result: tuple[str | None, float | None] = (None, None)
    try:
        import librosa
        from mysong.theory import key_scores

        y, sr = librosa.load(io.BytesIO(reference), sr=22050, mono=True)
        y = np.asarray(y, dtype=np.float32)
        if y.size and float(np.sqrt(np.mean(y * y))) >= 1e-4:
            chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
            if chroma.size:
                scored = key_scores(np.asarray(chroma.sum(axis=1), dtype=np.float64))
                best_key, best = scored[0]
                second = scored[1][1] if len(scored) > 1 else 0.0
                confidence = float(np.clip((best - second) / 0.25, 0.0, 1.0))
                result = (best_key.name(), confidence)
    except Exception as e:  # noqa: BLE001
        print(f"[reference] could not read the song's key ({e}); using the vocal's key")
    if len(_REFERENCE_KEY_CACHE) >= _REFERENCE_CACHE_LIMIT:
        _REFERENCE_KEY_CACHE.pop(next(iter(_REFERENCE_KEY_CACHE)))
    _REFERENCE_KEY_CACHE[digest] = result
    return result

def _accompaniment_present(reference: bytes | None) -> bool:
    if not reference:
        return False
    try:
        import librosa

        y, sr = librosa.load(io.BytesIO(reference), sr=22050, mono=True)
        y = np.asarray(y, dtype=np.float32)
        return y.size > 0 and float(np.sqrt(np.mean(y * y))) >= 1e-3
    except Exception:  # noqa: BLE001
        return False

def _reference_tempo(reference: bytes | None,
                     use_beat_track: bool = True,
                     allow_fold: bool = True) -> tuple[float, float] | None:
    if not reference:
        return None
    mode = "track" if use_beat_track else "voice"
    fold = "fold" if allow_fold else "nofold"
    digest = hashlib.sha256(reference).hexdigest() + f"|{mode}|{fold}"
    if digest in _REFERENCE_TEMPO_CACHE:
        return _REFERENCE_TEMPO_CACHE[digest]
    result: tuple[float, float] | None = None
    try:
        import librosa
        from mysong.melody import estimate_tempo

        y, sr = librosa.load(io.BytesIO(reference), sr=22050, mono=True)
        y = np.asarray(y, dtype=np.float32)
        if y.size and float(np.sqrt(np.mean(y * y))) >= 1e-4:
            if use_beat_track:
                hop = 256
                onset = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
                _, beats = librosa.beat.beat_track(
                    onset_envelope=onset, sr=sr, hop_length=hop,
                    start_bpm=120.0, trim=False,
                )
                times = librosa.frames_to_time(beats, sr=sr, hop_length=hop)
                if len(times) >= 4:
                    period, offset = np.polyfit(
                        np.arange(len(times), dtype=np.float64), times, 1
                    )
                    bpm = 60.0 / float(period)
                    if 55.0 <= bpm <= 200.0:
                        if allow_fold:
                            estimate = estimate_tempo(
                                y, sr, start_bpm=120.0, beat_offset=None
                            )
                            factor = (
                                int(round(math.log2(bpm / estimate.bpm)))
                                if estimate.bpm > 0 else 0
                            )
                            refined = bpm / (2.0 ** max(-1, min(1, factor)))
                            if 0.95 * estimate.bpm <= refined <= 1.05 * estimate.bpm:
                                bpm = refined
                        result = (float(bpm), max(0.0, float(offset)))
            if result is None:
                tempo = estimate_tempo(y, sr, start_bpm=120.0, beat_offset=None)
                result = (float(tempo.bpm), float(tempo.beat_offset))
    except Exception as e:  # noqa: BLE001
        print(f"[reference] could not read the song's beat ({e}); using the take's tempo")
    if len(_REFERENCE_TEMPO_CACHE) >= _REFERENCE_CACHE_LIMIT:
        _REFERENCE_TEMPO_CACHE.pop(next(iter(_REFERENCE_TEMPO_CACHE)))
    _REFERENCE_TEMPO_CACHE[digest] = result
    return result

def _reference_groove(source: bytes | None,
                      tempo: tuple[float, float] | None,
                      meter: float = 4.0) -> tuple[float, ...] | None:
    if not source or tempo is None:
        return None
    digest = (hashlib.sha256(source).hexdigest()
              + f"|{float(tempo[0]):.3f}|{float(tempo[1]):.3f}|{float(meter):.2f}")
    if digest in _REFERENCE_GROOVE_CACHE:
        return _REFERENCE_GROOVE_CACHE[digest]
    result: tuple[float, ...] | None = None
    try:
        import librosa

        y, sr = librosa.load(io.BytesIO(source), sr=22050, mono=True)
        y = np.asarray(y, dtype=np.float32)
        if y.size:
            hop = 256
            onset = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
            bpm, offset = float(tempo[0]), max(0.0, float(tempo[1]))
            period = 60.0 / max(bpm, 1e-6)
            beats = int((len(y) / sr - offset) / period)
            if beats >= int(meter) * 2:
                profile = np.zeros(int(meter), dtype=np.float64)
                counts = np.zeros(int(meter), dtype=np.float64)
                for index in range(beats):
                    frame = int(round((offset + index * period) * sr / hop))
                    low = max(0, frame - 2)
                    high = min(len(onset), frame + 3)
                    if high <= low:
                        continue
                    strength = float(np.max(onset[low:high]))
                    profile[index % int(meter)] += strength
                    counts[index % int(meter)] += 1.0
                profile /= np.maximum(counts, 1.0)
                peak = float(np.max(profile))
                if peak > 1e-6:
                    result = tuple(float(value / peak) for value in profile)
    except Exception as e:  # noqa: BLE001
        print(f"[reference] could not read the song's accents ({e}); using the band's own")
    if len(_REFERENCE_GROOVE_CACHE) >= _REFERENCE_CACHE_LIMIT:
        _REFERENCE_GROOVE_CACHE.pop(next(iter(_REFERENCE_GROOVE_CACHE)))
    _REFERENCE_GROOVE_CACHE[digest] = result
    return result

def _take_tempo(raw: bytes) -> tuple[float, float] | None:
    digest = hashlib.sha256(raw).hexdigest()
    if digest in _TAKE_TEMPO_CACHE:
        return _TAKE_TEMPO_CACHE[digest]
    result: tuple[float, float] | None = None
    try:
        import librosa
        from mysong.melody import estimate_tempo

        y, sr = librosa.load(io.BytesIO(raw), sr=22050, mono=True)
        y = np.asarray(y, dtype=np.float32)
        if y.size:
            tempo = estimate_tempo(y, sr, start_bpm=120.0, beat_offset=None)
            result = (float(tempo.bpm), float(tempo.beat_offset))
    except Exception as e:  # noqa: BLE001
        print(f"[reference] could not read the take's tempo ({e})")
    if len(_TAKE_TEMPO_CACHE) >= _REFERENCE_CACHE_LIMIT:
        _TAKE_TEMPO_CACHE.pop(next(iter(_TAKE_TEMPO_CACHE)))
    _TAKE_TEMPO_CACHE[digest] = result
    return result

def _singsong_render_both(raw: bytes, band: str, reference: bytes | None = None,
                          tempo_reference: bytes | None = None) -> dict[str, object]:
    from mysong.accompaniment import (
        band_placement_gain_db,
        level_band_stem,
        mix_with_vocal,
    )

    engine = None
    try:
        candidate = _get_sing_song_engine()
        candidate.load()
        engine = candidate
    except Exception as e:  # noqa: BLE001
        print(f"SingSong: trained cascade unavailable ({e}); using the built-in band engine")

    if engine is None:
        from mysong.pipeline import create_song

        model = _get_mysong_model()
        ref_key, ref_key_conf = _reference_music(reference)
        mix = _accompaniment_present(tempo_reference)
        tempo = (_reference_tempo(reference, mix)
                 or _reference_tempo(tempo_reference, True, allow_fold=False)
                 or _take_tempo(raw))
        take_bpm, take_offset = tempo if tempo else (None, None)
        groove_source = tempo_reference if mix else reference
        groove = _reference_groove(groove_source, tempo)
        with tempfile.TemporaryDirectory(prefix="singsong-") as tmp:
            path = Path(tmp) / "take.wav"
            path.write_bytes(raw)
            project = create_song(
                str(path),
                model=model,
                key=ref_key,
                bpm=take_bpm,
                beat_offset=take_offset,
                arrangement_style=band or SINGSONG_BUILTIN_BAND,
                sample_rate=44100,
                render=True,
                groove=groove,
            )
        if ref_key_conf is not None:
            project.harmony.key_confidence = float(ref_key_conf)
        sr = project.sample_rate
        headers = _mysong_readouts(project)
        headers.update({
            "X-SingSong-Engine": "built-in",
            "X-SingSong-Band": band or SINGSONG_BUILTIN_BAND,
            "X-SingSong-Device": "symbolic band engine",
            "X-SingSong-Duration": f"{len(project.mix) / max(sr, 1):.1f}",
            "X-SingSong-Windows": "1",
            "X-SingSong-Band-Gain-Db": f"{float(project.band_placement_db):.2f}",
        })
        return {
            "mix": _wav_bytes(project.mix, sr),
            "band": _wav_bytes(project.band_stem, sr),
            "headers": headers,
        }

    instrumental_wav, result = engine.render_bytes(raw, return_mix=False)
    instrumental, sample_rate = sf.read(
        io.BytesIO(instrumental_wav), dtype="float32", always_2d=True
    )
    if instrumental.shape[1] > 1:
        instrumental = instrumental.mean(axis=1)
    take = _load_take(raw, sample_rate)
    from mysong.pipeline import fit_band_to_take

    instrumental = fit_band_to_take(instrumental, int(len(take)), sample_rate)
    return {
        "mix": _wav_bytes(
            mix_with_vocal(instrumental, take, sample_rate=sample_rate), sample_rate
        ),
        "band": _wav_bytes(level_band_stem(instrumental), sample_rate),
        "headers": {
            "X-SingSong-Engine": "neural",
            "X-SingSong-Device": str(result.get("device", "")),
            "X-SingSong-Duration": f"{len(take) / max(sample_rate, 1):.1f}",
            "X-SingSong-Windows": str(len(result.get("windows", []))),
            "X-SingSong-Band-Gain-Db": (
                f"{float(band_placement_gain_db(take, sample_rate=sample_rate)):.2f}"
            ),
        },
    }

@app.get("/singsong/status")
def singsong_status():
    try:
        engine = _get_sing_song_engine()
    except Exception as e:  # noqa: BLE001
        return JSONResponse({
            "enabled": False, "ready": False, "loaded": False,
            "error": str(e),
            "band_available": True, "engine": "built-in",
            "band": SINGSONG_BUILTIN_BAND,
        }, status_code=200)
    status = engine.status()
    if _sing_song_engine_error:
        status["error"] = _sing_song_engine_error
    status["band_available"] = True
    status["engine"] = "neural" if status.get("ready") else "built-in"
    status["band"] = SINGSONG_BUILTIN_BAND
    return status

@app.get("/singsong")
def singsong_page():
    return RedirectResponse(url="/live-demo#singsong", status_code=307)

@app.post("/api/singsong/render")
async def singsong_render(
    file: UploadFile = File(...),
    return_mix: bool = Form(True),
    band: str = Form(SINGSONG_BUILTIN_BAND),
    reference: UploadFile | None = File(None),
    tempo_reference: UploadFile | None = File(None),
):
    raw = await file.read()
    if not raw:
        return JSONResponse({"error": "empty upload"}, status_code=400)
    reference_raw = await reference.read() if reference is not None else None
    tempo_reference_raw = await tempo_reference.read() if tempo_reference is not None else None

    cache_key = "|".join([
        hashlib.sha256(raw).hexdigest(),
        band or SINGSONG_BUILTIN_BAND,
        hashlib.sha256(reference_raw or b"").hexdigest(),
        hashlib.sha256(tempo_reference_raw or b"").hexdigest(),
    ])
    entry = _singsong_render_cache.get(cache_key)
    if entry is None:
        try:
            entry = await asyncio.to_thread(
                _singsong_render_both, raw, band, reference_raw, tempo_reference_raw
            )
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            return JSONResponse({"error": f"SingSong render failed: {e}"}, status_code=500)
        if len(_singsong_render_cache) >= _SINGSONG_RENDER_CACHE_LIMIT:
            _singsong_render_cache.pop(next(iter(_singsong_render_cache)))
        _singsong_render_cache[cache_key] = entry

    headers = dict(entry["headers"])
    headers["X-SingSong-Mode"] = "mix" if return_mix else "instrumental"
    return Response(
        content=entry["mix"] if return_mix else entry["band"],
        media_type="audio/wav",
        headers=headers,
    )

_mysong_model = None
_mysong_model_path = None
_mysong_model_error = None
_mysong_lock = threading.Lock()


def _get_mysong_model():
    global _mysong_model, _mysong_model_path, _mysong_model_error
    if _mysong_model is not None:
        return _mysong_model
    if _mysong_model_error is not None:
        raise RuntimeError(_mysong_model_error)
    try:
        from mysong.model import MySongModel

        root = Path(__file__).parent
        candidates = [
            root / "data" / "mysong" / "model" / "mysong.npz",
            root / "data" / "mysong" / "model" / "mysong_large.npz",
        ]
        model_path = next((path for path in candidates if path.exists()), None)
        if model_path is None:
            raise FileNotFoundError(
                "no MySong model found; train one with `python -m mysong.cli train` "
                "or place mysong.npz in data/mysong/model/"
            )
        _mysong_model = MySongModel.load(model_path)
        _mysong_model_path = model_path
        return _mysong_model
    except Exception as e:  # noqa: BLE001
        _mysong_model_error = str(e)
        raise

_mysong_render_cache: "dict[str, dict]" = {}
_MYSONG_RENDER_CACHE_LIMIT = 4


def _run_mysong_render(path: Path, style: str, key: str, return_mix: bool,
                       band_gain_db: float = 0.0, vocal_gain_db: float = 0.0,
                       bpm: float | None = None, beat_offset: float | None = None,
                       groove: tuple[float, ...] | None = None):
    from mysong.pipeline import create_song

    model = _get_mysong_model()
    with _mysong_lock:
        return create_song(
            str(path),
            model=model,
            key=None if (key or "auto").strip().lower() == "auto" else key,
            bpm=bpm,
            beat_offset=beat_offset,
            arrangement_style=style or "hand_drum",
            mix_vocal=return_mix,
            sample_rate=44100,
            render=True,
            band_gain_db=float(band_gain_db),
            vocal_gain_db=float(vocal_gain_db),
            groove=groove,
        )

def _mysong_readouts(project) -> dict[str, str]:
    notes = list(getattr(project.analysis, "notes", []) or [])
    pitches = sorted(int(n.pitch) for n in notes if getattr(n, "pitch", None) is not None)
    if pitches:
        names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
        low, high = pitches[0], pitches[-1]
        pitch_readout = f"{names[low % 12]}{low // 12 - 1} - {names[high % 12]}{high // 12 - 1}"
    else:
        pitch_readout = "no voiced notes"
    return {
        "X-MySong-Key": project.harmony.key.name(),
        "X-MySong-Pitch-Range": pitch_readout,
        "X-MySong-Key-Confidence": f"{float(project.harmony.key_confidence):.2f}",
        "X-MySong-Tempo-Confidence": f"{float(project.analysis.tempo.confidence):.2f}",
        "X-MySong-Tempo": f"{project.analysis.tempo.bpm:.1f}",
        "X-MySong-Segments": str(len(project.harmony.segments)),
        "X-MySong-Summary": project.harmony.summary()[:900],
        "X-MySong-Style": project.arrangement.style.name,
        "X-MySong-Duration": f"{len(project.mix) / max(project.sample_rate, 1):.1f}",
    }

@app.get("/api/mysong/status")
def mysong_status():
    try:
        model = _get_mysong_model()
    except Exception as e:  # noqa: BLE001
        return JSONResponse({
            "enabled": False,
            "ready": False,
            "error": str(e),
        }, status_code=200)
    tagger_meta = model.meta.config.get("tagger", {}) if model.meta else {}
    from mysong.accompaniment import ArrangementStyle

    groups = {
        "bands": [name for name in ArrangementStyle.INDIGENOUS],
        "other": [name for name in ArrangementStyle.presets()
                  if name not in ArrangementStyle.INDIGENOUS],
    }
    return {
        "enabled": True,
        "ready": True,
        "model": str(_mysong_model_path or ""),
        "songs": model.meta.songs,
        "transitions": model.meta.transitions,
        "tagger": model.tagger is not None,
        "tagger_extra_scores": tagger_meta.get("extra_scores", 0),
        "key_classifier": model.key_classifier is not None,
        "styles": groups["bands"] + groups["other"],
        "styles_grouped": groups,
    }

@app.post("/api/mysong/render")
async def mysong_render(
    file: UploadFile = File(...),
    style: str = Form("hand_drum"),
    key: str = Form("auto"),
    return_mix: bool = Form(True),
    band_gain_db: float = Form(0.0),
    vocal_gain_db: float = Form(0.0),
    reference: UploadFile | None = File(None),
    tempo_reference: UploadFile | None = File(None),
):
    raw = await file.read()
    if not raw:
        return JSONResponse({"error": "empty upload"}, status_code=400)
    suffix = Path(file.filename or "take.wav").suffix.lower()
    if suffix not in {".wav", ".wave", ".flac", ".ogg", ".mp3", ".m4a", ".aiff", ".aif"}:
        suffix = ".wav"

    def encode(audio, rate):
        buffer = io.BytesIO()
        sf.write(buffer, audio, rate, format="WAV", subtype="PCM_16")
        return buffer.getvalue()

    reference_raw = await reference.read() if reference is not None else None
    tempo_reference_raw = await tempo_reference.read() if tempo_reference is not None else None
    ref_key, ref_key_conf = _reference_music(reference_raw)
    mix = _accompaniment_present(tempo_reference_raw)
    tempo = (_reference_tempo(reference_raw, mix)
             or _reference_tempo(tempo_reference_raw, True, allow_fold=False)
             or _take_tempo(raw))
    take_bpm, take_offset = tempo if tempo else (None, None)
    groove_source = tempo_reference_raw if mix else reference_raw
    groove = _reference_groove(groove_source, tempo)
    resolved_key = key if (key or "auto").strip().lower() != "auto" else (ref_key or "auto")
    cache_key = "|".join([
        hashlib.sha256(raw).hexdigest(), str(style), str(resolved_key),
        f"{float(band_gain_db):.3f}", f"{float(vocal_gain_db):.3f}",
        hashlib.sha256(reference_raw or b"").hexdigest(),
        hashlib.sha256(tempo_reference_raw or b"").hexdigest(),
    ])
    cached = _mysong_render_cache.get(cache_key)
    project = None
    fresh = False
    try:
        if cached is None:
            with tempfile.TemporaryDirectory(prefix="mysong-") as tmp:
                input_path = Path(tmp) / f"take{suffix}"
                input_path.write_bytes(raw)
                project = await asyncio.to_thread(
                    _run_mysong_render, input_path, style, resolved_key, True,
                    band_gain_db, vocal_gain_db, take_bpm, take_offset, groove,
                )
                if ref_key_conf is not None:
                    project.harmony.key_confidence = float(ref_key_conf)
                band_stem = project.band_stem
                cached = {
                    "mix": encode(project.mix, project.sample_rate),
                    "band": encode(band_stem, project.sample_rate) if band_stem is not None else None,
                    "placement_db": f"{float(project.band_placement_db):.2f}",
                }
                if len(_mysong_render_cache) >= _MYSONG_RENDER_CACHE_LIMIT:
                    _mysong_render_cache.pop(next(iter(_mysong_render_cache)))
                _mysong_render_cache[cache_key] = cached
            fresh = True
        if not return_mix and cached.get("band") is None:
            return JSONResponse(
                {"error": "this render has no band stem; request the mix first"},
                status_code=409,
            )
        wav_bytes = cached["mix"] if return_mix else cached["band"]
    except ValueError as e:
        return JSONResponse({"error": f"MySong could not read that take: {e}"}, status_code=400)
    except Exception as e:  # noqa: BLE001
        if type(e).__name__ in {"NoBackendError", "LibsndfileError"} or not str(e).strip():
            return JSONResponse({
                "error": "MySong could not decode that file. Upload a WAV, FLAC, MP3, OGG or M4A that ffmpeg can read.",
            }, status_code=400)
        import traceback
        traceback.print_exc()
        return JSONResponse({"error": f"MySong render failed: {e}"}, status_code=500)

    if not fresh:
        summary = cached.get("summary", "")
        warnings = list(cached.get("warnings", []))
        pitch_readout = cached.get("pitch", "")
        key_name = cached.get("key", "")
        key_conf = cached.get("key_confidence", "")
        tempo = cached.get("tempo", "")
        tempo_conf = cached.get("tempo_confidence", "")
        segments = cached.get("segments", "")
        style_name = cached.get("style", style)
        duration = cached.get("duration", "")
        return Response(
            content=wav_bytes,
            media_type="audio/wav",
            headers={
                "X-MySong-Key": key_name,
                "X-MySong-Pitch-Range": pitch_readout,
                "X-MySong-Key-Confidence": key_conf,
                "X-MySong-Tempo-Confidence": tempo_conf,
                "X-MySong-Tempo": tempo,
                "X-MySong-Segments": str(segments),
                "X-MySong-Summary": summary,
                "X-MySong-Style": style_name,
                "X-MySong-Mode": "mix" if return_mix else "band",
                "X-MySong-Duration": str(duration),
                "X-MySong-Warnings": str(len(warnings)),
                "X-MySong-Band-Gain-Db": cached.get("placement_db", "0.00"),
            },
        )

    summary = project.harmony.summary()
    warnings = list(project.warnings)
    readouts = _mysong_readouts(project)
    cached.update({
        "summary": summary,
        "warnings": warnings,
        "pitch": readouts["X-MySong-Pitch-Range"],
        "key": readouts["X-MySong-Key"],
        "key_confidence": readouts["X-MySong-Key-Confidence"],
        "tempo": readouts["X-MySong-Tempo"],
        "tempo_confidence": readouts["X-MySong-Tempo-Confidence"],
        "segments": readouts["X-MySong-Segments"],
        "style": readouts["X-MySong-Style"],
        "duration": readouts["X-MySong-Duration"],
    })
    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={
            **readouts,
            "X-MySong-Mode": "mix" if return_mix else "band",
            "X-MySong-Warnings": str(len(warnings)),
            "X-MySong-Band-Gain-Db": f"{float(project.band_placement_db):.2f}",
        },
    )

@app.get("/")
def index():
    return FileResponse(str(FRONTEND_DIR / "index.html"))

@app.get("/architecture")
@app.get("/harmony")
@app.get("/synthesis")
@app.get("/sentiment")
@app.get("/live-demo")
@app.get("/chat")
@app.get("/singsong-guide")
@app.get("/mysong-guide")
@app.get("/measurements")
@app.get("/about")
def spa_routes():
    return FileResponse(str(FRONTEND_DIR / "index.html"))

@app.get("/devices")
def list_devices():
    if not AUDIO_AVAILABLE:
        return {"devices": [], "available": False,
                "message": "Running on a cloud server, local mic not available. Use the browser mic below."}
    try:
        import pyaudio
        p = pyaudio.PyAudio()
        devices = []
        for i in range(p.get_device_count()):
            info = p.get_device_info_by_index(i)
            if info.get("maxInputChannels", 0) > 0:
                devices.append({"index": i, "name": info["name"]})
        p.terminate()
        return {"devices": devices, "available": True}
    except Exception as e:
        return {"devices": [], "available": False, "message": str(e)}

class TranslateRequest(BaseModel):
    text: str

@app.post("/api/translate")
def translate(req: TranslateRequest):
    if translator is None:
        return JSONResponse({"error": f"Model not loaded: {translator_load_error}"}, status_code=503)

    text = (req.text or "").strip()
    if not text:
        return JSONResponse({"error": "No text provided"}, status_code=400)

    try:
        translation = translator.translate(text)
        return {"input": text, "translation": translation}
    except Exception as e:
        return JSONResponse({"error": f"Translation failed: {e}"}, status_code=500)

@app.get("/api/translate/health")
def translate_health():
    return {"status": "ok" if translator else "model_not_loaded", "error": translator_load_error}

CREE_FST_PATH = "data/models/crk-descriptive-analyzer.hfstol"
cree_analyzer_fst = None
cree_fst_load_error = None
try:
    import hfst
    _istr = hfst.HfstInputStream(CREE_FST_PATH)
    cree_analyzer_fst = _istr.read()
    print(f"Cree morphological analyzer loaded ({CREE_FST_PATH}).")
except Exception as e:
    cree_fst_load_error = str(e)
    print(f"Cree morphological analyzer not loaded: {cree_fst_load_error}")
    print("Run: pip install hfst, and make sure "
          f"{CREE_FST_PATH} exists (download from "
          "github.com/UAlbertaALTLab/plains-cree-fsts/releases).")

_CREE_FLAG_RE = re.compile(r"@[^@]*@")

_CREE_ALPHABET = list("acehiklmnopstwyâêîô")


def _clean_analysis_tag(raw: str) -> str:
    return _CREE_FLAG_RE.sub("", raw)

def _extract_lemma_pos(cleaned: str):
    parts = cleaned.split("+")

    def is_marker(p):
        return p.startswith("PV/") or (p.isalpha() and p.isupper())

    lemma = next((p for p in parts if p and not is_marker(p)), parts[0])
    pos_match = re.search(r"\+(N|V|Ipc|Pron|Prop|Adv|Num|Interj)\b", cleaned)
    return lemma, (pos_match.group(1) if pos_match else None)

def _edits1(word: str) -> set:
    splits = [(word[:i], word[i:]) for i in range(len(word) + 1)]
    deletes = [L + R[1:] for L, R in splits if R]
    transposes = [L + R[1] + R[0] + R[2:] for L, R in splits if len(R) > 1]
    replaces = [L + c + R[1:] for L, R in splits if R for c in _CREE_ALPHABET]
    inserts = [L + c + R for L, R in splits for c in _CREE_ALPHABET]
    return set(deletes + transposes + replaces + inserts)

def suggest_cree_word(word: str, deep: bool = False, max_suggestions: int = 5) -> list:
    if cree_analyzer_fst is None or not word:
        return []

    def _found(candidates):
        out = []
        for cand in candidates:
            results = cree_analyzer_fst.lookup(cand)
            if results:
                cleaned = _clean_analysis_tag(results[0][0])
                lemma, pos = _extract_lemma_pos(cleaned)
                out.append({"surface": cand, "lemma": lemma, "pos": pos})
        return out

    ed1 = _edits1(word)
    found = _found(ed1)

    if deep and len(found) < max_suggestions and len(word) <= 10:
        seen_surfaces = {f["surface"] for f in found}
        ed2 = set()
        for w in ed1:
            ed2 |= _edits1(w)
        ed2 -= ed1
        ed2 -= {word}
        found += [f for f in _found(ed2) if f["surface"] not in seen_surfaces]

    seen_lemmas, deduped = set(), []
    for f in found:
        if f["lemma"] not in seen_lemmas:
            seen_lemmas.add(f["lemma"])
            deduped.append(f)
        if len(deduped) >= max_suggestions:
            break
    return deduped

class SentimentRequest(BaseModel):
    text: str

class CreeAnalyzeRequest(BaseModel):
    text: str
    deep_suggestions: bool = False

def analyze_cree_word(word: str, deep_suggestions: bool = False) -> dict:
    if cree_analyzer_fst is None:
        return {"word": word, "recognized": None, "error": cree_fst_load_error}

    results = cree_analyzer_fst.lookup(word)
    if not results:
        suggestions = suggest_cree_word(word, deep=deep_suggestions)
        return {"word": word, "recognized": False, "analyses": [], "suggestions": suggestions}

    analyses = []
    for raw, weight in results:
        cleaned = _clean_analysis_tag(raw)
        lemma, pos = _extract_lemma_pos(cleaned)
        is_variant = "Err/Orth" in cleaned
        analyses.append({"lemma": lemma, "pos": pos, "tag": cleaned, "is_orthographic_variant": is_variant})

    return {"word": word, "recognized": True, "analyses": analyses}

@app.post("/api/cree/analyze")
def cree_analyze(req: CreeAnalyzeRequest):
    text = (req.text or "").strip()
    if not text:
        return {"words": []}
    tokens = re.findall(r"[^\s]+", text)
    words = []
    for tok in tokens:
        stripped = tok.strip(".,!?;:\"'()")
        if not stripped:
            continue
        words.append(analyze_cree_word(stripped, deep_suggestions=req.deep_suggestions))
    return {"words": words}

@app.get("/api/cree/health")
def cree_health():
    return {"status": "ok" if cree_analyzer_fst else "not_loaded", "error": cree_fst_load_error}

class OrthographyRequest(BaseModel):
    text: str

@app.post("/api/cree/orthography")
def cree_orthography(req: OrthographyRequest):
    from analysis.cree_orthography import describe

    text = (req.text or "").strip()
    if not text:
        return {"sro": "", "syllabics": "", "anglicized": "", "syllables": []}
    return describe(text)

cree_transcriber = None
cree_transcriber_error = None
_cree_transcriber_lock = threading.Lock()


def _get_cree_transcriber():
    global cree_transcriber, cree_transcriber_error
    with _cree_transcriber_lock:
        if cree_transcriber is not None or cree_transcriber_error is not None:
            return cree_transcriber
        try:
            from analysis.cree_asr import get_transcriber

            transcriber = get_transcriber()
            if not transcriber.available:
                cree_transcriber_error = (transcriber._asr.load_error
                                          or "MMS crk models unavailable")
                print(f"[cree asr] not available: {cree_transcriber_error}")
                return None
            transcriber.text_model
            cree_transcriber = transcriber
            print(f"[cree asr] ready: {json.dumps(transcriber.health()['text_model'])[:200]}")
        except Exception as exc:  # noqa: BLE001
            cree_transcriber_error = f"{type(exc).__name__}: {exc}"
            print(f"[cree asr] load failed: {cree_transcriber_error}")
        return cree_transcriber

def _decode_upload_to_16k(raw: bytes) -> np.ndarray:
    with tempfile.NamedTemporaryFile(suffix=".upload", delete=False) as tmp:
        tmp.write(raw)
        path = tmp.name
    try:
        import librosa

        audio, _sr = librosa.load(path, sr=16000, mono=True)
        return np.asarray(audio, dtype=np.float32)
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass

@app.post("/api/cree/transcribe")
async def cree_transcribe(file: UploadFile = File(...), isolate: str = Form("")):
    transcriber = _get_cree_transcriber()
    if transcriber is None:
        return JSONResponse(
            {"error": f"Cree transcriber not available: {cree_transcriber_error}"},
            status_code=503)
    try:
        raw = await file.read()
        if len(raw) < 512:
            return JSONResponse({"error": "No audio data received"}, status_code=400)
        audio = await asyncio.to_thread(_decode_upload_to_16k, raw)
        if audio.size == 0:
            return JSONResponse({"error": "Could not decode the audio"}, status_code=400)
        result = await asyncio.to_thread(
            transcriber.transcribe, audio, 16000, isolate=(isolate or None))
        payload = result.to_dict()
        payload["bytes_received"] = len(raw)
        payload["engine"] = "mms-1b-all-crk"
        return payload
    except Exception as exc:  # noqa: BLE001
        print(f"[cree transcribe error] {type(exc).__name__}: {exc}")
        return JSONResponse({"error": f"Cree transcription failed: {exc}"}, status_code=500)

@app.get("/api/cree/transcribe/health")
def cree_transcribe_health():
    if cree_transcriber is None:
        loaded = _get_cree_transcriber()
        if loaded is None:
            return {"status": "not_loaded", "error": cree_transcriber_error}
    return {"status": "ok", **cree_transcriber.health()}

@app.post("/api/sentiment")
def sentiment(req: SentimentRequest):
    result = score_sentiment(req.text)
    if "error" in result:
        no_backend = roberta_sentiment is None and sentiment_analyzer is None
        return JSONResponse(result, status_code=503 if no_backend else 400)
    return result

@app.get("/api/sentiment/health")
def sentiment_health():
    return {
        "status": "ok" if (roberta_sentiment or sentiment_analyzer) else "not_loaded",
        "engine": "roberta" if roberta_sentiment else ("vader-fallback" if sentiment_analyzer else None),
        "roberta_error": roberta_load_error,
        "vader_error": sentiment_load_error,
    }

class VocalFeatures(BaseModel):
    pitch_range_semitones: float = 0.0
    rms_mean: float = 0.0
    rms_variance: float = 0.0

class AnalyzeRequest(BaseModel):
    text: str
    already_english: bool = False
    vocal: Optional[VocalFeatures] = None

@app.post("/api/analyze")
def analyze(req: AnalyzeRequest):
    text = (req.text or "").strip()
    if not text:
        return JSONResponse({"error": "No text provided"}, status_code=400)

    if req.already_english:
        english = text
        translation_note = None
    else:
        if translator is None:
            return JSONResponse({"error": f"Translation model not loaded: {translator_load_error}"}, status_code=503)
        try:
            english = translator.translate(text)
        except Exception as e:
            return JSONResponse({"error": f"Translation failed: {e}"}, status_code=500)
        if not english or not english.strip():
            return JSONResponse({
                "error": "empty_translation",
                "message": "The translation model returned an empty result for this phrase, "
                           "likely too far outside its small training vocabulary. Try one of "
                           "the example phrases.",
            }, status_code=200)
        translation_note = None

    vocal_dict = req.vocal.model_dump() if req.vocal else None
    result = score_sentiment(english, vocal=vocal_dict)
    if "error" in result:
        no_backend = roberta_sentiment is None and sentiment_analyzer is None
        return JSONResponse(result, status_code=503 if no_backend else 400)

    result["input"] = text
    result["translation"] = english
    result["was_translated"] = not req.already_english
    return result

@app.get("/protocol/status")
def protocol_status():
    if harmony_engine is None:
        return JSONResponse({"error": f"HarmonyEngine not loaded: {harmony_load_error}"}, status_code=503)
    return harmony_engine.protocol.status()

@app.post("/protocol/toggle")
def protocol_toggle():
    if harmony_engine is None:
        return JSONResponse({"error": f"HarmonyEngine not loaded: {harmony_load_error}"}, status_code=503)
    new_state = harmony_engine.protocol.toggle(source="manual_ui")
    return {"ok": True, "enabled": new_state}

@app.post("/harmony/octave-shift")
def set_octave_shift(req: dict):
    if harmony_engine is None:
        return JSONResponse({"error": f"HarmonyEngine not loaded: {harmony_load_error}"}, status_code=503)
    semitones = float(req.get("semitones", 0.0))
    semitones = max(-24, min(24, semitones))
    harmony_engine.set_octave_shift(semitones)
    return {"ok": True, "semitones": semitones}

@app.post("/protocol/enable")
def protocol_enable():
    if harmony_engine is None:
        return JSONResponse({"error": f"HarmonyEngine not loaded: {harmony_load_error}"}, status_code=503)
    harmony_engine.protocol.enable(source="manual_ui")
    return {"ok": True, "enabled": True}

@app.post("/protocol/disable")
def protocol_disable():
    if harmony_engine is None:
        return JSONResponse({"error": f"HarmonyEngine not loaded: {harmony_load_error}"}, status_code=503)
    harmony_engine.protocol.disable(source="manual_ui")
    return {"ok": True, "enabled": False}

class FusionModeRequest(BaseModel):
    enabled: bool

@app.post("/harmony/fusion-mode")
def set_fusion_mode(req: FusionModeRequest):
    if harmony_engine is None:
        return JSONResponse({"error": f"HarmonyEngine not loaded: {harmony_load_error}"}, status_code=503)
    harmony_engine.set_fusion_mode(req.enabled)
    return {"ok": True, "fusion_mode": req.enabled}

class TextureRequest(BaseModel):
    texture: str

class VocableOverrideRequest(BaseModel):
    vocable: str | None = None

@app.post("/harmony/vocable-override")
def set_vocable_override(req: VocableOverrideRequest):
    if harmony_engine is None:
        return JSONResponse({"error": f"HarmonyEngine not loaded: {harmony_load_error}"}, status_code=503)
    vocable = (req.vocable or "").strip().lower()
    if vocable and vocable != "mix":
        harmony_engine.set_forced_mode("unison_shadowing")
        harmony_engine.set_vocable_override(vocable)
    else:
        harmony_engine.set_vocable_override(None)
        harmony_engine.set_forced_mode(None)
    return {"ok": True, "vocable": vocable or "mix"}

@app.post("/harmony/texture")
def set_texture(req: TextureRequest):
    if harmony_engine is None:
        return JSONResponse({"error": f"HarmonyEngine not loaded: {harmony_load_error}"}, status_code=503)
    harmony_engine.set_texture(req.texture)
    return {"ok": True, "texture": req.texture}

@app.post("/harmony/texture/clear")
def clear_texture():
    if harmony_engine is None:
        return JSONResponse({"error": f"HarmonyEngine not loaded: {harmony_load_error}"}, status_code=503)
    harmony_engine.clear_texture_override()
    return {"ok": True}

@app.get("/pipeline/status")
def pipeline_status():
    return {"running": pipeline_running, "audio_available": AUDIO_AVAILABLE}

@app.get("/neural/status")
def neural_status():
    if neural_timbre is None:
        return JSONResponse(
            {"loaded": False, "enabled": False, "error": neural_timbre_load_error},
            status_code=200,
        )
    neural_timbre.refresh_sidecar_state()
    status = {
        "loaded": True,
        "enabled": neural_timbre.enabled,
        "sidecar_url": neural_timbre.sidecar_url,
        "sidecar_reachable": neural_timbre._reachable,
        "voices_configured": neural_timbre.num_voices_configured,
    }
    if not neural_timbre._reachable and neural_timbre._probe_error:
        status["sidecar_error"] = neural_timbre._probe_error
    if neural_timbre.enabled and neural_timbre._reachable:
        try:
            import requests as _requests
            resp = _requests.get(f"{neural_timbre.sidecar_url}/health", timeout=1.5)
            resp.raise_for_status()
            sidecar_health = resp.json()
            status["device_detail"] = {
                "torch_cuda_available": sidecar_health.get("torch_cuda_available"),
                "torch_version": sidecar_health.get("torch_version"),
                "voices": sidecar_health.get("voices", []),
            }
        except Exception:
            pass
    return status

SAMPLES_NEURAL_DIR = Path(__file__).parent / "synthesis" / "samples" / "neural"

SOURCE_TAKES_DIR = Path(__file__).parent / "synthesis" / "source_takes"


@app.get("/api/vocables/manifest")
def vocables_manifest():
    global synthesizer
    if synthesizer is None or getattr(synthesizer, "_neural_bank", None) is None:
        return {"available": False, "vocables": []}

    bank = synthesizer._neural_bank
    vocables = []
    for vocable, bases in bank._bases.items():
        registers = []
        for base in bases:
            try:
                raw = np.asarray(base.audio, dtype=np.float32)
                boundary_samples = _boundaries_for_syllables(
                    raw, bank.sample_rate, min_syllable_s=_dsp_config_for(vocable)["min_syllable_s"]
                )
                syllable_bounds_s = [round(b / bank.sample_rate, 4) for b in boundary_samples]
            except Exception as e:
                print(f"[vocables manifest] syllable boundary detection failed for {base.name}: {e}")
                syllable_bounds_s = [0.0, round(len(base.audio) / bank.sample_rate, 4)]
            registers.append({
                "name": base.name,
                "f0_hz": round(float(base.f0_hz), 2),
                "brightness": round(float(base.brightness), 3),
                "duration_s": round(len(base.audio) / bank.sample_rate, 3),
                "url": f"/api/vocables/sample/{base.name}.wav",
                "syllable_bounds_s": syllable_bounds_s,
            })
        vocables.append({"vocable": vocable, "registers": registers})

    return {"available": True, "sample_rate": bank.sample_rate, "vocables": vocables}

@app.get("/api/vocables/sample/{filename}")
def vocables_sample(filename: str):
    if "/" in filename or "\\" in filename or ".." in filename:
        return JSONResponse({"error": "invalid filename"}, status_code=400)

    candidate = (SAMPLES_NEURAL_DIR / filename).resolve()
    try:
        candidate.relative_to(SAMPLES_NEURAL_DIR.resolve())
    except ValueError:
        return JSONResponse({"error": "invalid filename"}, status_code=400)

    if not candidate.exists() or candidate.suffix.lower() != ".wav":
        return JSONResponse({"error": "not found"}, status_code=404)

    return FileResponse(str(candidate), media_type="audio/wav")

class NoteSegment(BaseModel):
    target_hz: float
    duration_s: float

class RenderNoteRequest(BaseModel):
    target_hz: float = 261.63
    vocable: str = "aah"
    duration_s: float = 0.45
    mode: str = "unison_shadowing"
    texture: str = "solo"
    voice_index: int = 0
    transpose_semitones: float | None = None
    notes: list[NoteSegment] | None = None

def _build_render_decision(req: "RenderNoteRequest", cfg: dict):
    from synthesis.accompaniment_modes import AccompanimentMode

    try:
        mode = AccompanimentMode(req.mode)
    except ValueError:
        mode = AccompanimentMode(cfg["harmony"]["default_mode"])

    texture_cfg = cfg.get("synthesis", {}).get("texture", {}).get(req.texture, {})
    vocable = req.vocable if req.vocable in cfg["synthesis"]["vocable_set"] else "aah"

    return SimpleNamespace(
        action="sing",
        target_hz=float(req.target_hz),
        duration_s=max(0.05, float(req.duration_s)),
        mode=mode,
        vocable=vocable,
        vowel_color=0.5,
        brightness=0.5,
        nasality=0.0,
        num_voices=int(texture_cfg.get("num_voices", 1)),
        reverb_amount=float(texture_cfg.get("reverb_amount", 0.08)),
        detune_spread_cents=float(texture_cfg.get("detune_spread_cents", 10.0)),
        timing_jitter_ms=float(texture_cfg.get("timing_jitter_ms", 15.0)),
        formant_spread=float(texture_cfg.get("formant_spread", 0.1)),
    )

def _is_hum_mode(mode: str | None) -> bool:
    from synthesis.accompaniment_modes import AccompanimentMode

    return (mode or "").strip().lower() == AccompanimentMode.HUM.value

@app.post("/api/neural/render")
def render_neural_note(req: RenderNoteRequest):
    if neural_timbre is None or not neural_timbre.enabled or not neural_timbre._reachable:
        return JSONResponse(
            {"error": "Neural stage not ready, check synthesis.neural.enabled in "
                      "config.yaml and that neural_env/rvc_server.py is running. "
                      "See GET /neural/status for details."},
            status_code=503,
        )

    try:
        from config.config_loader import get_config
        from synthesis.vocable_synthesizer import VocableSynthesizer

        cfg = get_config()
        decision = _build_render_decision(req, cfg)

        global synthesizer
        if synthesizer is None:
            return JSONResponse({"error": "Synthesizer not loaded"}, status_code=503)
        sample_rate = cfg["audio"]["sample_rate"]

        notes = [n for n in (req.notes or []) if n.duration_s > 0.02 and n.target_hz > 20.0]
        if len(notes) >= 2:
            scratch_audio = _synthesize_answer_phrase(notes, req, cfg, sample_rate)
            lead_hz = float(notes[0].target_hz)
            pad_seconds = 0.25
        else:
            scratch_audio = synthesizer.synthesize(decision)
            lead_hz = float(decision.target_hz)
            pad_seconds = None

        if _is_hum_mode(req.mode):
            final_audio = scratch_audio
        else:
            final_audio = neural_timbre.convert(
                scratch_audio, sample_rate, lead_hz, voice_index=req.voice_index,
                pad_seconds=pad_seconds,
                transpose_semitones=req.transpose_semitones,
            )
        converted = final_audio is not scratch_audio

        buf = io.BytesIO()
        sf.write(buf, final_audio.astype(np.float32), sample_rate, format="WAV")
        buf.seek(0)
        return Response(
            content=buf.read(), media_type="audio/wav",
            headers={"X-Neural-Applied": "1" if converted else "0"},
        )

    except Exception as e:
        print(f"[neural render error] {e}")
        return JSONResponse({"error": f"Render failed: {e}"}, status_code=500)

def _synthesize_answer_phrase(notes: "list[NoteSegment]", req: "RenderNoteRequest",
                              cfg: dict, sample_rate: int) -> np.ndarray:
    gap_s = 0.035
    pieces: list[np.ndarray] = []
    for i, note in enumerate(notes):
        sub = RenderNoteRequest(
            target_hz=float(note.target_hz),
            vocable=req.vocable,
            duration_s=float(note.duration_s),
            mode=req.mode,
            texture=req.texture,
            voice_index=req.voice_index,
            transpose_semitones=req.transpose_semitones,
        )
        pieces.append(np.asarray(synthesizer.synthesize(_build_render_decision(sub, cfg)),
                                 dtype=np.float32))
        if i < len(notes) - 1:
            pieces.append(np.zeros(max(1, int(gap_s * sample_rate)), dtype=np.float32))
    return np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)

ECHO_PEAK_CEILING = 0.95

HUM_RMS_TARGET = 0.20

PART_ACTIVE_RMS_TARGET = 0.16
PART_LEVEL_MAX_GAIN_DB = 6.0
PART_PEAK_CEILING = 0.95


def _repair_short_holes(part: np.ndarray, sample_rate: int,
                        max_hole_ms: float = 60.0,
                        floor: float = -55.0,
                        passes: int = 3) -> np.ndarray:
    y = np.asarray(part, dtype=np.float32)
    if y.ndim > 1:
        return np.stack([_repair_short_holes(y[:, c], sample_rate, max_hole_ms, floor, passes)
                         for c in range(y.shape[1])], axis=1).astype(np.float32)
    if y.size < 4:
        return y

    win = max(1, int(round(0.01 * sample_rate)))
    max_hole_frames = max(1, int(round(max_hole_ms / 10.0)))
    fade = max(1, int(round(0.002 * sample_rate)))

    out = y.copy()
    for _pass in range(max(1, int(passes))):
        n_win = out.size // win
        if n_win < 16:
            return out
        level = np.sqrt(np.mean(np.square(out[:n_win * win].astype(np.float64).reshape(n_win, win)), axis=1))
        local = np.array([np.median(level[max(0, i - 30): i + 31]) for i in range(n_win)])
        peak = float(np.max(np.abs(out))) or 1.0
        bar = peak * (10.0 ** (floor / 20.0)) if floor < 0 else max(floor, 1e-6)
        quiet = level < np.maximum(local * 0.10, bar)
        if not quiet.any():
            return out
        edge = max(1, int(round(0.15 * sample_rate / win)))
        changed = False
        i = 0
        while i < n_win:
            if not quiet[i]:
                i += 1
                continue
            start_f = i
            while i < n_win and quiet[i]:
                i += 1
            end_f = i
            if start_f < edge or end_f > n_win - edge:
                continue
            if (end_f - start_f) > max_hole_frames:
                continue
            around = np.concatenate([level[max(0, start_f - 30):start_f],
                                     level[end_f:min(n_win, end_f + 30)]])
            if around.size == 0 or float(np.median(around)) < bar:
                continue
            a, b = start_f * win, end_f * win
            if a <= 0 or b >= out.size:
                continue
            lo = max(0, start_f - 100)
            window = level[lo:start_f]
            if window.size == 0:
                continue
            k = lo + int(np.argmax(window))
            if level[k] < bar:
                continue
            src_end = (k + 1) * win
            span = b - a
            src_start = src_end - span
            if src_start < 0:
                continue
            fill = out[src_start:src_end].copy()
            if fill.size != span:
                continue
            f = min(fade, span // 3)
            if f > 1 and b + f <= out.size:
                ramp = np.linspace(0.0, 1.0, f, dtype=np.float32)
                fill = fill.copy()
                fill[-f:] *= ramp[::-1]
                out[b:b + f] *= ramp
            out[a:b] = fill
            changed = True
        if not changed:
            return out
    return out

def _match_part_level(part: np.ndarray, sample_rate: int,
                      target_rms: float = PART_ACTIVE_RMS_TARGET,
                      max_gain_db: float = PART_LEVEL_MAX_GAIN_DB,
                      peak_ceiling: float = PART_PEAK_CEILING) -> np.ndarray:
    x = np.asarray(part, dtype=np.float32).reshape(-1)
    if x.size == 0:
        return x
    peak = float(np.max(np.abs(x)))
    if peak <= 1e-6:
        return x
    frame = max(1, int(0.05 * sample_rate))
    n_frames = x.size // frame
    if n_frames < 1:
        return x
    frames = x[:n_frames * frame].astype(np.float64).reshape(n_frames, frame)
    frame_rms = np.sqrt(np.mean(np.square(frames), axis=1))
    active = frame_rms[frame_rms >= peak * 0.05]
    if active.size == 0:
        return x
    active_rms = float(np.median(active))
    if active_rms <= 1e-9:
        return x
    gain = target_rms / active_rms
    limit = 10.0 ** (max_gain_db / 20.0)
    gain = float(np.clip(gain, 1.0 / limit, limit))
    y = x * gain
    new_peak = float(np.max(np.abs(y)))
    if new_peak > peak_ceiling:
        y = y * (peak_ceiling / new_peak)
    gain_db = 20.0 * math.log10(max(gain, 1e-9))
    if abs(gain_db) >= 0.25:
        print(f"[level] mode part brought to the one level every mode renders at: "
              f"active RMS {active_rms:.3f} -> {active_rms * gain:.3f} "
              f"({gain_db:+.1f} dB), peak now {float(np.max(np.abs(y))):.2f}")
    y = _repair_short_holes(y, sample_rate)
    return y.astype(np.float32)

def apply_echo_effect(audio: np.ndarray, sample_rate: int, delay_ms: float, feedback: float,
                       max_repeats: int = 10, damping_hz: float = 3200.0) -> np.ndarray:
    feedback = float(np.clip(feedback, 0.0, 0.88))
    if feedback <= 0.001 or delay_ms <= 0 or len(audio) < 64:
        return audio

    delay_samples = int(delay_ms * sample_rate / 1000)
    if delay_samples < 1:
        return audio

    n_audible = int(np.ceil(np.log(10 ** (-50 / 20)) / np.log(feedback)))
    n_taps = max(1, min(max_repeats, n_audible))

    out = np.zeros(len(audio) + delay_samples * n_taps, dtype=np.float64)
    out[:len(audio)] = audio

    tap_signal = audio.astype(np.float64)
    nyquist = sample_rate / 2.0
    for k in range(1, n_taps + 1):
        gain = feedback ** k
        corner_hz = max(500.0, damping_hz * (0.8 ** (k - 1)))
        b, a = butter(2, min(0.99, corner_hz / nyquist), btype="low")
        tap_signal = lfilter(b, a, tap_signal)
        start = delay_samples * k
        end = start + len(tap_signal)
        out[start:end] += tap_signal * gain

    peak = float(np.max(np.abs(out))) if out.size else 0.0
    dry_peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    target_peak = min(dry_peak, ECHO_PEAK_CEILING) if dry_peak > 0 else ECHO_PEAK_CEILING
    if peak > target_peak > 0:
        out = out * (target_peak / peak)

    return out.astype(np.float32)

def _render_hum_ensemble(audio: np.ndarray, sample_rate: int, hum_cfg, voices: int,
                          detune_spread_cents: float, timing_jitter_ms: float,
                          seed: int = 4242) -> np.ndarray:
    from synthesis.hum_voice import HumConfig, track_melody, synthesize_hum

    cfg = hum_cfg if isinstance(hum_cfg, HumConfig) else HumConfig.from_config(hum_cfg)
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    melody = track_melody(audio, sample_rate, cfg)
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
    idx = np.clip(np.arange(frames), 0, melody.f0_hz.size - 1)
    f0 = melody.f0_hz[idx]
    rms = melody.rms[idx]
    voiced = melody.voiced[idx].astype(np.float64)

    voices = max(1, int(voices))
    if voices <= 1:
        return synthesize_hum(f0, sample_rate, cfg, rms_curve=rms, hop_s=melody.hop_s, voiced=voiced)

    offsets = np.linspace(-float(detune_spread_cents), float(detune_spread_cents), voices)
    offsets[0] = 0.0
    rng = np.random.default_rng(seed)
    jitter = np.zeros(voices, dtype=int)
    max_jitter = int(max(0.0, timing_jitter_ms) * sample_rate / 1000.0)
    if max_jitter > 0:
        jitter[1:] = rng.integers(-max_jitter, max_jitter + 1, voices - 1)

    solo = None
    mix = None
    for i in range(voices):
        cents = float(offsets[i])
        curve = f0 * float(2.0 ** (cents / 1200.0))
        voice_audio = np.asarray(
            synthesize_hum(curve, sample_rate, cfg, rms_curve=rms, hop_s=melody.hop_s,
                           voiced=voiced, rng=np.random.default_rng(seed + 17 * i)),
            dtype=np.float64,
        )
        if i == 0:
            solo = voice_audio.copy()
        if jitter[i]:
            voice_audio = np.roll(voice_audio, int(jitter[i]))
        gain = 1.0 / (1.0 + 0.12 * abs(cents) / max(float(detune_spread_cents), 1.0))
        mix = voice_audio * gain if mix is None else mix + voice_audio * gain

    solo_rms = float(np.sqrt(np.mean(solo ** 2))) if solo is not None and solo.size else 0.0
    mix_rms = float(np.sqrt(np.mean(mix ** 2))) if mix is not None and mix.size else 0.0
    if solo_rms > 0 and mix_rms > 0:
        mix = mix * (solo_rms / mix_rms)
    print(f"[hum] {voices} closed-mouth voice(s), detuned up to "
          f"{float(detune_spread_cents):.0f} cents with up to {max_jitter / sample_rate * 1000:.0f} ms "
          f"of onset spread, brought back to the single voice's own level.")
    return np.asarray(mix, dtype=np.float32)

def _trim_excess_silence_at_edges(segment: np.ndarray, sample_rate: int,
                                   threshold_ratio: float = 0.08, max_dead_s: float = 0.015) -> np.ndarray:
    if len(segment) == 0:
        return segment
    peak = np.max(np.abs(segment))
    if peak <= 1e-9:
        return segment
    above = np.abs(segment) > threshold_ratio * peak
    if not np.any(above):
        return segment
    first = int(np.argmax(above))
    last = len(segment) - 1 - int(np.argmax(above[::-1]))
    max_dead = int(max_dead_s * sample_rate)
    trim_start = max(0, first - max_dead)
    trim_end = min(len(segment), last + max_dead + 1)
    return segment[trim_start:trim_end]

DEFAULT_DSP_CONFIG = {"min_syllable_s": 0.12, "xfade_ms": 35, "min_syllable_hold_s": 0.12}
VOCABLE_DSP_CONFIG = {
    "lalanana": {"min_syllable_s": 0.42, "xfade_ms": 35, "min_syllable_hold_s": 0.42},
    "lala": {"min_syllable_s": 0.42, "xfade_ms": 35, "min_syllable_hold_s": 0.42},
}


def _dsp_config_for(vocable: str) -> dict:
    return VOCABLE_DSP_CONFIG.get((vocable or "").strip().lower(), DEFAULT_DSP_CONFIG)

def _apply_internal_crossfades(buf: np.ndarray, splice_offsets: list, overlap: int,
                                prev_tail: np.ndarray | None = None) -> np.ndarray:
    n = len(buf)
    if n == 0 or overlap <= 1:
        return buf
    for offset in splice_offsets:
        if offset <= 0:
            if prev_tail is None or len(prev_tail) < 2:
                continue
            ov = min(overlap, len(prev_tail), n)
            if ov <= 1:
                continue
            t = np.linspace(0, np.pi / 2, ov, dtype=np.float32)
            tail = prev_tail[-ov:].astype(np.float32)
            head = buf[:ov].astype(np.float32)
            buf[:ov] = tail * np.cos(t) + head * np.sin(t)
            continue
        ov = min(overlap, offset, n - offset)
        if ov <= 1:
            continue
        t = np.linspace(0, np.pi / 2, ov, dtype=np.float32)
        tail = buf[offset - ov:offset].copy()
        head = buf[offset:offset + ov].copy()
        buf[offset:offset + ov] = tail * np.cos(t) + head * np.sin(t)
    return buf

def _boundaries_for_syllables(raw_audio: np.ndarray, sample_rate: int, min_syllable_s: float = 0.12) -> list:
    import librosa
    if len(raw_audio) == 0:
        return [0, 0]
    onset_samples = librosa.onset.onset_detect(y=raw_audio, sr=sample_rate, units="samples", backtrack=True)
    onset_samples = sorted(set(int(s) for s in onset_samples if 0 <= s < len(raw_audio)))
    if not onset_samples or onset_samples[0] != 0:
        onset_samples = [0] + onset_samples

    min_gap = int(min_syllable_s * sample_rate)
    merged = [onset_samples[0]]
    for s in onset_samples[1:]:
        if s - merged[-1] >= min_gap:
            merged.append(s)

    boundaries = merged + [len(raw_audio)]
    while len(boundaries) > 2 and (boundaries[-1] - boundaries[-2]) < min_gap:
        boundaries.pop(-2)
    return boundaries

def _slice_syllables_at_boundaries(audio: np.ndarray, boundaries: list, sample_rate: int) -> list:
    chunks = [
        audio[boundaries[i]:boundaries[i + 1]].copy()
        for i in range(len(boundaries) - 1)
        if boundaries[i + 1] - boundaries[i] > 200
    ]
    syllables = [
        _declick_loop_seam(_trim_excess_silence_at_edges(chunk, sample_rate), fade_samples=64)
        for chunk in chunks
    ]
    return syllables if syllables else [audio.copy()]

def _segment_into_syllables(raw_audio: np.ndarray, sample_rate: int, min_syllable_s: float = 0.12) -> list:
    if len(raw_audio) == 0:
        return [raw_audio]
    boundaries = _boundaries_for_syllables(raw_audio, sample_rate, min_syllable_s)
    return _slice_syllables_at_boundaries(raw_audio, boundaries, sample_rate)

def _source_take_path(vocable: str):
    root = SOURCE_TAKES_DIR
    if not root.is_dir():
        return None
    want = "".join(ch for ch in str(vocable).strip().lower() if ch.isalnum())
    if not want:
        return None
    for p in sorted(root.glob("*.wav")):
        have = "".join(ch for ch in p.stem.lower() if ch.isalnum())
        if have == want:
            return p
    return None

def _trim_take_silence(audio: np.ndarray, sr: int, floor_db: float = -30.0,
                       margin_s: float = 0.02) -> np.ndarray:
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    frame = max(1, int(0.01 * sr))
    n_frames = len(x) // frame
    if n_frames < 4:
        return x
    fr = np.sqrt(np.mean(x[: n_frames * frame].reshape(n_frames, frame) ** 2, axis=1))
    peak = float(fr.max())
    if peak <= 0:
        return x
    loud = fr > peak * (10 ** (floor_db / 20.0))
    if not loud.any():
        return x
    margin = max(1, int(round(margin_s * sr / frame)))
    first = max(0, int(np.argmax(loud)) - margin)
    last = min(n_frames, n_frames - int(np.argmax(loud[::-1])) + margin)
    if last <= first:
        return x
    return np.ascontiguousarray(x[first * frame: min(len(x), last * frame)], dtype=np.float32)

def _duck_accompaniment_under_voice(bed, voice, sample_rate: int, max_db: float = 4.0):
    bed = np.asarray(bed, dtype=np.float64)
    voice = np.asarray(voice, dtype=np.float64)
    n = min(len(bed), len(voice))
    if n == 0 or max_db <= 0.0:
        return bed

    def _moving_mean(x, win):
        win = max(1, int(win))
        if win < 2:
            return x
        pad = win // 2
        padded = np.pad(x, (pad, win - 1 - pad), mode="edge")
        cs = np.concatenate(([0.0], np.cumsum(padded)))
        return (cs[win:] - cs[:-win]) / win

    win = max(2, int(0.025 * sample_rate))
    energy = _moving_mean(np.square(voice[:n]), win)**0.5
    ref = float(np.percentile(energy, 95.0)) if energy.size else 0.0
    if ref <= 1e-6:
        return bed

    activity = np.clip((energy - 0.20 * ref) / (0.35 * ref), 0.0, 1.0)
    gain_db = -float(max_db) * activity
    gain_db = _moving_mean(gain_db, int(0.150 * sample_rate))
    gain = np.power(10.0, gain_db / 20.0)

    out = bed.copy()
    out[:n] *= gain
    return out

class NothingToSingError(RuntimeError):
    pass

NOTHING_SUNG_PEAK = 1.0e-4


def _apply_vocal_vibration_amount(audio: np.ndarray, sample_rate: int,
                                  vibrato_amount: float | None) -> np.ndarray:
    from synthesis.vibrato import (DEFAULT_VIBRATO_AMOUNT, VocalVibrationConfig,
                                   apply_vocal_vibration)
    amount = DEFAULT_VIBRATO_AMOUNT if vibrato_amount is None else float(vibrato_amount)
    if amount <= 0.0:
        return np.asarray(audio, dtype=np.float32)
    try:
        cfg = VocalVibrationConfig.from_config()
    except Exception as e:
        print(f"[vibrato] using the module's own defaults ({e})")
        cfg = None
    return apply_vocal_vibration(audio, sample_rate, amount, cfg)

def _pitch_pair(requested_method: str):
    from analysis.pitch_detector import PitchDetector

    gate = PitchDetector()
    gate.set_method("yin")
    melody = gate
    if requested_method == "rmvpe":
        try:
            candidate = PitchDetector()
            if candidate.set_method("rmvpe") == "rmvpe":
                melody = candidate
        except Exception as e:
            print(f"[dsp/render-track] RMVPE unavailable ({e}); tracking the melody with YIN.")
    return gate, melody

def _render_track_single_vocable_offline(raw_audio_bytes: bytes, pitch_method: str, vocable: str,
                                         instruments_enabled: bool = True,
                                         vibrato_amount: float | None = None) -> bytes:
    from config.config_loader import get_config
    from core.preprocessor import Preprocessor
    from analysis.pitch_detector import PitchDetector
    from synthesis.vocable_synthesizer import apply_amplitude_curve_follow
    from synthesis.melody_voice import (
        track_notes, stabilize_note_octaves, octave_placement, take_f0,
        FormantPreservingShifter, normalize_loudness,
        flatten_syllable_pitch,
    )
    from synthesis import world_voice
    import bisect
    import librosa
    import math

    cfg = get_config()
    sample_rate = cfg["audio"]["sample_rate"]
    frame_size = cfg["audio"]["frame_size"]
    frame_hop_s = frame_size / sample_rate
    synth_cfg = cfg.get("synthesis", {})
    sv_cfg = synth_cfg.get("single_vocable", {}) or {}

    global synthesizer
    if synthesizer is None or getattr(synthesizer, "_neural_bank", None) is None:
        raise RuntimeError("Neural vocable bank not loaded, build it with build_vocable_bank.py first")
    bases = synthesizer._neural_bank._bases.get(vocable.strip().lower())
    voice_source = str(sv_cfg.get("voice_source", "source_take")).strip().lower()
    raw_audio = None
    source_path = _source_take_path(vocable) if voice_source == "source_take" else None
    if source_path is not None:
        try:
            take_audio, take_sr = sf.read(str(source_path), dtype="float32", always_2d=False)
            if take_audio.ndim > 1:
                take_audio = take_audio.mean(axis=1)
            if take_sr != sample_rate:
                take_audio = librosa.resample(take_audio, orig_sr=take_sr, target_sr=sample_rate)
            raw_audio = np.ascontiguousarray(take_audio, dtype=np.float32)
            print(f"[dsp/render-track] '{vocable}': singing from the ORIGINAL recorded take "
                  f"({source_path.name}), not the converted bank voice.")
        except Exception as e:
            print(f"[dsp/render-track] could not read the original take "
                  f"{source_path.name} ({e}), falling back to the bank's copy.")
    if raw_audio is None:
        if not bases:
            raise RuntimeError(f"no recorded take loaded for vocable '{vocable}'")
        raw_audio = np.asarray(bases[0].audio, dtype=np.float32)
    untrimmed_s = len(raw_audio) / float(sample_rate)
    raw_audio = _trim_take_silence(raw_audio, sample_rate)
    if len(raw_audio) / float(sample_rate) < untrimmed_s - 0.01:
        print(f"[dsp/render-track] '{vocable}': trim {untrimmed_s:.2f}s -> "
              f"{len(raw_audio) / float(sample_rate):.2f}s of sounding take, so the "
              "loop wraps at the end of the word and not in the room after it.")
    dsp_cfg = _dsp_config_for(vocable)
    syllables = _segment_into_syllables(raw_audio, sample_rate, min_syllable_s=dsp_cfg["min_syllable_s"])
    register_hz = take_f0(raw_audio, sample_rate)
    syllable_f0 = []
    for s in syllables:
        _, measured = flatten_syllable_pitch(s, sample_rate, register_hz=register_hz)
        syllable_f0.append(measured)
    described = ", ".join("unpitched" if f <= 0 else f"{f:.0f} Hz" for f in syllable_f0)
    print(f"[dsp/render-track] '{vocable}': {len(syllables)} syllable(s), {described}")
    word_take, word_hz = flatten_syllable_pitch(raw_audio, sample_rate, register_hz=register_hz)
    if word_hz <= 0:
        word_hz = register_hz
    print(f"[dsp/render-track] '{vocable}': the take as one performance, "
          f"{word_hz:.0f} Hz over {len(word_take) / sample_rate:.2f}s")

    max_shift = float(sv_cfg.get("max_shift_semitones", 12.0))
    COMFORT_SEMITONES = 7.0
    CURVE_CAP_CENTS = 700.0
    DEFAULT_DEMO_TRACK_VOLUME = 0.78
    DUCK_MAX_DB = 4.0
    shifter = FormantPreservingShifter(sample_rate, max_shift_semitones=max_shift)
    performance = world_voice.analyze_performance(raw_audio, sample_rate, register_hz=register_hz)
    if performance is not None:
        perf_hz = performance["f0"][performance["voiced"]]
        if perf_hz.size >= 4:
            word_hz = float(np.median(perf_hz))
        print(f"[dsp/render-track] '{vocable}': singing with WORLD "
              f"({world_voice.describe(performance)}); the take's own vocal tract and "
              "breathiness are kept and only its pitch is rewritten.")
    else:
        print("[dsp/render-track] WORLD unavailable, falling back to the formant-preserving "
              "shifter: the phrase's own register can still be sung, but the melody's "
              "movement inside it cannot be followed that way.")

    audio, in_sr = sf.read(io.BytesIO(raw_audio_bytes), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if in_sr != sample_rate:
        audio = librosa.resample(audio, orig_sr=in_sr, target_sr=sample_rate)
    audio = np.ascontiguousarray(audio, dtype=np.float32)

    preproc = Preprocessor()
    requested_method = str(pitch_method or "yin").strip().lower()
    gate_pitch, melody_pitch = _pitch_pair(requested_method)

    DEMUCS_MIN_DURATION_S = 6.0
    duration_s = len(audio) / sample_rate
    accompaniment = None
    if duration_s >= DEMUCS_MIN_DURATION_S:
        try:
            vocal_for_analysis, accompaniment = _separate_stems(audio, sample_rate)
            print(f"[dsp/render-track] separated vocal + accompaniment via Demucs "
                  f"({duration_s:.1f}s clip) for melody/rhythm/silence detection and "
                  "for what the singer is finally heard over.")
        except Exception as e:
            print(f"[dsp/render-track] Demucs separation failed ({e}), falling back to "
                  "frame-level instrumental muting for VAD on this render.")
            vocal_for_analysis = _silence_instrumental_spans(audio, sample_rate, "dsp/render-track")
    else:
        vocal_for_analysis = _silence_instrumental_spans(audio, sample_rate, "dsp/render-track")

    n_frames = len(audio) // frame_size
    is_singing_flags = np.zeros(n_frames, dtype=bool)
    hz_curve = np.zeros(n_frames, dtype=np.float64)
    amplitude_curve = np.zeros(n_frames, dtype=np.float64)

    for i in range(n_frames):
        frame = vocal_for_analysis[i * frame_size:(i + 1) * frame_size]
        clean, is_voiced = preproc.process(frame)
        if is_voiced:
            gate_hz, _gate_conf = gate_pitch.detect(clean)
            if melody_pitch is gate_pitch:
                mel_hz, _mel_conf = gate_hz, _gate_conf
            else:
                mel_hz, _mel_conf = melody_pitch.detect(frame)
            if gate_hz or mel_hz:
                is_singing_flags[i] = True
                hz_curve[i] = float(mel_hz or gate_hz)
                amplitude_curve[i] = float(np.sqrt(np.mean(frame.astype(np.float64) ** 2)))
        else:
            gate_pitch.reset()
            if melody_pitch is not gate_pitch:
                melody_pitch.reset()

    GAP_TOLERANCE_S = 2.5
    gap_tolerance_frames = max(1, int(GAP_TOLERANCE_S * sample_rate / frame_size))

    MIN_PHRASE_START_S = 0.05
    min_phrase_start_frames = max(1, int(round(MIN_PHRASE_START_S * sample_rate / frame_size)))
    confirmed = np.zeros(n_frames, dtype=bool)
    run = 0
    for i, v in enumerate(is_singing_flags):
        run = run + 1 if v else 0
        confirmed[i] = run >= min_phrase_start_frames

    phrase_spans = []
    start = None
    silence_run = 0
    for i, v in enumerate(is_singing_flags):
        if v:
            if start is None and confirmed[i]:
                start = (i - min_phrase_start_frames + 1) * frame_size
            silence_run = 0
        elif start is not None:
            silence_run += 1
            if silence_run > gap_tolerance_frames:
                phrase_spans.append((start, (i - silence_run + 1) * frame_size))
                start = None
                silence_run = 0
    if start is not None:
        phrase_spans.append((start, n_frames * frame_size))

    corrected_hz, notes = track_notes(
        hz_curve, is_singing_flags, frame_hop_s,
        audio=vocal_for_analysis, sr=sample_rate, hop_samples=frame_size,
    )
    moved_octaves = stabilize_note_octaves(notes)
    if moved_octaves:
        print(f"[dsp/render-track] {moved_octaves} note(s) sat a whole octave away "
              "from the melody around them and were put back on their neighbours' octave.")
    note_starts_s = [n.start_s for n in notes]
    note_ends_s = [n.end_s for n in notes]
    note_hz = [n.f0_hz for n in notes]
    median_note_hz = float(np.median(note_hz)) if note_hz else 0.0
    measured_f0 = [f for f in syllable_f0 if f > 0]
    base_hz = word_hz if word_hz > 0 else (float(np.median(measured_f0)) if measured_f0 else register_hz)
    octave_k = octave_placement(median_note_hz, base_hz) if (median_note_hz > 0 and base_hz > 0) else 0
    print(f"[dsp/render-track] '{vocable}': {len(notes)} notes tracked "
          f"(median {median_note_hz:.0f} Hz), vocable register {base_hz:.0f} Hz, "
          f"octave placement {octave_k:+d}")

    def melody_hz_at(t: float) -> float:
        if not note_hz:
            return 0.0
        i = bisect.bisect_right(note_starts_s, t) - 1
        if i < 0:
            return note_hz[0]
        if t <= note_ends_s[i] + frame_hop_s:
            return note_hz[i]
        return note_hz[i]

    XFADE_N = max(24, int(dsp_cfg["xfade_ms"] / 1000 * sample_rate))

    robot = np.zeros(len(audio) + int(1.0 * sample_rate), dtype=np.float32)
    content_end = 0

    for (phrase_start, phrase_end) in phrase_spans:
        phrase_start_s = phrase_start / sample_rate
        phrase_end_s = phrase_end / sample_rate

        phrase_notes = [melody_hz_at(hz_time) for hz_time in
                        (n.start_s for n in notes if phrase_start_s < n.start_s < phrase_end_s)]
        phrase_notes = [h for h in phrase_notes if h > 0]
        phrase_octave = octave_k
        if phrase_notes and word_hz > 0:
            best_cost = None
            for m in range(-3, 4):
                offs = [abs(12.0 * float(np.log2(h / word_hz)) + 12.0 * (octave_k + m))
                        for h in phrase_notes]
                over = np.array([o - COMFORT_SEMITONES for o in offs if o > COMFORT_SEMITONES])
                cost = (int(over.size),
                        float(np.sum(over ** 2)) if over.size else 0.0,
                        0 if m == 0 else 1,
                        abs(m))
                if best_cost is None or cost < best_cost:
                    best_cost = cost
                    phrase_octave = octave_k + m
            if phrase_octave != octave_k:
                print(f"[dsp/render-track] phrase at {phrase_start_s:.1f}s: singing "
                      f"{phrase_octave - octave_k:+d} octave from the part's placement "
                      f"to keep it near the take's own register ({len(phrase_notes)} notes).")

        phrase_len = phrase_end - phrase_start
        if phrase_len <= 0:
            continue
        ref_hz = word_hz
        if phrase_notes and word_hz > 0:
            ref_hz = float(np.exp2(np.mean(np.log2(np.asarray(phrase_notes, dtype=np.float64)))))
        base_hz = ref_hz * float(2.0 ** phrase_octave) if (ref_hz > 0 and word_hz > 0) else 0.0

        material = None
        if performance is not None and base_hz > 0:
            frame_len = max(1, int(round(sample_rate * world_voice.FRAME_PERIOD_MS / 1000.0)))
            n_frames = max(1, int(math.ceil(phrase_len / frame_len)))
            frame_times = (phrase_start + np.arange(n_frames, dtype=np.float64) * frame_len) / sample_rate
            frame_hz = np.asarray([melody_hz_at(t) for t in frame_times], dtype=np.float64)
            safe_hz = np.where(frame_hz > 0, frame_hz, ref_hz if ref_hz > 0 else base_hz)
            curve = 1200.0 * np.log2(np.maximum(safe_hz, 1e-6) / max(ref_hz, 1e-6))
            capped = int(np.sum(np.abs(curve) > CURVE_CAP_CENTS))
            if capped:
                print(f"[dsp/render-track] phrase at {phrase_start_s:.1f}s: {capped} of "
                      f"{curve.size} frames sit more than {CURVE_CAP_CENTS / 100:.1f} "
                      "semitones from the phrase's own register and are held at the cap.")
                curve = np.clip(curve, -CURVE_CAP_CENTS, CURVE_CAP_CENTS)
            material = world_voice.sing_along(performance, sample_rate, phrase_len, base_hz, curve)
            if not np.any(material):
                material = None
        if material is None:
            shift_st = 0.0
            if word_hz > 0 and base_hz > 0:
                shift_st = 12.0 * float(np.log2(base_hz / word_hz))
                shift_st = float(np.clip(shift_st, -max_shift, max_shift))
            base = shifter.shift(0, word_take, shift_st)
            reps = int(np.ceil(phrase_len / max(len(base), 1)))
            material = np.tile(base, reps)[:phrase_len].astype(np.float32).copy()
            seam_offsets = [k * len(base) for k in range(1, reps) if k * len(base) < phrase_len]
            if seam_offsets:
                material = _apply_internal_crossfades(material, seam_offsets, XFADE_N)
        end_sample = phrase_start + phrase_len
        if end_sample > len(robot):
            robot = np.pad(robot, (0, end_sample - len(robot)))
        robot[phrase_start:end_sample] = material
        content_end = max(content_end, end_sample)

        ATTACK_S = 0.05
        RELEASE_S = 0.05
        attack_n = min(int(ATTACK_S * sample_rate), (phrase_end - phrase_start) // 2)
        release_n = min(int(RELEASE_S * sample_rate), (phrase_end - phrase_start) // 2)
        if attack_n > 1:
            robot[phrase_start:phrase_start + attack_n] *= np.linspace(0.0, 1.0, attack_n, dtype=np.float32)
        if release_n > 1:
            robot[phrase_end - release_n:phrase_end] *= np.linspace(1.0, 0.0, release_n, dtype=np.float32)

    robot = robot[:max(len(audio), content_end)]

    if np.any(amplitude_curve > 0):
        robot = apply_amplitude_curve_follow(
            robot, sample_rate, amplitude_curve=amplitude_curve, frame_hop_s=frame_hop_s,
            min_gain=0.6, max_gain=1.8, release_ms=110.0,
        )

    robot = normalize_loudness(robot, sample_rate, target_rms=float(sv_cfg.get("target_rms", 0.12)),
                               peak_ceiling=0.95)

    take_peak = float(np.max(np.abs(robot))) if robot.size else 0.0
    if take_peak < NOTHING_SUNG_PEAK:
        raise NothingToSingError(
            "nothing sung was found in this track, so there is no part to sing "
            "along with. The word is sung along the track's own melody, and no "
            "melody was detected in the vocal that was separated out of it."
        )

    robot = _apply_vocal_vibration_amount(robot, sample_rate, vibrato_amount)

    if accompaniment is None or not instruments_enabled:
        out = np.asarray(robot, dtype=np.float32)
        if accompaniment is None:
            print("[dsp/render-track] no separated accompaniment for this render, sending the "
                  "voice alone, to be played over the upload.")
        else:
            print("[dsp/render-track] instruments off: sending the sung take alone, one channel, "
                  "the track's own accompaniment is not in this render; the page plays the "
                  "upload under it at TRACK VOLUME.")
    elif (accompaniment.shape[-1] if accompaniment.ndim == 2 else len(accompaniment)) >= len(audio):
        bed = np.asarray(_mono_downmix(accompaniment[..., :len(audio)] if accompaniment.ndim == 2
                                       else accompaniment[:len(audio)]), dtype=np.float64)
        robot_ch = np.asarray(robot, dtype=np.float64)
        if len(bed) < len(robot_ch):
            bed = np.pad(bed, (0, len(robot_ch) - len(bed)))
        bed = bed[:len(robot_ch)]
        bed = _duck_accompaniment_under_voice(bed, robot_ch, sample_rate, max_db=DUCK_MAX_DB)
        default_peak = (float(np.max(np.abs(DEFAULT_DEMO_TRACK_VOLUME * bed + robot_ch)))
                        if robot_ch.size else 0.0)
        mix_trim = 1.0
        if default_peak > 0.95 and default_peak > 0:
            mix_trim = 0.95 / default_peak
            bed *= mix_trim
            robot_ch *= mix_trim
            default_peak *= mix_trim
        out = np.stack([bed.astype(np.float32), robot_ch.astype(np.float32)], axis=1)
        print(f"[dsp/render-track] sending the accompaniment and the sung take as two "
              f"channels (accompaniment ducked by up to {DUCK_MAX_DB:.1f} dB under the voice, "
              f"mix trimmed {mix_trim:.3f}, default-slider mix peaks at "
              f"{default_peak:.3f}), the original lead vocal is not in what the page plays.")
    buf = io.BytesIO()
    sf.write(buf, out, sample_rate, format="WAV", subtype="FLOAT")
    return buf.getvalue()

_RENDER_MEMO_LOCK = threading.Lock()
_RENDER_MEMO: "OrderedDict[tuple, bytes]" = OrderedDict()
_RENDER_MEMO_MAX = 8


def _hum_render_key(raw_audio_bytes: bytes, texture: str, voice_index: int,
                    instruments_enabled: bool, transpose_semitones,
                    vibrato_amount) -> tuple:
    import hashlib
    return ("hum", hashlib.sha1(raw_audio_bytes).hexdigest(), str(texture),
            int(voice_index or 0), bool(instruments_enabled),
            None if transpose_semitones is None else round(float(transpose_semitones), 3),
            None if vibrato_amount is None else round(float(vibrato_amount), 3))

def _memoized_hum_render(key: tuple, render):
    with _RENDER_MEMO_LOCK:
        hit = _RENDER_MEMO.get(key)
        if hit is not None:
            _RENDER_MEMO.move_to_end(key)
            return hit, True
    out = render()
    with _RENDER_MEMO_LOCK:
        _RENDER_MEMO[key] = out
        _RENDER_MEMO.move_to_end(key)
        while len(_RENDER_MEMO) > _RENDER_MEMO_MAX:
            _RENDER_MEMO.popitem(last=False)
    return out, False

def _render_track_offline(raw_audio_bytes: bytes, pitch_method: str, texture: str, voice_index: int,
                           mode_override: str | None = None, instruments_enabled: bool = True,
                           transpose_semitones: float | None = None, apply_neural: bool = True,
                           delay_ms: float | None = None, echo_amount: float | None = None,
                           contour_baseline_db: float | None = None,
                           contour_max_bright_db: float | None = None,
                           contour_max_dark_db: float | None = None,
                           vocable: str | None = None,
                           vibrato_amount: float | None = None) -> bytes:
    from config.config_loader import get_config
    from core.preprocessor import Preprocessor
    from analysis.pitch_detector import PitchDetector
    from analysis.rhythm_analyzer import RhythmAnalyzer
    from analysis.phonetic_analysis import CreeTokenizer
    from synthesis.harmony_engine import HarmonyEngine
    from synthesis.vocable_synthesizer import (
        VocableSynthesizer, apply_pitch_curve_follow, apply_amplitude_curve_follow,
    )
    import librosa

    cfg = get_config()
    sample_rate = cfg["audio"]["sample_rate"]
    frame_size = cfg["audio"]["frame_size"]

    mcfg = cfg.get("modes", {})
    effective_delay_ms = float(delay_ms) if delay_ms is not None else float(mcfg.get("delay_echo_ms", 350.0))
    effective_echo_feedback = (float(echo_amount) / 100.0) if echo_amount is not None \
        else float(mcfg.get("delay_echo_feedback", 0.45))

    robot_pitch_confidence_min = float((cfg.get("pitch", {}) or {}).get(
        "robot_confidence_threshold", 0.45))
    weak_pitch_frames = 0

    synth_cfg_for_contour = cfg.get("synthesis", {})
    _default_baseline_shift = float(synth_cfg_for_contour.get("contour_baseline_brightness_shift", 0.18))
    _default_brightness_amount = float(synth_cfg_for_contour.get("contour_brightness_amount", 0.45))
    effective_contour_baseline_db = float(contour_baseline_db) if contour_baseline_db is not None \
        else _default_baseline_shift * 10.0
    effective_contour_max_bright_db = float(contour_max_bright_db) if contour_max_bright_db is not None \
        else effective_contour_baseline_db + _default_brightness_amount * 10.0
    effective_contour_max_dark_db = float(contour_max_dark_db) if contour_max_dark_db is not None \
        else max(0.0, _default_brightness_amount * 10.0 - effective_contour_baseline_db)

    audio, in_sr = sf.read(io.BytesIO(raw_audio_bytes), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if in_sr != sample_rate:
        audio = librosa.resample(audio, orig_sr=in_sr, target_sr=sample_rate)
    audio = np.ascontiguousarray(audio, dtype=np.float32)

    percussive_spans: list = []
    if not instruments_enabled:
        try:
            window_s = min(2.0, max(0.5, len(audio) / sample_rate))
            percussive_spans = _detect_percussive_spans(audio, sample_rate, window_s=window_s, min_duration_s=0.6)
        except Exception as e:
            print(f"[neural render] percussive detection skipped: {e}")

    def _in_percussive_span(t: float) -> bool:
        return any(start <= t <= end for start, end in percussive_spans)

    preproc = Preprocessor()
    requested_method = str(pitch_method or "yin").strip().lower()
    gate_pitch, melody_pitch = _pitch_pair(requested_method)
    rhythm = RhythmAnalyzer()
    cree = CreeTokenizer()
    harmony = HarmonyEngine()
    harmony.set_texture(texture)

    call_response_mode = False
    humming_mode = False
    if mode_override:
        harmony.set_forced_mode(mode_override)
        try:
            from synthesis.accompaniment_modes import AccompanimentMode as _AccMode
            _forced = _AccMode(mode_override)
            call_response_mode = _forced == _AccMode.CALL_RESPONSE
            humming_mode = _forced == _AccMode.HUM
        except ValueError:
            call_response_mode = False
    cr_times: list[float] = []
    cr_pitch: list[float] = []
    cr_rms: list[float] = []

    harmony.set_contour_brightness_db(
        effective_contour_baseline_db, effective_contour_max_bright_db, effective_contour_max_dark_db
    )

    global synthesizer
    if synthesizer is None:
        raise RuntimeError("Synthesizer not loaded - check server startup logs")
    synth = synthesizer
    harmony.set_synthesizer(synth)

    n_frames = len(audio) // frame_size
    frame_hop_s = frame_size / sample_rate
    robot = np.zeros(len(audio) + int(4.0 * sample_rate), dtype=np.float32)

    if humming_mode:
        n_frames = 0

    runs: list[dict] = []
    current_run: dict | None = None
    HOLD_THROUGH_GAP_FRAMES = 8
    rest_gap = 0

    last_accepted_hz: float | None = None
    pending_jump_hz: float | None = None

    def _cents_between(a: float, b: float) -> float:
        return abs(1200.0 * math.log2(max(a, 1e-6) / max(b, 1e-6)))

    for i in range(n_frames):
        frame = audio[i * frame_size:(i + 1) * frame_size]
        clean, is_voiced = preproc.process(frame)
        rhythm.push_frame(clean, is_voiced)

        archer_hz = None
        phoneme_profile = cree._neutral_profile
        if is_voiced:
            gate_hz, gate_conf = gate_pitch.detect(clean)
            if melody_pitch is gate_pitch:
                hz, conf = gate_hz, gate_conf
            else:
                hz, conf = melody_pitch.detect(frame)
                if (not hz or conf < robot_pitch_confidence_min) and gate_hz is not None:
                    hz, conf = gate_hz, gate_conf
            if (hz and conf >= robot_pitch_confidence_min
                    and not (percussive_spans and _in_percussive_span(i * frame_size / sample_rate))):
                if (last_accepted_hz is not None
                        and _cents_between(hz, last_accepted_hz) > 900.0):
                    if (pending_jump_hz is not None
                            and _cents_between(hz, pending_jump_hz) < 100.0):
                        archer_hz = hz
                        pending_jump_hz = None
                        last_accepted_hz = hz
                    else:
                        pending_jump_hz = hz
                        archer_hz = None
                else:
                    archer_hz = hz
                    pending_jump_hz = None
                    last_accepted_hz = hz
            elif hz and conf < robot_pitch_confidence_min:
                weak_pitch_frames += 1
            phoneme_profile = cree.analyze(clean)
        else:
            gate_pitch.reset()
            if melody_pitch is not gate_pitch:
                melody_pitch.reset()

        frame_rms = float(np.sqrt(np.mean(clean.astype(np.float64) ** 2))) if is_voiced else 0.0

        if call_response_mode:
            cr_times.append(i * frame_hop_s)
            cr_pitch.append(archer_hz if archer_hz else float("nan"))
            cr_rms.append(frame_rms)
            continue

        if archer_hz is None and current_run is None:
            continue

        phrase = rhythm.phrase_state
        if archer_hz and phrase in ("silence", "phrase_end"):
            phrase = "singing"

        decision = harmony.decide(
            archer_hz=archer_hz, phrase_state=phrase,
            tempo_bpm=rhythm.current_tempo, phoneme_profile=phoneme_profile,
        )

        if decision.action == "sing":
            prev = current_run["decision"] if current_run is not None else None
            same_note = (
                prev is not None
                and decision.target_hz and prev.target_hz
                and _cents_between(decision.target_hz, prev.target_hz) < 35.0
                and getattr(decision, "vocable", None) == getattr(prev, "vocable", None)
            )
            rest_gap = 0
            if same_note:
                current_run["sustained"] = True
                current_run["n_frames"] += 1
                current_run["pitch_curve"].append(decision.target_hz)
                current_run["amplitude_curve"].append(frame_rms)
            else:
                current_run = {"start_frame": i, "decision": decision, "n_frames": 1,
                                "pitch_curve": [decision.target_hz],
                                "amplitude_curve": [frame_rms]}
                runs.append(current_run)
        elif decision.action == "sustain":
            rest_gap = 0
            if current_run is None:
                current_run = {"start_frame": i, "decision": decision, "n_frames": 1,
                                "sustained": True,
                                "pitch_curve": [decision.target_hz],
                                "amplitude_curve": [frame_rms]}
                runs.append(current_run)
            else:
                current_run["sustained"] = True
                current_run["n_frames"] += 1
                if decision.target_hz is not None and decision.target_hz > 0:
                    current_run["pitch_curve"].append(decision.target_hz)
                current_run["amplitude_curve"].append(frame_rms)
        elif current_run is not None and rest_gap < HOLD_THROUGH_GAP_FRAMES:
            rest_gap += 1
            current_run["sustained"] = True
            current_run["n_frames"] += 1
            last_amp = current_run["amplitude_curve"][-1] if current_run["amplitude_curve"] else 0.0
            current_run["amplitude_curve"].append(last_amp)
        else:
            current_run = None
            rest_gap = 0

    SAME_WORD_CROSSFADE_S = 0.03
    WORD_CHANGE_CROSSFADE_S = 0.09
    GAP_FADE_IN_S = 0.008
    MAX_RUN_SECONDS = 12.0

    want_layers = bool(apply_neural) and not humming_mode and not call_response_mode
    layer_buffers: list[np.ndarray] = []

    content_end = 0
    prev_vocable: str | None = None
    join_samples = int(SAME_WORD_CROSSFADE_S * sample_rate)
    def _place_piece(target: np.ndarray, piece: np.ndarray, start_sample: int,
                     vocable_changed: bool, overlap: int) -> np.ndarray:
        end_sample = start_sample + len(piece)
        if end_sample > len(target):
            target = np.pad(target, (0, end_sample - len(target)))
        if overlap > 0:
            cf = int((WORD_CHANGE_CROSSFADE_S if vocable_changed else SAME_WORD_CROSSFADE_S) * sample_rate)
            cf = max(0, min(cf, overlap, len(piece)))
            if cf > 0:
                if vocable_changed:
                    t = np.linspace(0, np.pi / 2, cf)
                    fade_in, fade_out = np.sin(t), np.cos(t)
                else:
                    fade_in = np.linspace(0, 1, cf)
                    fade_out = np.linspace(1, 0, cf)
                existing = target[start_sample:start_sample + cf]
                target[start_sample:start_sample + cf] = existing * fade_out + piece[:cf] * fade_in
                target[start_sample + cf:end_sample] = piece[cf:]
            else:
                target[start_sample:end_sample] = piece
        else:
            gap_fade = min(int(GAP_FADE_IN_S * sample_rate), len(piece))
            if gap_fade > 0 and start_sample > 0:
                piece = piece.copy()
                piece[:gap_fade] *= np.linspace(0.0, 1.0, gap_fade)
            target[start_sample:end_sample] = piece
        return target

    for run in runs:
        decision = run["decision"]
        run_seconds = run["n_frames"] * frame_hop_s
        cap_seconds = (len(audio) / sample_rate + 2.0) if run.get("sustained") else MAX_RUN_SECONDS
        n_chunks = max(1, int(np.ceil(run_seconds / cap_seconds)))
        frames_per_chunk = max(1, int(round(run_seconds / n_chunks / frame_hop_s)))
        written = 0
        for chunk_i in range(n_chunks):
            first = chunk_i * frames_per_chunk
            last = run["n_frames"] if chunk_i == n_chunks - 1 else (chunk_i + 1) * frames_per_chunk
            if last <= first:
                continue
            chunk = dataclasses.replace(decision, duration_s=(last - first) * frame_hop_s)
            if want_layers:
                pieces = synth.synthesize_stems(chunk, blocking=True, legato=(chunk_i > 0))
            else:
                pieces = [synth.synthesize(chunk, blocking=True, apply_crossfade=False,
                                           legato=(chunk_i > 0))]

            pitch_all, amp_all = run["pitch_curve"], run["amplitude_curve"]
            if len(pitch_all) == run["n_frames"] and len(amp_all) == run["n_frames"]:
                pitch_part, amp_part = pitch_all[first:last], amp_all[first:last]
            else:
                pitch_part, amp_part = (pitch_all, amp_all) if chunk_i == 0 else ([], [])

            pitch_curve = np.asarray(pitch_part, dtype=np.float64)
            _has_curve = pitch_curve.size >= 2 and bool(chunk.target_hz)
            amplitude_curve = np.asarray(amp_part, dtype=np.float64)
            if _has_curve:
                voiced_curve = pitch_curve[pitch_curve > 0]
                reference = float(np.median(voiced_curve)) if voiced_curve.size else float(chunk.target_hz)
                if reference > 0:
                    pitch_curve = float(chunk.target_hz) * (pitch_curve / reference)

            followed: list[np.ndarray] = []
            for piece in pieces:
                piece = np.asarray(piece, dtype=np.float32).copy()
                if _has_curve:
                    piece = apply_pitch_curve_follow(
                        piece, sample_rate, base_hz=chunk.target_hz,
                        pitch_curve_hz=pitch_curve, frame_hop_s=frame_hop_s,
                    )
                if amplitude_curve.size >= 2:
                    piece = apply_amplitude_curve_follow(
                        piece, sample_rate, amplitude_curve=amplitude_curve, frame_hop_s=frame_hop_s,
                    )
                followed.append(np.asarray(piece, dtype=np.float32).copy())
            scratch = followed[0] if len(followed) == 1 else np.sum(
                np.stack(followed, axis=0), axis=0, dtype=np.float64).astype(np.float32)

            start_sample = run["start_frame"] * frame_size + written - (join_samples if chunk_i > 0 else 0)
            end_sample = start_sample + len(scratch)

            vocable_changed = prev_vocable is not None and getattr(chunk, "vocable", None) != prev_vocable
            overlap = content_end - start_sample

            robot = _place_piece(robot, scratch, start_sample, vocable_changed, overlap)
            if want_layers:
                while len(layer_buffers) < len(followed):
                    layer_buffers.append(np.zeros_like(robot))
                for li, piece in enumerate(followed):
                    layer_buffers[li] = _place_piece(layer_buffers[li], piece, start_sample,
                                                     vocable_changed, overlap)

            content_end = max(content_end, end_sample)
            prev_vocable = getattr(chunk, "vocable", None)
            written += len(scratch)

    part_len = max(len(audio), content_end)
    robot = robot[:part_len]
    layer_buffers = [np.asarray(layer[:part_len], dtype=np.float32) for layer in layer_buffers]

    hum_part_is_final = False
    if humming_mode:
        from synthesis.hum_voice import HumConfig
        from synthesis.accompaniment_modes import (AccompanimentMode as _HumMode,
                                                  DEFAULT_TEXTURE as _HUM_DEFAULT_TEXTURE)
        hum_cfg = HumConfig.from_config(cfg)
        hum_texture = harmony._texture_override or _HUM_DEFAULT_TEXTURE.get(_HumMode.HUM)
        hum_layer = harmony.texture_params.get(hum_texture)
        hum_voices = int(getattr(hum_layer, "num_voices", 1))
        hum_detune = float(getattr(hum_layer, "detune_spread_cents", 0.0))
        hum_jitter = float(getattr(hum_layer, "timing_jitter_ms", 0.0))
        robot = _render_hum_ensemble(audio, sample_rate, hum_cfg, hum_voices,
                                     hum_detune, hum_jitter)
        hum_part_is_final = True

        hum_rms = float(np.sqrt(np.mean(np.square(robot, dtype=np.float64)))) if robot.size else 0.0
        if 0.0 < hum_rms < HUM_RMS_TARGET:
            gain = HUM_RMS_TARGET / hum_rms
            peak_now = float(np.max(np.abs(robot)))
            if peak_now * gain > 0.95:
                gain = 0.95 / max(peak_now, 1e-9)
            robot = robot * gain
            print(f"[hum] brought to the level every other mode renders at: RMS "
                  f"{hum_rms:.3f} -> {np.sqrt(np.mean(np.square(robot, dtype=np.float64))):.3f} "
                  f"({20 * math.log10(gain):+.1f} dB), peak now {float(np.max(np.abs(robot))):.2f}")

    if call_response_mode:
        from synthesis.accompaniment_modes import AccompanimentMode, DEFAULT_TEXTURE, VoiceTexture
        from synthesis.call_response import CallResponseCfg, render_call_response

        texture_enum = harmony._texture_override or DEFAULT_TEXTURE.get(
            AccompanimentMode.CALL_RESPONSE, VoiceTexture.SOLO)
        layer = harmony.texture_params.get(texture_enum)
        cr_cfg = CallResponseCfg.from_config(cfg)
        part, answers, cr_track = render_call_response(
            np.asarray(cr_times), np.asarray(cr_pitch), np.asarray(cr_rms),
            frame_hop_s, sample_rate, total_samples=len(audio),
            cfg=cr_cfg, synthesizer=synth, tempo_bpm=rhythm.current_tempo,
            voices=layer.num_voices, detune_spread_cents=layer.detune_spread_cents,
            timing_jitter_ms=layer.timing_jitter_ms, reverb_amount=layer.reverb_amount,
        )
        robot = part
        if not answers:
            if cr_track.calls:
                raise NothingToSingError(
                    "Archer never paused long enough for the robot to answer. Call and "
                    "response needs a breath between phrases, and this track is sung "
                    "straight through without one."
                )
            raise NothingToSingError(
                "nothing sung was found in this track, so there is no phrase for the "
                "robot to answer. No melodic material was detected in it."
            )

    robot = _apply_vocal_vibration_amount(robot, sample_rate, vibrato_amount)
    if want_layers and layer_buffers:
        layer_buffers = [_apply_vocal_vibration_amount(layer, sample_rate, vibrato_amount)
                         for layer in layer_buffers]
    if vibrato_amount and float(vibrato_amount) > 0:
        print(f"[render-track] vocal fold vibration at {float(vibrato_amount):.0f}% on the "
              f"whole part, every mode")
    if weak_pitch_frames:
        pct = 100.0 * weak_pitch_frames / max(1, n_frames)
        print(f"[render-track] held the current note on {weak_pitch_frames} frame(s) "
              f"({pct:.1f}% of the track) whose pitch reading was under "
              f"{robot_pitch_confidence_min:.2f} confidence, instead of following it.")

    peak = float(np.max(np.abs(robot))) if robot.size else 0.0
    if peak > 1.0:
        trim_peak = 1.0 / peak
        robot = robot * trim_peak
        layer_buffers = [layer * trim_peak for layer in layer_buffers]

    if peak < NOTHING_SUNG_PEAK:
        raise NothingToSingError(
            "nothing sung was found in this track, so there is no part for the "
            "robot to sing. No melodic material was detected in it."
        )

    if mode_override == "delayed_response":
        robot = apply_echo_effect(robot, sample_rate, effective_delay_ms, effective_echo_feedback)
        layer_buffers = [apply_echo_effect(layer, sample_rate, effective_delay_ms,
                                           effective_echo_feedback)
                         for layer in layer_buffers]

    if not apply_neural or hum_part_is_final or not want_layers or not layer_buffers:
        robot = _match_part_level(robot, sample_rate)
        out_buf = io.BytesIO()
        sf.write(out_buf, robot.astype(np.float32), sample_rate, format="WAV")
        return out_buf.getvalue()

    timeout_s = float(cfg.get("synthesis", {}).get("neural", {}).get("offline_render_timeout_s", 900))
    n_layers = len(layer_buffers)
    distribute = bool(getattr(neural_timbre, "distribute_voices_across_choir", True))
    n_models = int(getattr(neural_timbre, "num_voices_configured", 1) or 1)
    harmony_rank = 0

    t_layers = time.perf_counter()
    total_len = max(len(layer) for layer in layer_buffers)
    converted_mix = np.zeros(total_len, dtype=np.float64)
    converted_count = 0
    layer_times: list[float] = []
    for li, layer in enumerate(layer_buffers):
        if li == 0 or not distribute or n_models <= 1:
            layer_voice = voice_index
        else:
            layer_voice = harmony_rank % n_models
            harmony_rank += 1
        t_one = time.perf_counter()
        piece = neural_timbre.convert_blocking(
            np.asarray(layer, dtype=np.float32), sample_rate, voice_index=layer_voice,
            timeout_s=timeout_s, transpose_semitones=transpose_semitones,
        )
        layer_times.append(time.perf_counter() - t_one)
        if piece is None:
            print(f"[neural render] layer {li + 1}/{n_layers} kept its DSP audio: "
                  f"the sidecar did not answer (voice {layer_voice})")
            piece = layer
        else:
            converted_count += 1
        piece = np.asarray(piece, dtype=np.float32)
        if piece.size != total_len:
            piece = piece[:total_len] if piece.size > total_len else np.pad(piece, (0, total_len - piece.size))
        converted_mix += piece

    elapsed_layers = time.perf_counter() - t_layers
    print(f"[neural render] {n_layers} layer(s), {converted_count} converted on their own "
          f"(voice(s) {voice_index}"
          f"{', round-robin over ' + str(n_models) + ' models' if distribute and n_models > 1 else ''}), "
          f"{elapsed_layers:.1f}s total "
          f"({', '.join(f'{t:.1f}s' for t in layer_times)}), mixed at their rendered levels")
    if converted_count == 0:
        print("[neural render] no layer converted; answering with the DSP part instead")

    converted = _match_part_level(np.asarray(converted_mix, dtype=np.float32), sample_rate)

    out_buf = io.BytesIO()
    sf.write(out_buf, converted.astype(np.float32), sample_rate, format="WAV")
    return out_buf.getvalue()

def _isolated_vocal_wav_for_render(raw: bytes) -> bytes:
    try:
        isolated = _transcription_vocal(raw)
    except Exception as e:
        print(f"[dsp render] vocal isolation failed ({e}); analysing the uploaded mix.")
        return raw
    if isolated is None:
        return raw
    vocal, vocal_sr = isolated
    if vocal_sr <= 0 or np.size(vocal) == 0:
        return raw
    out = io.BytesIO()
    sf.write(out, np.asarray(vocal, dtype=np.float32), int(vocal_sr),
             format="WAV", subtype="PCM_16")
    return out.getvalue()

@app.post("/api/dsp/render-track")
async def render_dsp_track(
    file: UploadFile = File(...),
    texture: str = Form("solo"),
    pitch_method: str = Form("yin"),
    mode: str = Form(""),
    instruments_enabled: bool = Form(True),
    delay_ms: float | None = Form(None),
    echo_amount: float | None = Form(None),
    contour_baseline_db: float | None = Form(None),
    contour_max_bright_db: float | None = Form(None),
    contour_max_dark_db: float | None = Form(None),
    vocable: str = Form("mix"),
    vibrato_amount: float | None = Form(None),
):
    try:
        raw = await file.read()
        if not instruments_enabled:
            raw = await asyncio.to_thread(_isolated_vocal_wav_for_render, raw)
        single_vocable = (vocable or "").strip().lower()
        if single_vocable and single_vocable != "mix" and not _is_hum_mode(mode):
            wav_bytes = await asyncio.to_thread(
                _render_track_single_vocable_offline, raw, pitch_method, single_vocable,
                instruments_enabled, vibrato_amount,
            )
        else:
            def _render_dsp_part():
                return _render_track_offline(
                    raw,
                    pitch_method,
                    texture,
                    0,
                    mode or None,
                    instruments_enabled,
                    None,
                    False,
                    delay_ms,
                    echo_amount,
                    contour_baseline_db,
                    contour_max_bright_db,
                    contour_max_dark_db,
                    None,
                    vibrato_amount,
                )

            if _is_hum_mode(mode):
                wav_bytes, from_memo = await asyncio.to_thread(
                    _memoized_hum_render,
                    _hum_render_key(raw, texture, 0, instruments_enabled, None, vibrato_amount),
                    _render_dsp_part,
                )
                if from_memo:
                    print("[dsp hum] this track's hum is already rendered, playing it back "
                          "rather than rendering it again")
            else:
                wav_bytes = await asyncio.to_thread(_render_dsp_part)
        return Response(content=wav_bytes, media_type="audio/wav")
    except NothingToSingError as e:
        print(f"[dsp render-track] refused: {e}")
        return JSONResponse({"error": str(e)}, status_code=422)
    except Exception as e:
        print(f"[dsp track render error] {e}")
        return JSONResponse({"error": f"Render failed: {e}"}, status_code=500)

@app.post("/api/neural/render-track")
async def render_neural_track(
    file: UploadFile = File(...),
    texture: str = Form("solo"),
    pitch_method: str = Form("rmvpe"),
    voice_index: int = Form(0),
    mode: str = Form(""),
    instruments_enabled: bool = Form(True),
    transpose_semitones: float | None = Form(None),
    delay_ms: float | None = Form(None),
    echo_amount: float | None = Form(None),
    contour_baseline_db: float | None = Form(None),
    contour_max_bright_db: float | None = Form(None),
    contour_max_dark_db: float | None = Form(None),
    vibrato_amount: float | None = Form(None),
):
    if neural_timbre is None or not neural_timbre.enabled or not neural_timbre._reachable:
        return JSONResponse(
            {"error": "Neural stage not ready, check synthesis.neural.enabled in "
                      "config.yaml and that neural_env/rvc_server.py is running. "
                      "See GET /neural/status for details."},
            status_code=503,
        )

    try:
        raw = await file.read()

        def _render_neural_part():
            return _render_track_offline(
                raw, pitch_method, texture, voice_index,
                mode_override=(mode or None), instruments_enabled=instruments_enabled,
                transpose_semitones=transpose_semitones,
                delay_ms=delay_ms, echo_amount=echo_amount,
                contour_baseline_db=contour_baseline_db,
                contour_max_bright_db=contour_max_bright_db,
                contour_max_dark_db=contour_max_dark_db,
                vibrato_amount=vibrato_amount,
            )

        if _is_hum_mode(mode):
            wav_bytes, from_memo = await asyncio.to_thread(
                _memoized_hum_render,
                _hum_render_key(raw, texture, voice_index, instruments_enabled,
                                transpose_semitones, vibrato_amount),
                _render_neural_part,
            )
            if from_memo:
                print("[neural hum] this track's hum is already rendered, playing it back "
                      "rather than rendering it again")
        else:
            wav_bytes = await asyncio.to_thread(_render_neural_part)
        return Response(content=wav_bytes, media_type="audio/wav")
    except NothingToSingError as e:
        print(f"[neural render-track] refused: {e}")
        return JSONResponse({"error": str(e)}, status_code=422)
    except Exception as e:
        print(f"[neural track render error] {e}")
        return JSONResponse({"error": f"Render failed: {e}"}, status_code=500)

_demucs_model = None
_demucs_lock = threading.Lock()


def _get_demucs_model():
    global _demucs_model
    if _demucs_model is not None:
        return _demucs_model
    with _demucs_lock:
        if _demucs_model is None:
            from demucs.pretrained import get_model
            print("[demucs] loading htdemucs source-separation model (first call only, "
                  "downloads weights if not already cached)...")
            _demucs_model = get_model("htdemucs")
            _demucs_model.eval()
            print("[demucs] htdemucs ready.")
    return _demucs_model

def _separate_vocal(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    vocal, _bed = _separate_stems(audio, sample_rate)
    return vocal

def _separate_stems(audio: np.ndarray, sample_rate: int):
    import torch
    from demucs.apply import apply_model
    from demucs.audio import convert_audio

    model = _get_demucs_model()
    wav = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)).unsqueeze(0)
    if wav.shape[0] == 1:
        wav = wav.expand(2, -1)
    wav = convert_audio(wav, sample_rate, model.samplerate, model.audio_channels)

    with torch.no_grad():
        sources = apply_model(model, wav.unsqueeze(0), device="cpu", progress=False,
                              shifts=1, overlap=0.5)[0]

    source_names = model.sources
    vocals_idx = source_names.index("vocals")
    vocal_stem = sources[vocals_idx].mean(dim=0).cpu().numpy()
    bed_stem = sum(sources[i] for i in range(len(source_names)) if i != vocals_idx).cpu().numpy()
    if bed_stem.ndim == 2 and bed_stem.shape[0] == 1:
        bed_stem = bed_stem[0]

    if model.samplerate != sample_rate:
        import librosa
        vocal_stem = np.asarray(librosa.resample(vocal_stem, orig_sr=model.samplerate,
                                                target_sr=sample_rate, axis=-1), dtype=np.float32)
        bed_stem = np.asarray(librosa.resample(bed_stem, orig_sr=model.samplerate,
                                               target_sr=sample_rate, axis=-1), dtype=np.float32)

    n = len(audio)

    def _fit(stem):
        stem = np.asarray(stem, dtype=np.float32)
        if stem.ndim == 2:
            if stem.shape[-1] == n:
                return stem
            if stem.shape[-1] > n:
                return stem[:, :n]
            return np.pad(stem, ((0, 0), (0, n - stem.shape[-1])))
        if len(stem) == n:
            return stem
        if len(stem) > n:
            return stem[:n]
        return np.pad(stem, (0, n - len(stem)))

    return _fit(vocal_stem), _fit(bed_stem)

def _mono_downmix(stem: np.ndarray) -> np.ndarray:
    stem = np.asarray(stem, dtype=np.float32)
    return stem.mean(axis=0) if stem.ndim == 2 else stem

def _decode_mono_for_conversion(raw_audio_bytes: bytes, floor: int = 44100):
    audio, in_sr = sf.read(io.BytesIO(raw_audio_bytes), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    sample_rate = in_sr if in_sr >= floor else floor
    if in_sr != sample_rate:
        import librosa
        audio = librosa.resample(audio, orig_sr=in_sr, target_sr=sample_rate)
    return np.ascontiguousarray(audio, dtype=np.float32), sample_rate

_BACKING_BED_LOCK = threading.Lock()
_BACKING_BED_CACHE: "OrderedDict[str, dict]" = OrderedDict()
_BACKING_BED_MAX_TRACKS = 2


def _backing_bed_key(raw_audio_bytes: bytes) -> str:
    import hashlib
    return hashlib.sha1(raw_audio_bytes).hexdigest()[:16]

def _backing_bed_status(track_key: str | None) -> str:
    if not track_key:
        return "none"
    with _BACKING_BED_LOCK:
        entry = _BACKING_BED_CACHE.get(track_key)
    return entry["status"] if entry else "unknown"

def _backing_stem_slice(track_key: str | None, stem: str, offset_s: float | None, sample_rate: int,
                        length: int):
    if not track_key or offset_s is None or length <= 0:
        return None
    with _BACKING_BED_LOCK:
        entry = _BACKING_BED_CACHE.get(track_key)
        if entry is None or entry["status"] != "ready":
            return None
        bed = entry.get(stem)
        bed_sr = entry["sample_rate"]
    if bed is None or bed_sr <= 0:
        return None
    start = int(round(max(0.0, float(offset_s)) * bed_sr))
    total = bed.shape[-1] if bed.ndim == 2 else len(bed)
    if start >= total:
        return None
    stop = min(total, start + int(round(length * bed_sr / float(sample_rate))))
    slice_ = np.asarray(bed[..., start:stop] if bed.ndim == 2 else bed[start:stop], dtype=np.float32)
    if slice_.shape[-1] < 2:
        return None
    if bed_sr != sample_rate:
        import librosa
        slice_ = np.asarray(librosa.resample(slice_, orig_sr=bed_sr, target_sr=sample_rate, axis=-1),
                            dtype=np.float32)
    return np.ascontiguousarray(_mono_downmix(slice_), dtype=np.float32)

def _backing_bed_slice(track_key: str | None, offset_s: float | None, sample_rate: int,
                       length: int):
    return _backing_stem_slice(track_key, "audio", offset_s, sample_rate, length)

def _backing_vocal_slice(track_key: str | None, offset_s: float | None, sample_rate: int,
                         length: int):
    return _backing_stem_slice(track_key, "vocal", offset_s, sample_rate, length)

def _start_backing_bed_separation(raw_audio_bytes: bytes, track_key: str,
                                  min_duration_s: float = 6.0) -> bool:
    with _BACKING_BED_LOCK:
        entry = _BACKING_BED_CACHE.get(track_key)
        if entry is not None:
            _BACKING_BED_CACHE.move_to_end(track_key)
            return False
        _BACKING_BED_CACHE[track_key] = {
            "status": "running", "audio": None, "vocal": None, "sample_rate": 0,
            "mix_rms": 0.0,
        }
        while len(_BACKING_BED_CACHE) > _BACKING_BED_MAX_TRACKS:
            _BACKING_BED_CACHE.popitem(last=False)

    try:
        audio, sample_rate = _decode_mono_for_conversion(raw_audio_bytes)
    except Exception as e:
        with _BACKING_BED_LOCK:
            _BACKING_BED_CACHE.pop(track_key, None)
        print(f"[backing bed] could not decode the upload for separation ({e})")
        return False
    if len(audio) / float(sample_rate) < min_duration_s:
        with _BACKING_BED_LOCK:
            _BACKING_BED_CACHE.pop(track_key, None)
        return False

    mix_rms = float(np.sqrt(np.mean(np.asarray(audio, dtype=np.float64) ** 2)))
    with _BACKING_BED_LOCK:
        entry = _BACKING_BED_CACHE.get(track_key)
        if entry is None or entry.get("status") != "running":
            return False
        entry["mix_rms"] = mix_rms

    def _work():
        t0 = time.time()
        try:
            vocal, bed = _separate_stems(audio, sample_rate)
            with _BACKING_BED_LOCK:
                _BACKING_BED_CACHE[track_key] = {
                    "status": "ready", "audio": np.asarray(bed, dtype=np.float32),
                    "vocal": np.asarray(vocal, dtype=np.float32),
                    "sample_rate": sample_rate,
                    "mix_rms": mix_rms,
                }
            print(f"[backing bed] separated the upload's accompaniment in {time.time() - t0:.1f}s "
                  f"({len(audio) / sample_rate:.1f}s of audio), Live mode with instruments On now "
                  "plays the track's real instruments, with the original lead vocal not in it.")
        except Exception as e:
            with _BACKING_BED_LOCK:
                _BACKING_BED_CACHE[track_key] = {
                    "status": "failed", "audio": None, "vocal": None, "sample_rate": 0,
                }
            print(f"[backing bed] separation failed ({e}), Live mode keeps using each chunk's "
                  "own bed instead.")

    threading.Thread(target=_work, name="backing-bed", daemon=True).start()
    print(f"[backing bed] separating the upload's accompaniment in the background "
          f"({len(audio) / sample_rate:.1f}s of audio)...")
    return True

def _silence_instrumental_spans(audio: np.ndarray, sample_rate: int, log_prefix: str,
                                 frame_s: float = 0.10, min_span_s: float = 0.3,
                                 harmonic_ratio_threshold: float = 0.35,
                                 flatness_threshold: float = 0.35) -> np.ndarray:
    n = len(audio)
    if n < int(frame_s * sample_rate):
        return audio

    import librosa
    harmonic, percussive = librosa.effects.hpss(audio)

    hop = max(1, int(frame_s * sample_rate))
    n_frames = max(1, n // hop)

    stft_mag = np.abs(librosa.stft(audio, n_fft=1024, hop_length=256)) + 1e-10
    flatness_full = librosa.feature.spectral_flatness(S=stft_mag)[0]
    flatness_times = librosa.frames_to_time(np.arange(len(flatness_full)), sr=sample_rate, hop_length=256)

    is_instrumental = np.zeros(n_frames, dtype=bool)
    for i in range(n_frames):
        start_i = i * hop
        end_i = min(n, start_i + hop)
        he = float(np.sum(harmonic[start_i:end_i].astype(np.float64) ** 2))
        pe = float(np.sum(percussive[start_i:end_i].astype(np.float64) ** 2))
        total = he + pe
        if total <= 1e-9:
            continue
        ratio = he / total

        t0, t1 = start_i / sample_rate, end_i / sample_rate
        mask = (flatness_times >= t0) & (flatness_times < t1)
        flat = float(np.mean(flatness_full[mask])) if np.any(mask) else 1.0

        is_instrumental[i] = not (ratio >= harmonic_ratio_threshold and flat <= flatness_threshold)

    spans = []
    cur_start = None
    for i in range(n_frames):
        if is_instrumental[i] and cur_start is None:
            cur_start = i * hop / sample_rate
        elif not is_instrumental[i] and cur_start is not None:
            end_t = i * hop / sample_rate
            if end_t - cur_start >= min_span_s:
                spans.append((cur_start, end_t))
            cur_start = None
    if cur_start is not None:
        end_t = n / sample_rate
        if end_t - cur_start >= min_span_s:
            spans.append((cur_start, end_t))

    if not spans:
        return audio

    audio = audio.copy()
    fade_samples = int(0.02 * sample_rate)
    for start_s, end_s in spans:
        start_i = max(0, int(start_s * sample_rate))
        end_i = min(len(audio), int(end_s * sample_rate))
        if end_i <= start_i:
            continue
        audio[start_i:end_i] = 0.0
        fo = min(fade_samples, start_i)
        if fo > 0:
            audio[start_i - fo:start_i] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)
        fi = min(fade_samples, len(audio) - end_i)
        if fi > 0:
            audio[end_i:end_i + fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)

    print(f"[{log_prefix}] (fallback) silenced {len(spans)} instrumental span(s) totaling "
          f"{sum(e - s for s, e in spans):.1f}s (frame-level HPSS, {n / sample_rate:.1f}s clip)")
    return audio

def _convert_track_direct(raw_audio_bytes: bytes, voice_index: int, pad_seconds: float | None = None,
                           instruments_enabled: bool = True, transpose_semitones: float | None = None,
                           track_key: str | None = None, track_offset_s: float | None = None,
                           vibrato_amount: float | None = None):
    from config.config_loader import get_config
    import librosa

    cfg = get_config()

    audio, sample_rate = _decode_mono_for_conversion(raw_audio_bytes)
    bed_kind = "none"

    DEMUCS_MIN_DURATION_S = 6.0
    LIVE_BED_DRUM_SUPPORT = 0.75
    LIVE_BED_HPSS_MARGIN = 2.0
    BED_DUCK_DB = 4.0
    duration_s = len(audio) / sample_rate
    is_live_chunk = pad_seconds is not None

    audio_for_rvc = audio
    keep_bed = None

    if is_live_chunk:
        separated_vocal = _backing_vocal_slice(track_key, track_offset_s, sample_rate, len(audio))
        if separated_vocal is not None and len(separated_vocal) > 1:
            audio_for_rvc = separated_vocal
            print(f"[convert-track direct] live chunk: the model is fed the upload's own "
                  f"separated lead vocal ({len(separated_vocal) / sample_rate:.1f}s slice at "
                  f"{float(track_offset_s or 0.0):.1f}s), with no drums and no instruments in "
                  "it, so what comes back is a re-sung voice rather than re-sung percussion.")
        else:
            try:
                audio_for_rvc = _silence_instrumental_spans(audio, sample_rate, "convert-track direct")
            except Exception as e:
                print(f"[convert-track direct] instrumental-span muting on a live chunk failed ({e}) "
                      ", sending the chunk as-is")
                audio_for_rvc = audio

        if instruments_enabled:
            separated_bed = _backing_bed_slice(track_key, track_offset_s, sample_rate, len(audio))
            if separated_bed is not None:
                keep_bed = separated_bed
                bed_kind = "separation"
                print(f"[convert-track direct] live chunk: bed taken from the upload's own separated "
                      f"accompaniment ({len(separated_bed) / sample_rate:.1f}s slice at "
                      f"{float(track_offset_s or 0.0):.1f}s), the track's real instruments, with "
                      "the original lead vocal not in them.")
            else:
                try:
                    _harmonic, percussive = librosa.effects.hpss(audio, margin=LIVE_BED_HPSS_MARGIN)
                    residual = audio - audio_for_rvc
                    keep_bed = np.ascontiguousarray(
                        residual + percussive * LIVE_BED_DRUM_SUPPORT, dtype=np.float32)
                    bed_kind = "drums"
                    bed_energy = float(np.sum(np.abs(keep_bed)) / max(1e-9, float(np.sum(np.abs(audio)))) * 100.0)
                    gap_energy = float(np.sum(np.abs(residual)) / max(1e-9, float(np.sum(np.abs(audio)))) * 100.0)
                    print(f"[convert-track direct] live chunk: bed rebuilt ({bed_energy:.0f}% of the chunk's "
                          f"energy; {gap_energy:.0f}% of it the un-sung material, the rest drums held "
                          f"under the voice), no original lead vocal in it. (Separated accompaniment "
                          f"for this chunk: {_backing_bed_status(track_key)}, so this one gets the "
                          "drums-only bed instead.)")
                except Exception as e:
                    print(f"[convert-track direct] live bed rebuild failed ({e}), "
                          "the chunk comes back voice-only.")
                    keep_bed = None
    elif duration_s >= DEMUCS_MIN_DURATION_S:
        try:
            vocal_stem, bed = _separate_stems(audio, sample_rate)
            audio_for_rvc = vocal_stem
            if instruments_enabled:
                keep_bed = _mono_downmix(bed)
                bed_kind = "demucs"
                print(f"[convert-track direct] separated vocal from instrumental via Demucs "
                      f"({duration_s:.1f}s clip), RVC converts the isolated vocal only, and the "
                      "instruments come back with it as a second channel, so the page plays a "
                      "standalone sing-along instead of the uploaded original.")
            else:
                print(f"[convert-track direct] separated vocal from instrumental via Demucs "
                      f"({duration_s:.1f}s clip), RVC converts the isolated vocal only, and "
                      "the instrumental is discarded entirely: \"instruments off\" means the "
                      "robot performs solo, with no drum/instrument sound in the output at all.")
        except Exception as e:
            print(f"[convert-track direct] Demucs separation failed ({e}), falling back "
                  "to frame-level instrumental muting for this render.")
            audio_for_rvc = _silence_instrumental_spans(audio, sample_rate, "convert-track direct")
    else:
        audio_for_rvc = _silence_instrumental_spans(audio, sample_rate, "convert-track direct")

    timeout_s = float(cfg.get("synthesis", {}).get("neural", {}).get("offline_render_timeout_s", 900))
    converted = neural_timbre.convert_blocking(
        audio_for_rvc, sample_rate, voice_index=voice_index, timeout_s=timeout_s, pad_seconds=pad_seconds,
        transpose_semitones=transpose_semitones,
    )
    if converted is None:
        raise RuntimeError(
            "Neural sidecar conversion failed or timed out, check that neural_env/rvc_server.py "
            "is running and see its terminal output / GET /neural/status."
        )

    final = np.asarray(converted, dtype=np.float32)
    if final.ndim > 1:
        final = final.mean(axis=1)

    final = _apply_vocal_vibration_amount(final, sample_rate, vibrato_amount)

    if keep_bed is not None:
        n = min(len(final), len(keep_bed))
        bed = np.asarray(keep_bed[:n], dtype=np.float32)
        voc = final[:n]
        if bed_kind in ("demucs", "separation"):
            bed = np.asarray(
                _duck_accompaniment_under_voice(bed, voc, sample_rate, max_db=BED_DUCK_DB),
                dtype=np.float32,
            )
        peak = float(np.max(np.abs(bed + voc))) if n else 0.0
        trim = (0.95 / peak) if peak > 0.95 else 1.0
        final = np.stack([bed * trim, voc * trim], axis=1)
        duck_note = (f", ducked {BED_DUCK_DB:.1f} dB under the voice where it sings"
                     if bed_kind in ("demucs", "separation") else "")
        print(f"[convert-track direct] sending two channels (instruments + converted voice, "
              f"bed '{bed_kind}'{duck_note}, trim {trim:.3f}, peaks at {peak * trim:.3f}): the "
              "uploaded original is not played over this, so only one voice is heard.")

    out_buf = io.BytesIO()
    sf.write(out_buf, final.astype(np.float32), sample_rate, format="WAV")
    return out_buf.getvalue(), bed_kind

@app.post("/api/neural/convert-track")
async def convert_neural_track(
    file: UploadFile = File(...),
    voice_index: int = Form(0),
    pad_seconds: float | None = Form(None),
    instruments_enabled: bool = Form(True),
    transpose_semitones: float | None = Form(None),
    track_key: str | None = Form(None),
    track_offset_s: float | None = Form(None),
    mode: str = Form(""),
    vibrato_amount: float | None = Form(None),
):
    if neural_timbre is None or not neural_timbre.enabled or not neural_timbre._reachable:
        return JSONResponse(
            {"error": "Neural stage not ready, check synthesis.neural.enabled in "
                      "config.yaml and that neural_env/rvc_server.py is running. "
                      "See GET /neural/status for details."},
            status_code=503,
        )
    if _is_hum_mode(mode):
        try:
            raw = await file.read()
            hum_key = _hum_render_key(raw, "solo", voice_index, False,
                                      transpose_semitones, vibrato_amount)
            wav_bytes, from_memo = await asyncio.to_thread(
                _memoized_hum_render, hum_key,
                lambda: _render_track_offline(
                    raw, "yin", "solo", voice_index,
                    "solo_humming", False, transpose_semitones, True,
                    None, None, None, None, None, None, vibrato_amount,
                ),
            )
            if from_memo:
                print("[neural hum] this chunk's hum is already rendered, playing it back "
                      "rather than rendering it again")
            return Response(content=wav_bytes, media_type="audio/wav",
                            headers={"X-Backing-Bed": "none",
                                     "X-Render-Replayed": "1" if from_memo else "0"})
        except NothingToSingError as e:
            return JSONResponse({"error": str(e)}, status_code=422)
        except Exception as e:
            print(f"[neural hum error] {e}")
            return JSONResponse({"error": f"Humming failed: {e}"}, status_code=500)
    try:
        raw = await file.read()
        wav_bytes, bed_kind = await asyncio.to_thread(
            _convert_track_direct, raw, voice_index, pad_seconds, instruments_enabled,
            transpose_semitones, track_key, track_offset_s, vibrato_amount,
        )
        return Response(content=wav_bytes, media_type="audio/wav",
                        headers={"X-Backing-Bed": bed_kind})
    except Exception as e:
        print(f"[neural direct convert error] {e}")
        return JSONResponse({"error": f"Conversion failed: {e}"}, status_code=500)

@app.post("/api/neural/backing-bed")
async def neural_backing_bed(file: UploadFile = File(...)):
    try:
        raw = await file.read()
        key = _backing_bed_key(raw)
        started = await asyncio.to_thread(_start_backing_bed_separation, raw, key)
        status = _backing_bed_status(key)
        print(f"[backing bed] track {key}: {'started' if started else 'already known'} ({status})")
        return JSONResponse({"track_key": key, "status": status, "started": started})
    except Exception as e:
        print(f"[backing bed error] {e}")
        return JSONResponse({"error": f"Could not start the backing-track separation: {e}"},
                            status_code=500)

@app.get("/api/neural/backing-bed/status")
async def neural_backing_bed_status(track_key: str = ""):
    return JSONResponse({"track_key": track_key, "status": _backing_bed_status(track_key or None)})

@app.get("/api/neural/backing-bed/track")
async def neural_backing_bed_track(track_key: str = ""):
    if not track_key:
        return JSONResponse({"error": "track_key is required"}, status_code=400)
    with _BACKING_BED_LOCK:
        entry = _BACKING_BED_CACHE.get(track_key)
        if entry is None:
            return JSONResponse({"status": "unknown"}, status_code=409)
        if entry["status"] != "ready":
            return JSONResponse({"status": entry["status"]}, status_code=409)
        bed = entry.get("audio")
        bed_sr = int(entry.get("sample_rate") or 0)
        mix_rms = float(entry.get("mix_rms") or 0.0)
    if bed is None or bed_sr <= 0:
        return JSONResponse({"status": "unknown"}, status_code=409)

    audio = np.asarray(bed, dtype=np.float32)
    bed_rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2))) if audio.size else 0.0
    if mix_rms > 1e-6 and bed_rms > 1e-6:
        gain = min(4.0, max(0.25, mix_rms / bed_rms))
        audio = (audio * gain).astype(np.float32)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 0.99:
        audio = (audio * (0.99 / peak)).astype(np.float32)

    out_buf = io.BytesIO()
    sf.write(out_buf, audio.T if audio.ndim == 2 else audio, bed_sr,
             format="WAV", subtype="PCM_16")
    return Response(content=out_buf.getvalue(), media_type="audio/wav",
                    headers={"X-Separation-Channels": str(audio.shape[0] if audio.ndim == 2 else 1),
                             "X-Sample-Rate": str(bed_sr)})

@app.get("/api/neural/backing-bed/vocal")
async def neural_backing_bed_vocal(track_key: str = ""):
    if not track_key:
        return JSONResponse({"error": "track_key is required"}, status_code=400)
    with _BACKING_BED_LOCK:
        entry = _BACKING_BED_CACHE.get(track_key)
        if entry is None:
            return JSONResponse({"status": "unknown"}, status_code=409)
        if entry["status"] != "ready":
            return JSONResponse({"status": entry["status"]}, status_code=409)
        vocal = entry.get("vocal")
        vocal_sr = int(entry.get("sample_rate") or 0)
    if vocal is None or vocal_sr <= 0:
        return JSONResponse({"status": "unknown"}, status_code=409)

    audio = np.asarray(vocal, dtype=np.float32)
    if audio.ndim == 2:
        audio = _mono_downmix(audio)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 0.99:
        audio = (audio * (0.99 / peak)).astype(np.float32)

    out_buf = io.BytesIO()
    sf.write(out_buf, audio, vocal_sr, format="WAV", subtype="PCM_16")
    return Response(content=out_buf.getvalue(), media_type="audio/wav",
                    headers={"X-Separation-Channels": "1",
                             "X-Sample-Rate": str(vocal_sr)})

def _probe_channels(path: str) -> int:
    try:
        import soundfile as _sf
        return int(_sf.info(path).channels)
    except Exception:
        pass
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
             "stream=channels", "-of", "csv=p=0", path],
            capture_output=True, check=True, timeout=20,
        ).stdout.decode(errors="replace").strip().splitlines()[0].split(",")[0]
        return int(float(out))
    except Exception:
        return 1

def _decode_audio_via_ffmpeg(raw_audio_bytes: bytes, target_sr: int) -> np.ndarray:
    with tempfile.NamedTemporaryFile(suffix=".input", delete=False) as tmp_in:
        tmp_in.write(raw_audio_bytes)
        tmp_in_path = tmp_in.name
    try:
        channels = _probe_channels(tmp_in_path)
        ac = "1" if channels == 1 else "2"
        proc = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", tmp_in_path,
             "-f", "f32le", "-ac", ac, "-ar", str(target_sr), "-"],
            capture_output=True, check=True,
        )
        interleaved = np.frombuffer(proc.stdout, dtype=np.float32)
        if ac == "2" and interleaved.size >= 2:
            frames = interleaved.size // 2
            stereo = interleaved[:frames * 2].reshape(-1, 2)
            return np.ascontiguousarray(stereo.mean(axis=1), dtype=np.float32)
        return interleaved.copy()
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"ffmpeg failed to decode audio: {e.stderr.decode(errors='replace')[:300]}")
    finally:
        try:
            os.unlink(tmp_in_path)
        except OSError:
            pass

def _analyze_pitch_offline(raw_audio_bytes: bytes, pitch_method: str) -> dict:
    from config.config_loader import get_config
    from core.preprocessor import Preprocessor
    from analysis.pitch_detector import PitchDetector

    cfg = get_config()
    sample_rate = cfg["audio"]["sample_rate"]
    frame_size = cfg["audio"]["frame_size"]
    frame_time_s = frame_size / sample_rate

    audio = _decode_audio_via_ffmpeg(raw_audio_bytes, sample_rate)
    audio = np.ascontiguousarray(audio, dtype=np.float32)

    preproc = Preprocessor()
    requested_method = str(pitch_method or "yin").strip().lower()
    gate_pitch, melody_pitch = _pitch_pair(requested_method)

    n_frames = len(audio) // frame_size
    hz_timeline: list = []
    conf_timeline: list = []

    for i in range(n_frames):
        frame = audio[i * frame_size:(i + 1) * frame_size]
        clean, is_voiced = preproc.process(frame)

        hz = None
        conf = 0.0
        if is_voiced:
            gate_hz, gate_conf = gate_pitch.detect(clean)
            if melody_pitch is gate_pitch:
                hz, conf = gate_hz, gate_conf
            else:
                hz, conf = melody_pitch.detect(frame)
                if not hz and gate_hz is not None:
                    hz, conf = gate_hz, gate_conf
        else:
            gate_pitch.reset()
            if melody_pitch is not gate_pitch:
                melody_pitch.reset()

        hz_timeline.append(round(hz, 2) if hz else None)
        conf_timeline.append(round(float(conf), 3) if hz else None)

    try:
        window_s = min(2.0, max(0.5, len(audio) / sample_rate))
        perc_spans = _detect_percussive_spans(audio, sample_rate, window_s=window_s, min_duration_s=0.6)
    except Exception as e:
        print(f"[pitch analyze] percussive detection skipped: {e}")
        perc_spans = []

    return {
        "frame_time_s": frame_time_s,
        "hz": hz_timeline,
        "confidence": conf_timeline,
        "percussive_spans": [{"start": s, "end": e} for s, e in perc_spans],
    }

def _detect_vocal_pitch_spans(raw_audio_bytes: bytes, min_duration_s: float = 0.3,
                               max_gap_s: float = 0.5) -> list:
    import librosa

    sample_rate = 16000
    audio = _decode_audio_via_ffmpeg(raw_audio_bytes, sample_rate)
    audio = np.ascontiguousarray(audio, dtype=np.float32)

    hop_length = 512
    frame_time_s = hop_length / sample_rate
    _f0, voiced_flags, _voiced_prob = librosa.pyin(
        audio, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C6"),
        sr=sample_rate, hop_length=hop_length)

    spans = []
    cur_start = None
    last_voiced_end = 0.0
    for i, voiced in enumerate(voiced_flags):
        t = i * frame_time_s
        if voiced:
            if cur_start is None:
                cur_start = t
            last_voiced_end = t + frame_time_s
        elif cur_start is not None and (t - last_voiced_end) > max_gap_s:
            spans.append((cur_start, last_voiced_end))
            cur_start = None
    if cur_start is not None:
        spans.append((cur_start, last_voiced_end))

    return [(round(s, 2), round(e, 2)) for s, e in spans if e - s >= min_duration_s]

@app.post("/api/pitch/analyze-track")
async def analyze_pitch_track(
    file: UploadFile = File(...),
    pitch_method: str = Form("rmvpe"),
):
    try:
        raw = await file.read()
        result = await asyncio.to_thread(_analyze_pitch_offline, raw, pitch_method)
        return result
    except Exception as e:
        print(f"[pitch analyze error] {e}")
        return JSONResponse({"error": f"Pitch analysis failed: {e}"}, status_code=500)

WHISPER_LOGPROB_THRESHOLD = -1.0
WHISPER_COMPRESSION_RATIO_THRESHOLD = 2.4
WHISPER_NO_SPEECH_THRESHOLD = 0.6

WHISPER_VOCABLE_PROMPT = ("wha-he-oh, hoo-wee-ya, na-ha-way, hey-ya-hoo, la-way-na, "
                           "ah-hey-ya, way-hoo-la, ya-na-hey")

def _whisper_transcribe_raw_segments(tmp_path: str, language, model, backend,
                                      use_vad: bool = True,
                                      no_speech_threshold: "float | None" = WHISPER_NO_SPEECH_THRESHOLD,
                                      beam_size: int = 5, best_of: int = 5,
                                      temperature: tuple = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
                                      initial_prompt: "str | None" = None) -> list:
    if backend == "faster":
        def _run(lang, want_words, vad):
            kwargs = dict(
                language=lang, beam_size=beam_size, best_of=best_of, word_timestamps=want_words,
                condition_on_previous_text=False,
                temperature=temperature,
                compression_ratio_threshold=WHISPER_COMPRESSION_RATIO_THRESHOLD,
                log_prob_threshold=WHISPER_LOGPROB_THRESHOLD,
                no_speech_threshold=no_speech_threshold,
                initial_prompt=initial_prompt,
            )
            if vad:
                kwargs["vad_filter"] = True
                kwargs["vad_parameters"] = dict(min_silence_duration_ms=400)
            else:
                kwargs["vad_filter"] = False
            segments_iter, _info = model.transcribe(tmp_path, **kwargs)
            return list(segments_iter)

        try:
            segments = _run(language, True, use_vad)
        except Exception as e:
            if language is None:
                print(f"[transcribe] auto-detect decode failed ({e}); retrying with language='en'")
                language = "en"
            try:
                segments = _run(language, True, use_vad)
            except Exception as e2:
                print(f"[transcribe] word-timestamp alignment failed ({e2}); retrying without word timestamps")
                segments = _run(language, False, use_vad)
        return [
            {"start": s.start, "end": s.end, "text": s.text.strip(),
             "avg_logprob": s.avg_logprob, "no_speech_prob": s.no_speech_prob,
             "compression_ratio": s.compression_ratio,
             "words": [{"word": w.word.strip(), "start": w.start, "end": w.end} for w in (s.words or [])]}
            for s in segments
        ]

    if backend == "openai":
        def _run(lang, want_words):
            return model.transcribe(
                tmp_path, language=lang, fp16=False, word_timestamps=want_words,
                condition_on_previous_text=False,
                temperature=temperature,
                compression_ratio_threshold=WHISPER_COMPRESSION_RATIO_THRESHOLD,
                logprob_threshold=WHISPER_LOGPROB_THRESHOLD,
                no_speech_threshold=no_speech_threshold,
                beam_size=beam_size, best_of=best_of,
                initial_prompt=initial_prompt,
            )

        try:
            result = _run(language, True)
        except Exception as e:
            if language is None:
                print(f"[transcribe] auto-detect decode failed ({e}); retrying with language='en'")
                language = "en"
            try:
                result = _run(language, True)
            except Exception as e2:
                print(f"[transcribe] word-timestamp alignment failed ({e2}); retrying without word timestamps")
                result = _run(language, False)
        return [
            {"start": s["start"], "end": s["end"], "text": s["text"].strip(),
             "avg_logprob": s.get("avg_logprob", 0), "no_speech_prob": s.get("no_speech_prob", 0),
             "compression_ratio": s.get("compression_ratio", 0),
             "words": [{"word": w["word"].strip(), "start": w["start"], "end": w["end"]}
                       for w in s.get("words", [])]}
            for s in result.get("segments", [])
        ]

    return []

_WHISPER_META_TAG_RE = re.compile(r"[\[\(][^\]\)]{0,40}[\]\)]|[\u266a\u266b\u2669-\u266c]")
_HYPHEN_TOKEN = r"[A-Za-z]+(?:-[A-Za-z]+)*"
_REPEAT_RUN_RE = re.compile(
    rf"\b({_HYPHEN_TOKEN}(?:\s+{_HYPHEN_TOKEN}){{0,3}})\b(?:[\s,]+\1\b){{2,}}", re.IGNORECASE)

def _anglicize_cleanup(text: str, max_repeats: int = 3) -> str:
    if not text:
        return ""
    cleaned = _WHISPER_META_TAG_RE.sub(" ", text)

    def _collapse(m: "re.Match") -> str:
        phrase = m.group(1)
        return ", ".join([phrase] * max_repeats)

    prev = None
    while prev != cleaned:
        prev = cleaned
        cleaned = _REPEAT_RUN_RE.sub(_collapse, cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .,-\u2026")
    return cleaned

def _merge_nearby_gaps(gaps: list, merge_gap_s: float = 2.5, max_chunk_s: float = 8.0) -> list:
    if not gaps:
        return []
    ordered = sorted(gaps, key=lambda g: g["start"])
    merged = [dict(ordered[0])]
    for g in ordered[1:]:
        candidate_end = max(merged[-1]["end"], g["end"])
        fits_gap = g["start"] - merged[-1]["end"] <= merge_gap_s
        fits_cap = candidate_end - merged[-1]["start"] <= max_chunk_s
        if fits_gap and fits_cap:
            merged[-1]["end"] = candidate_end
        else:
            merged.append(dict(g))

    split = []
    for m in merged:
        span_s = m["end"] - m["start"]
        if span_s <= max_chunk_s:
            split.append(m)
            continue
        pieces = int(np.ceil(span_s / max_chunk_s))
        step = span_s / pieces
        for k in range(pieces):
            split.append({"start": round(m["start"] + k * step, 2),
                          "end": round(m["start"] + (k + 1) * step, 2)})
    return split

def _extract_audio_clip_to_tempfile(raw_audio_bytes: bytes, start_s: float, end_s: float,
                                     pad_s: float = 0.15) -> str:
    with tempfile.NamedTemporaryFile(suffix=".input", delete=False) as tmp_in:
        tmp_in.write(raw_audio_bytes)
        tmp_in_path = tmp_in.name
    out_fd, out_path = tempfile.mkstemp(suffix=".wav")
    os.close(out_fd)
    try:
        clip_start = max(0.0, start_s - pad_s)
        duration = max(0.05, (end_s + pad_s) - clip_start)
        try:
            channels = sf.info(tmp_in_path).channels
        except Exception:
            channels = 1
        downmix = (["-af", "pan=mono|c0=0.5*c0+0.5*c1"] if channels == 2 else ["-ac", "1"])
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", tmp_in_path, "-ss", f"{clip_start:.3f}",
             "-t", f"{duration:.3f}", *downmix, "-ar", "16000", out_path],
            capture_output=True, check=True,
        )
        return out_path
    except subprocess.CalledProcessError as e:
        try:
            os.unlink(out_path)
        except OSError:
            pass
        raise RuntimeError(f"ffmpeg clip extraction failed: {e.stderr.decode(errors='replace')[:300]}")
    finally:
        try:
            os.unlink(tmp_in_path)
        except OSError:
            pass

def _force_transcribe_clip(raw_audio_bytes: bytes, start_s: float, end_s: float,
                            language, model, backend) -> str:
    clip_path = _extract_audio_clip_to_tempfile(raw_audio_bytes, start_s, end_s)
    _t0 = time.perf_counter()
    try:
        raw_segs = _whisper_transcribe_raw_segments(
            clip_path, language, model, backend, use_vad=False, no_speech_threshold=None,
            initial_prompt=WHISPER_VOCABLE_PROMPT)
    finally:
        try:
            os.unlink(clip_path)
        except OSError:
            pass
    print(f"[transcribe] timing: forced clip {start_s:.1f}-{end_s:.1f}s took "
          f"{time.perf_counter() - _t0:.1f}s wall-clock")
    joined = " ".join(s["text"] for s in raw_segs if s["text"]).strip()
    return _anglicize_cleanup(joined, max_repeats=2)

_WHISPER_MEDIUM_CAPTIONS = frozenset({
    "musica", "music", "musique", "musik", "muzyka", "melodia", "melody",
    "tune", "instrumental", "instrumental music", "instrumental version",
    "cancion", "cancion instrumental", "song", "songs",
    "sous titres realises par", "sous titres realises", "sous titres",
    "subtitles by", "subtitles", "subtitled by",
    "amara org", "www amara org", "youtube", "youtube com", "www youtube com",
    "thanks for watching", "thank you for watching",
    "please subscribe", "like and subscribe", "subscribe",
    "subscribe to my channel",
})

_WHISPER_SOUND_CAPTIONS = frozenset({
    "thank you", "thanks", "thank you very much",
    "merci", "merci beaucoup", "gracias", "muchas gracias", "danke", "dankeschon",
    "bye", "bye bye", "okay", "ok", "applause", "laughter", "silence",
})

_WHISPER_CREDIT_MARKERS = (
    "titrage", "sous titres", "sous titre",
    "subtitles", "subtitled", "subtitle by",
    "amara org", "www amara", "youtube com", "www youtube",
)

_WHISPER_CAPTION_GLUE = frozenset({
    "the", "a", "an", "and", "or", "for", "to", "of", "in", "with", "this",
    "that", "is", "it", "so", "now", "very", "much", "here", "there",
    "you", "your", "my", "thank", "thanks", "please", "like", "watch",
    "watching", "subscribe", "www", "com", "org", "sous", "titres", "titre",
    "realise", "realises", "realises", "par", "by", "subtitled",
})

_WHISPER_MUSIC_ARTIFACTS = _WHISPER_MEDIUM_CAPTIONS | _WHISPER_SOUND_CAPTIONS


def _is_whisper_music_artifact(text: str, *, confident: bool = False) -> bool:
    import unicodedata
    raw = (text or "").strip()
    if not raw:
        return False
    if not any(ch.isalnum() for ch in raw):
        return True
    folded = unicodedata.normalize("NFKD", raw.lower())
    folded = "".join(ch for ch in folded if not unicodedata.combining(ch))
    folded = "".join(ch if (ch.isalnum() or ch.isspace()) else " " for ch in folded)
    cleaned = " ".join(folded.split())
    if not cleaned:
        return False
    if cleaned in _WHISPER_MEDIUM_CAPTIONS:
        return True
    if cleaned in _WHISPER_SOUND_CAPTIONS:
        return not confident
    if any(marker in cleaned for marker in _WHISPER_CREDIT_MARKERS):
        return True
    words = cleaned.split()
    if len(words) > 8:
        return False
    deduped: list[str] = []
    for w in words:
        if deduped and deduped[-1] == w:
            continue
        deduped.append(w)
    joined = " ".join(deduped)
    if joined in _WHISPER_MEDIUM_CAPTIONS:
        return True
    if joined in _WHISPER_SOUND_CAPTIONS:
        return not confident
    if confident:
        return False
    has_caption = False
    for w in words:
        if w in _WHISPER_MEDIUM_CAPTIONS or w in _WHISPER_SOUND_CAPTIONS:
            has_caption = True
        elif w not in _WHISPER_CAPTION_GLUE:
            return False
    return has_caption

def _uniform_vocal_word(label: str) -> "str | None":
    words = re.sub(r"[^\w'\u2019-]+", " ", (label or "").lower()).split()
    if not words:
        return None
    return words[0] if all(w == words[0] for w in words) else None

def _collapse_repeated_vocal_rows(annotated: list, max_merged_s: float = 6.0,
                                   max_gap_s: float = 0.6) -> list:
    out: list = []
    for seg in annotated:
        prev = out[-1] if out else None
        word = _uniform_vocal_word(seg.get("label", ""))
        same_word = (prev is not None
                     and word is not None
                     and word == _uniform_vocal_word(prev.get("label", ""))
                     and prev.get("type") == seg.get("type")
                     and prev.get("type") in ("vocal", "speech"))
        if (same_word
                and seg["start"] - prev["end"] <= max_gap_s
                and seg["end"] - prev["start"] <= max_merged_s):
            prev["label"] = _anglicize_cleanup(prev["label"] + " " + seg["label"], max_repeats=2)
            prev["end"] = max(prev["end"], seg["end"])
            prev["confident"] = bool(prev.get("confident")) and bool(seg.get("confident"))
            prev.pop("words", None)
        else:
            out.append(seg)
    return out

def _classify_segments(raw_segments: list) -> list:
    annotated = []
    for s in raw_segments:
        passes_strict_check = (
            s["no_speech_prob"] <= WHISPER_NO_SPEECH_THRESHOLD
            and s["avg_logprob"] >= WHISPER_LOGPROB_THRESHOLD
            and s["compression_ratio"] <= WHISPER_COMPRESSION_RATIO_THRESHOLD
            and s["text"]
        )
        if passes_strict_check and not any(ch.isalnum() for ch in s["text"]):
            print(f"[transcribe] a music-symbol segment ({s['text']!r}) passed the strict "
                  f"checks at {s['start']:.1f}-{s['end']:.1f}s; treating it as the "
                  f"non-linguistic material it is.")
            passes_strict_check = False
        if passes_strict_check and _is_whisper_music_artifact(s["text"], confident=True):
            print(f"[transcribe] dropped Whisper's own caption {s['text']!r} at "
                  f"{s['start']:.1f}-{s['end']:.1f}s even though it passed the strict "
                  f"checks; the gap gets the instrument label instead.")
            passes_strict_check = False
        if passes_strict_check:
            seg = {
                "start": round(s["start"], 2), "end": round(s["end"], 2),
                "label": s["text"], "confident": True, "type": "speech",
            }
            if s.get("words"):
                seg["words"] = [{"word": w["word"], "start": round(w["start"], 2), "end": round(w["end"], 2)}
                                 for w in s["words"] if w["word"]]
            annotated.append(seg)
            continue

        anglicized = _anglicize_cleanup(s["text"]) if s["no_speech_prob"] < 0.92 else ""
        if anglicized and _is_whisper_music_artifact(anglicized):
            print(f"[transcribe] dropped Whisper's non-speech artifact "
                  f"{anglicized!r} at {s['start']:.1f}-{s['end']:.1f}s; the gap "
                  f"gets the instrument label instead.")
            anglicized = ""
        if anglicized:
            annotated.append({
                "start": round(s["start"], 2), "end": round(s["end"], 2),
                "label": anglicized, "confident": False, "type": "vocal",
            })
    return annotated

_PANNS_INSTRUMENT_LABELS = {
    "Drum": "drums playing", "Drum kit": "drums playing", "Bass drum": "drums playing",
    "Snare drum": "drums playing", "Hi-hat": "drums playing", "Cymbal": "drums playing",
    "Tambourine": "tambourine playing", "Rattle (instrument)": "rattle playing",
    "Maraca": "shaker playing", "Wood block": "wood block playing",
    "Marimba, xylophone": "mallet percussion playing",
    "Glockenspiel": "bells playing", "Chime": "bells playing", "Bell": "bells playing",
    "Double bass": "double bass playing", "Bass guitar": "bass guitar playing",
    "Violin, fiddle": "violin playing", "Viola": "viola playing", "Cello": "cello playing",
    "Harp": "harp playing", "Banjo": "banjo playing", "Mandolin": "mandolin playing",
    "Ukulele": "ukulele playing", "Sitar": "sitar playing",
    "Steel guitar, slide guitar": "slide guitar playing",
    "Guitar": "guitar playing", "Electric guitar": "electric guitar playing",
    "Piano": "piano playing", "Electric piano": "electric piano playing",
    "Organ": "organ playing", "Harpsichord": "harpsichord playing",
    "Flute": "flute playing", "Clarinet": "clarinet playing", "Oboe": "oboe playing",
    "Bassoon": "bassoon playing", "Saxophone": "saxophone playing",
    "Trumpet": "trumpet playing", "Trombone": "trombone playing",
    "French horn": "french horn playing", "Brass instrument": "brass playing",
    "Accordion": "accordion playing", "Bagpipes": "bagpipes playing",
    "Didgeridoo": "didgeridoo playing", "Shofar": "shofar playing",
}

_PANNS_VOICE_LABELS = {
    "Singing": "singing",
    "Vocal music": "singing",
    "A capella": "a cappella singing",
    "Choir": "choir singing",
    "Male singing": "a man singing",
    "Female singing": "a woman singing",
    "Child singing": "a child singing",
    "Chant": "chanting",
    "Humming": "humming",
    "Yodeling": "yodeling",
}

_PANNS_LABELS = {**_PANNS_INSTRUMENT_LABELS, **_PANNS_VOICE_LABELS}

PANNS_MIN_SCORE = 0.15

PANNS_SPAN_COVERAGE_MIN = 0.5

panns_model = None
panns_labels = None
try:
    if VOICE_ONLY:
        raise ImportError("voice-only startup")
    from panns_inference import AudioTagging, labels as _panns_labels_list
    panns_model = AudioTagging(checkpoint_path=None, device="cpu")
    panns_labels = _panns_labels_list
    print("PANNs audio-tagging model loaded (per-instrument detection enabled).")
except Exception as e:
    if not VOICE_ONLY:
        print(f"PANNs not available ({e}), instrument spans will use the generic rhythm-only "
              f"fallback ('<instruments playing>' instead of a named instrument). Run "
              f"'pip install panns-inference torchlibrosa' and restart the server to enable real "
              f"per-instrument labels (violin, flute, drum, guitar, ...).")
    panns_model, panns_labels = None, None

def _name_instrument_span(audio: np.ndarray, sr: int, start_s: float, end_s: float) -> str:
    try:
        import librosa
        seg = np.asarray(audio, dtype=np.float32)[int(start_s * sr):int(end_s * sr)]
        if seg.size < int(0.2 * sr):
            return "instruments playing"
        harmonic, percussive = librosa.effects.hpss(seg)
        h_e = float(np.sum(harmonic.astype(np.float64) ** 2))
        p_e = float(np.sum(percussive.astype(np.float64) ** 2))
        if h_e + p_e <= 0:
            return "instruments playing"
        if p_e > 1.6 * h_e:
            return "percussion playing"
        spec = np.abs(np.fft.rfft(harmonic.astype(np.float64))) ** 2
        freqs = np.fft.rfftfreq(len(harmonic), d=1.0 / sr)
        total = float(spec.sum())
        if total <= 0:
            return "instruments playing"
        low = float(spec[freqs <= 250.0].sum()) / total
        if low >= 0.6:
            return "bass playing"
        return "instruments playing"
    except Exception as e:
        print(f"[transcribe] could not name the span at {start_s:.1f}-{end_s:.1f}s ({e}); "
              f"using the generic label.")
        return "instruments playing"

def _detect_instrument_spans(raw_bytes: bytes, min_duration_s: float) -> list:
    model, labels = panns_model, panns_labels

    if model is None:
        fallback_sr = 22050
        fb_audio = _decode_audio_via_ffmpeg(raw_bytes, fallback_sr)
        duration = len(fb_audio) / fallback_sr
        window_s = min(2.0, max(0.5, duration))
        spans = _detect_percussive_spans(fb_audio, fallback_sr, window_s=window_s, min_duration_s=min_duration_s)
        return [{"start": s, "end": e,
                 "label": f"<{_name_instrument_span(fb_audio, fallback_sr, s, e)}>",
                 "confident": False, "type": "instrumental"} for s, e in spans]

    panns_sr = 32000
    audio = _decode_audio_via_ffmpeg(raw_bytes, panns_sr)
    duration = len(audio) / panns_sr

    win_samples = int(2.0 * panns_sr)
    hop_samples = int(1.0 * panns_sr)
    raw_spans = []
    i = 0
    while i < len(audio):
        chunk = audio[i:i + win_samples]
        if len(chunk) < panns_sr * 0.5:
            break
        clipwise_output, _ = model.inference(chunk[None, :])
        top_idx = np.argsort(clipwise_output[0])[::-1][:5]
        for idx in top_idx:
            label = labels[idx]
            score = float(clipwise_output[0][idx])
            if score < PANNS_MIN_SCORE:
                break
            name = _PANNS_LABELS.get(label)
            if not name:
                continue
            start_t = i / panns_sr
            end_t = min((i + win_samples) / panns_sr, duration)
            raw_spans.append({"start": round(start_t, 2), "end": round(end_t, 2),
                              "label": f"<{name}>",
                              "confident": False, "type": "instrumental"})
            break
        i += hop_samples

    raw_spans.sort(key=lambda s: (s["label"], s["start"]))
    merged = []
    for s in raw_spans:
        if merged and merged[-1]["label"] == s["label"] and s["start"] <= merged[-1]["end"] + 0.5:
            merged[-1]["end"] = max(merged[-1]["end"], s["end"])
        else:
            merged.append(dict(s))
    return [s for s in merged if s["end"] - s["start"] >= min_duration_s]

def _what_is_sounding(start_s: float, end_s: float, instrument_spans: list) -> tuple:
    length = max(1e-6, end_s - start_s)
    overlap: dict = {}
    for span in instrument_spans or []:
        shared = min(end_s, span["end"]) - max(start_s, span["start"])
        if shared <= 0:
            continue
        overlap[span["label"]] = overlap.get(span["label"], 0.0) + shared
    if overlap:
        label, covered = max(overlap.items(), key=lambda kv: kv[1])
        if covered / length >= PANNS_SPAN_COVERAGE_MIN:
            return label, "instrumental"
    return "<wordless vocals>", "vocal"

def _subtract_intervals(span: dict, occupied: list) -> list:
    pieces = [(span["start"], span["end"])]
    for occ_start, occ_end in occupied:
        next_pieces = []
        for s, e in pieces:
            if occ_end <= s or occ_start >= e:
                next_pieces.append((s, e))
                continue
            if occ_start > s:
                next_pieces.append((s, occ_start))
            if occ_end < e:
                next_pieces.append((occ_end, e))
        pieces = next_pieces
    return [{**span, "start": round(s, 2), "end": round(e, 2)} for s, e in pieces]

def _add_percussive_segments(annotated: list, raw_bytes: bytes, min_duration_s: float,
                              instrument_spans: "list | None" = None) -> list:
    occupied = sorted((seg["start"], seg["end"]) for seg in annotated)
    if instrument_spans is None:
        try:
            instrument_spans = _detect_instrument_spans(raw_bytes, min_duration_s)
        except Exception as e:
            print(f"[transcribe] instrument detection skipped: {e}")
            instrument_spans = []

    for span in sorted(instrument_spans, key=lambda s: (s["start"], -s["end"])):
        for piece in _subtract_intervals(span, occupied):
            if piece["end"] - piece["start"] >= min_duration_s:
                annotated.append(piece)
                occupied.append((piece["start"], piece["end"]))
        occupied.sort()

    annotated.sort(key=lambda seg: seg["start"])

    merged = []
    for seg in annotated:
        if (merged and merged[-1].get("type") == "instrumental" == seg.get("type")
                and merged[-1]["label"] == seg["label"] and seg["start"] - merged[-1]["end"] <= 0.5):
            merged[-1]["end"] = seg["end"]
        else:
            merged.append(seg)
    return merged

_CREE_LANGUAGE_TAGS = {"cr", "crk", "cree", "nehiyawewin", "nêhiyawêwin", "nēhiyawēwin"}


def _is_cree_language(language: str | None) -> bool:
    return (language or "").strip().lower() in _CREE_LANGUAGE_TAGS

def _cree_transcription(raw: bytes) -> dict:
    transcriber = _get_cree_transcriber()
    if transcriber is None:
        raise RuntimeError(f"Cree transcriber not available: {cree_transcriber_error}")
    audio = _decode_upload_to_16k(raw)
    if audio.size == 0:
        raise ValueError("could not decode the audio")
    return transcriber.transcribe(audio, 16000).to_dict()

def _cree_rows(payload: dict) -> list[dict]:
    rows: list[dict] = []
    for seg in payload.get("segments", []):
        sro = (seg.get("sro") or "").strip()
        if not sro:
            continue
        rows.append({
            "start": seg.get("start", 0.0),
            "end": seg.get("end", 0.0),
            "label": sro,
            "confident": bool(seg.get("confident")),
            "type": "vocal",
            "kind": seg.get("kind", "cree"),
            "confidence": seg.get("confidence", 0.0),
            "syllabics": seg.get("syllabics", ""),
            "anglicized": seg.get("anglicized", ""),
        })
    return rows

def _transcribe_audio_blob(raw: bytes, language: str = "en") -> dict:
    with tempfile.NamedTemporaryFile(suffix=".webm", delete=False) as tmp:
        tmp.write(raw)
        tmp_path = tmp.name
    try:
        if os.path.getsize(tmp_path) < 512:
            return {"text": "", "bytes_received": len(raw), "segment_count": 0, "no_speech_probs": [],
                    "segments": [], "has_lexical_speech": False}

        raw_segments = _whisper_transcribe_raw_segments(
            tmp_path, language, whisper_model_mic, whisper_backend_mic, use_vad=True)
        annotated = _classify_segments(raw_segments)
        annotated = _add_percussive_segments(annotated, raw, min_duration_s=0.6)

        confident_text = " ".join(s["label"] for s in annotated if s["confident"] and s["label"])
        no_speech_probs = [round(s["no_speech_prob"], 3) for s in raw_segments]
        return {
            "text": confident_text,
            "bytes_received": len(raw),
            "segment_count": len(raw_segments),
            "no_speech_probs": no_speech_probs,
            "segments": annotated,
            "has_lexical_speech": bool(confident_text.strip()),
        }
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass

def _span_is_sung(audio: np.ndarray, sr: int, start_s: float, end_s: float,
                  min_voiced_ratio: float = 0.4) -> bool:
    import librosa
    seg = np.asarray(audio, dtype=np.float32)[int(start_s * sr):int(end_s * sr)]
    if seg.size < int(0.25 * sr):
        return False
    try:
        _f0, voiced, _prob = librosa.pyin(seg, fmin=65.0, fmax=1200.0, sr=sr,
                                          frame_length=2048, hop_length=512)
    except Exception:
        return False
    if voiced is None or not np.any(voiced):
        return False
    return float(np.mean(np.asarray(voiced, dtype=bool))) >= min_voiced_ratio

def _detect_percussive_spans(audio: np.ndarray, sr: int, window_s: float = 2.0,
                              density_threshold: float = 1.5, min_duration_s: float = 2.0) -> list:
    import librosa
    onset_env = librosa.onset.onset_strength(y=audio, sr=sr)
    times = librosa.times_like(onset_env, sr=sr)
    peak_idx = librosa.util.peak_pick(onset_env, pre_max=3, post_max=3, pre_avg=3, post_avg=5, delta=0.3, wait=5)
    peak_times = times[peak_idx]

    if not len(peak_times) or not len(times):
        return []

    duration = float(times[-1])
    candidates = []
    cur_start = None
    t = 0.0
    while t < duration:
        count = np.sum((peak_times >= t) & (peak_times < t + window_s))
        density = count / window_s
        is_pulsing = density >= density_threshold
        if is_pulsing and cur_start is None:
            cur_start = t
        elif not is_pulsing and cur_start is not None:
            if t - cur_start >= min_duration_s:
                candidates.append((round(cur_start, 2), round(t, 2)))
            cur_start = None
        t += window_s
    if cur_start is not None and duration - cur_start >= min_duration_s:
        candidates.append((round(cur_start, 2), round(duration, 2)))

    spans = []
    for start_s, end_s in candidates:
        if _span_is_sung(audio, sr, start_s, end_s):
            continue
        spans.append((start_s, end_s))
    return spans

def _transcription_vocal(raw: bytes, timeout_s: float = 600.0):
    key = _backing_bed_key(raw)
    started = _start_backing_bed_separation(raw, key)
    deadline = time.monotonic() + timeout_s
    while True:
        with _BACKING_BED_LOCK:
            entry = _BACKING_BED_CACHE.get(key)
        if entry is not None:
            if entry.get("status") == "ready" and entry.get("vocal") is not None:
                return (np.asarray(entry["vocal"], dtype=np.float32),
                        int(entry.get("sample_rate") or 0))
            if entry.get("status") == "failed":
                return None
        elif not started:
            return None
        if time.monotonic() >= deadline:
            print(f"[transcribe] no isolated vocal after {timeout_s:.0f}s; transcribing the mix.")
            return None
        time.sleep(0.25)

def _transcribe_track_annotated(raw: bytes, language: str = "en") -> dict:
    _t_start = time.perf_counter()
    with tempfile.NamedTemporaryFile(suffix=".input", delete=False) as tmp:
        tmp.write(raw)
        tmp_path = tmp.name
    transcription_path = tmp_path
    transcription_bytes = raw
    vocal_path = None
    try:
        try:
            isolated = _transcription_vocal(raw)
        except Exception as e:
            print(f"[transcribe] vocal isolation failed ({e}); transcribing the uploaded mix.")
            isolated = None
        if isolated is not None:
            vocal, vocal_sr = isolated
            if vocal_sr <= 0:
                vocal_sr = 44100
            with tempfile.NamedTemporaryFile(suffix=".vocal.wav", delete=False) as vtmp:
                vocal_path = vtmp.name
            try:
                import soundfile as _sf
                _sf.write(vocal_path, vocal, vocal_sr, subtype="PCM_16")
                with open(vocal_path, "rb") as fh:
                    transcription_bytes = fh.read()
                transcription_path = vocal_path
                print(f"[transcribe] transcribing the isolated lead vocal "
                      f"({len(vocal) / float(vocal_sr):.1f}s) instead of the mix.")
            except Exception as e:
                print(f"[transcribe] could not use the isolated vocal ({e}); transcribing the mix.")
        else:
            print("[transcribe] no isolated vocal; transcribing the uploaded mix.")
        _t_stage = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            future_pass1 = pool.submit(
                _whisper_transcribe_raw_segments, transcription_path, language,
                whisper_model_track, whisper_backend_track, use_vad=False)
            future_pitch = pool.submit(_detect_vocal_pitch_spans, transcription_bytes)
            future_instruments = pool.submit(_detect_instrument_spans, raw, 2.0)

            raw_segments = future_pass1.result()
            _t_whisper_pass1 = time.perf_counter() - _t_stage
            try:
                pitch_spans = future_pitch.result()
            except Exception as e:
                print(f"[transcribe] pitch-based vocal detection skipped: {e}")
                pitch_spans = []
            _t_pitch = time.perf_counter() - _t_stage
            try:
                instrument_spans = future_instruments.result()
            except Exception as e:
                print(f"[transcribe] instrument detection skipped: {e}")
                instrument_spans = []
            _t_instruments = time.perf_counter() - _t_stage
        print(f"[transcribe] timing: STAGE 1/3 (whisper main pass + pitch scan + instrument "
              f"scan, overlapped) done in {time.perf_counter() - _t_stage:.1f}s, NOT the "
              f"total, forced-decode chunks and final assembly still to come "
              f"(whisper pass1 alone would be ~{_t_whisper_pass1:.1f}s, pitch scan "
              f"~{_t_pitch:.1f}s, instrument scan ~{_t_instruments:.1f}s, these three "
              f"overlapped, so the stage total above is roughly the largest of them, not "
              f"the sum)")

        annotated = _classify_segments(raw_segments)

        occupied = sorted((seg["start"], seg["end"]) for seg in annotated)
        uncovered_gaps = [
            gap for p_start, p_end in pitch_spans
            for gap in _subtract_intervals({"start": p_start, "end": p_end}, occupied)
            if gap["end"] - gap["start"] >= 0.3
        ]

        merged_chunks = _merge_nearby_gaps(uncovered_gaps, merge_gap_s=2.5)
        _t_forced = time.perf_counter()
        if merged_chunks:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(merged_chunks))) as pool:
                chunk_futures = [
                    pool.submit(_force_transcribe_clip, transcription_bytes, chunk["start"], chunk["end"],
                                language, whisper_model_track, whisper_backend_track)
                    for chunk in merged_chunks
                ]
                for chunk, future in zip(merged_chunks, chunk_futures):
                    text = future.result()
                    label = text.strip() if text else ""
                    row_type = "vocal"
                    onset_reason = ""
                    if not label or _is_whisper_music_artifact(label):
                        if label:
                            onset_reason = f"Whisper's own caption {label!r}"
                        else:
                            onset_reason = "an empty decode"
                        label, row_type = _what_is_sounding(chunk["start"], chunk["end"],
                                                            instrument_spans)
                        print(f"[transcribe] forced decode of {chunk['start']:.1f}-"
                              f"{chunk['end']:.1f}s produced {onset_reason}; naming the "
                              f"stretch {label!r} instead.")
                    annotated.append({
                        "start": chunk["start"], "end": chunk["end"],
                        "label": label,
                        "confident": False, "type": row_type,
                    })
            annotated.sort(key=lambda seg: seg["start"])
        annotated = _collapse_repeated_vocal_rows(annotated)
        print(f"[transcribe] timing: STAGE 2/3 ({len(merged_chunks)} forced-decode chunk(s)) "
              f"took {time.perf_counter() - _t_forced:.1f}s, NOT the total, instrument "
              f"gap-fill and final assembly still to come")

        annotated = _add_percussive_segments(annotated, raw, min_duration_s=2.0,
                                              instrument_spans=instrument_spans)

        print(f"[transcribe] timing: STAGE 3/3 DONE, TOTAL transcription time "
              f"{time.perf_counter() - _t_start:.1f}s (this is the real end-to-end number)")
        confident_text = " ".join(s["label"] for s in annotated if s["confident"] and s["label"])
        return {
            "segments": annotated,
            "text": confident_text,
            "has_lexical_speech": bool(confident_text.strip()),
        }
    finally:
        for _path in (tmp_path, vocal_path):
            if not _path:
                continue
            try:
                os.unlink(_path)
            except OSError:
                pass

@app.post("/api/transcribe")
async def transcribe(file: UploadFile = File(...), language: str = Form("en")):
    try:
        raw = await file.read()
        if not raw:
            return JSONResponse({"error": "No audio data received"}, status_code=400)
        if _is_cree_language(language):
            try:
                payload = await asyncio.to_thread(_cree_transcription, raw)
            except Exception as exc:  # noqa: BLE001
                return JSONResponse({"error": f"Cree transcription failed: {exc}"},
                                    status_code=503)
            rows = _cree_rows(payload)
            text = (payload.get("sro") or "").strip()
            return {
                "text": text,
                "sro": text,
                "syllabics": payload.get("syllabics", ""),
                "anglicized": payload.get("anglicized", ""),
                "language": "crk",
                "engine": "mms-1b-all-crk",
                "bytes_received": len(raw),
                "segment_count": len(rows),
                "no_speech_probs": [],
                "segments": rows,
                "has_lexical_speech": bool(text),
                "notes": payload.get("notes", []),
            }
        if whisper_model_mic is None:
            await asyncio.to_thread(_ensure_mic_whisper)
        if whisper_model_mic is None:
            return JSONResponse({"error": f"Whisper (mic model) not loaded: {whisper_load_error_mic}"}, status_code=503)
        whisper_language = "en"
        diag = await asyncio.to_thread(_transcribe_audio_blob, raw, whisper_language)
        if not diag["text"]:
            print(f"[transcribe] empty result, {diag['bytes_received']} bytes received, "
                  f"{diag['segment_count']} segments, no_speech_probs={diag['no_speech_probs']}")
        return diag
    except Exception as e:
        print(f"[transcribe error] {e}")
        return JSONResponse({"error": f"Transcription failed: {e}"}, status_code=500)

@app.post("/api/transcribe/annotated")
async def transcribe_annotated(file: UploadFile = File(...), language: str = Form("en")):
    try:
        raw = await file.read()
        if not raw:
            return JSONResponse({"error": "No audio data received"}, status_code=400)
        if _is_cree_language(language):
            try:
                payload = await asyncio.to_thread(_cree_transcription, raw)
            except Exception as exc:  # noqa: BLE001
                return JSONResponse({"error": f"Cree transcription failed: {exc}"},
                                    status_code=503)
            rows = _cree_rows(payload)
            text = (payload.get("sro") or "").strip()
            return {
                "segments": rows,
                "text": text,
                "sro": text,
                "syllabics": payload.get("syllabics", ""),
                "anglicized": payload.get("anglicized", ""),
                "language": "crk",
                "engine": "mms-1b-all-crk",
                "has_lexical_speech": bool(text),
                "notes": payload.get("notes", []),
            }
        if whisper_model_track is None:
            await asyncio.to_thread(_ensure_track_whisper)
        if whisper_model_track is None:
            return JSONResponse({"error": f"Whisper (track model) not loaded: {whisper_load_error_track}"}, status_code=503)
        result = await asyncio.to_thread(_transcribe_track_annotated, raw, language)
        return result
    except Exception as e:
        print(f"[transcribe annotated error] {e}")
        return JSONResponse({"error": f"Annotated transcription failed: {e}"}, status_code=500)

@app.get("/api/transcribe/health")
def transcribe_health():
    cree = cree_transcriber or _get_cree_transcriber()
    return {
        "mic_model": {"status": "ok" if whisper_model_mic else "not_loaded",
                       "backend": whisper_backend_mic, "error": whisper_load_error_mic},
        "track_model": {"status": "ok" if whisper_model_track else "not_loaded",
                         "backend": whisper_backend_track, "error": whisper_load_error_track},
        "cree_model": {"status": "ok" if cree is not None else "not_loaded",
                        "backend": "mms-1b-all-crk", "error": cree_transcriber_error},
    }

@app.post("/pipeline/start")
def pipeline_start(body: dict):
    global pipeline_running, pipeline_stop_event
    if not AUDIO_AVAILABLE:
        return JSONResponse({"ok": False, "error": "Local audio not available on this server. Use the browser mic."})
    if pipeline_running:
        return JSONResponse({"ok": False, "error": "already running"})
    input_device = body.get("input_device")
    if input_device is None:
        return JSONResponse({"ok": False, "error": "input_device required"})
    pipeline_stop_event.clear()
    t = threading.Thread(target=run_local_pipeline,
                         args=(pipeline_stop_event, int(input_device)), daemon=True)
    t.start()
    pipeline_running = True
    return {"ok": True}

@app.post("/pipeline/stop")
def pipeline_stop():
    global pipeline_running
    pipeline_stop_event.set()
    pipeline_running = False
    return {"ok": True}

@app.websocket("/ws")
async def ws_broadcast(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            try:
                msg = broadcast_queue.get_nowait()
                await ws.send_text(json.dumps(msg))
            except _queue.Empty:
                await asyncio.sleep(0.01)
    except WebSocketDisconnect:
        pass

@app.websocket("/ws/mic")
async def ws_mic(ws: WebSocket):
    await ws.accept()
    if harmony_engine is None:
        await ws.send_text(json.dumps({"type": "error", "message": f"HarmonyEngine not loaded: {harmony_load_error}"}))
        await ws.close()
        return
    try:
        from config.config_loader import get_config
        from core.preprocessor import Preprocessor
        from analysis.pitch_detector import PitchDetector
        from analysis.rhythm_analyzer import RhythmAnalyzer
        from analysis.phonetic_analysis import CreeTokenizer
        import librosa as _lib

        cfg     = get_config()
        preproc = Preprocessor()
        pitch   = PitchDetector()
        rhythm  = RhythmAnalyzer()
        cree    = CreeTokenizer()
        harmony = harmony_engine
        start       = time.perf_counter()

        while True:
            message = await ws.receive()
            if message.get("type") == "websocket.disconnect":
                break

            if "text" in message and message["text"] is not None:
                try:
                    ctrl = json.loads(message["text"])
                except json.JSONDecodeError:
                    continue
                if ctrl.get("type") == "set_pitch_method":
                    active = await asyncio.to_thread(pitch.set_method, ctrl.get("method", ""))
                    await ws.send_text(json.dumps({
                        "type": "pitch_method_changed",
                        "method": active,
                        "requested": ctrl.get("method"),
                    }))
                continue

            data = message.get("bytes")
            if not data:
                continue
            frame = np.frombuffer(data, dtype=np.float32).copy()
            if len(frame) == 0:
                continue

            clean_frame, is_voiced = preproc.process(frame)
            rhythm.push_frame(clean_frame, is_voiced)

            archer_hz       = None
            phoneme_profile = cree._neutral_profile

            if is_voiced:
                pitch_input = frame if pitch.method == "rmvpe" else clean_frame
                hz, conf = await asyncio.to_thread(pitch.detect, pitch_input)
                if hz:
                    archer_hz = hz
                phoneme_profile = cree.analyze(clean_frame)
            else:
                pitch.reset()

            phrase = rhythm.phrase_state
            if archer_hz and phrase in ("silence", "phrase_end"):
                phrase = "singing"

            elapsed_s = time.perf_counter() - start

            harmony.protocol.check_sound_cue(archer_hz, is_voiced, elapsed_s)

            decision = harmony.decide(
                archer_hz=archer_hz, phrase_state=phrase,
                tempo_bpm=rhythm.current_tempo, phoneme_profile=phoneme_profile,
            )

            msg = {
                "type":            "pitch" if archer_hz else "silence",
                "singer_hz":       round(archer_hz, 1) if archer_hz else None,
                "singer_note":     _lib.hz_to_note(archer_hz) if archer_hz else None,
                "robot_hz":        round(decision.target_hz, 1) if decision.target_hz else None,
                "robot_note":      _lib.hz_to_note(decision.target_hz) if decision.target_hz and decision.target_hz > 0 else None,
                "action":          decision.action,
                "mode":            decision.mode.value,
                "mode_note":       decision.mode_note,
                "texture":         decision.texture,
                "num_voices":      decision.num_voices,
                "protocol_enabled": harmony.protocol.enabled,
                "tempo_bpm":       round(rhythm.current_tempo, 1),
                "phrase_state":    phrase,
                "elapsed_s":       round(elapsed_s, 1),
                "pitch_method":    pitch.method,
            }
            await ws.send_text(json.dumps(msg))

    except WebSocketDisconnect:
        pass
    except Exception as e:
        print(f"[ws/mic error] {e}")

@app.websocket("/ws/pitch")
async def ws_pitch(ws: WebSocket):
    await ws.accept()
    try:
        from config.config_loader import get_config
        from core.preprocessor import Preprocessor
        from analysis.pitch_detector import PitchDetector
        import librosa as _lib

        cfg     = get_config()
        preproc = Preprocessor()
        pitch   = PitchDetector()

        requested_sample_rate = ws.query_params.get("sample_rate")
        if requested_sample_rate:
            try:
                pitch.set_source_sample_rate(int(float(requested_sample_rate)))
            except ValueError:
                pass

        requested_method = ws.query_params.get("method")
        if requested_method:
            await asyncio.to_thread(pitch.set_method, requested_method)

        while True:
            message = await ws.receive()
            if message.get("type") == "websocket.disconnect":
                break

            if "text" in message and message["text"] is not None:
                try:
                    ctrl = json.loads(message["text"])
                except json.JSONDecodeError:
                    continue
                if ctrl.get("type") == "set_pitch_method":
                    active = await asyncio.to_thread(pitch.set_method, ctrl.get("method", ""))
                    await ws.send_text(json.dumps({
                        "type": "pitch_method_changed",
                        "method": active,
                        "requested": ctrl.get("method"),
                    }))
                continue

            data = message.get("bytes")
            if not data:
                continue
            frame = np.frombuffer(data, dtype=np.float32).copy()
            if len(frame) == 0:
                continue

            clean_frame, is_voiced = preproc.process(frame)

            if is_voiced:
                pitch_input = frame if pitch.method == "rmvpe" else clean_frame
                hz, conf = await asyncio.to_thread(pitch.detect, pitch_input)
                if hz:
                    await ws.send_text(json.dumps({
                        "type":       "pitch",
                        "hz":         round(hz, 1),
                        "note":       _lib.hz_to_note(hz),
                        "confidence": round(conf, 3),
                        "method":     pitch.method,
                    }))
                    continue
            else:
                pitch.reset()

            await ws.send_text(json.dumps({"type": "silence", "method": pitch.method}))

    except WebSocketDisconnect:
        pass
    except Exception as e:
        print(f"[ws/pitch error] {e}")

def _resample_float(frame: np.ndarray, source_sr: int, target_sr: int = 16000) -> np.ndarray:
    if source_sr == target_sr or frame.size == 0:
        return frame
    ratio = source_sr / target_sr
    out_len = max(1, int(frame.size / ratio))
    src_idx = np.arange(out_len) * ratio
    idx_low = np.floor(src_idx).astype(np.int64)
    idx_high = np.minimum(idx_low + 1, frame.size - 1)
    frac = src_idx - idx_low
    return (frame[idx_low] * (1 - frac) + frame[idx_high] * frac).astype(np.float32)

_CREE_LIVE_WINDOW_SECONDS = 8.0
_CREE_LIVE_HOP_SECONDS = 2.5


def _cree_live_read(transcriber, audio: np.ndarray) -> dict:
    return transcriber.transcribe(audio, 16000).to_dict()

async def _cree_live_captions(ws: WebSocket, source_sr: int) -> None:
    transcriber = _get_cree_transcriber()
    if transcriber is None:
        await ws.send_text(json.dumps({
            "type": "error",
            "message": cree_transcriber_error or "Cree recognizer not loaded"}))
        await ws.close()
        return

    loop = asyncio.get_running_loop()
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    window: list[np.ndarray] = []
    buffered = 0.0
    since = 0.0
    pending = None
    last_sent = ""
    try:
        while True:
            message = await ws.receive()
            if message.get("type") == "websocket.disconnect":
                break
            data = message.get("bytes")
            if not data:
                continue
            frame = np.frombuffer(data, dtype=np.float32)
            if frame.size == 0:
                continue
            frame = _resample_float(frame, source_sr, 16000)
            window.append(frame)
            buffered += frame.size / 16000.0
            since += frame.size / 16000.0
            while buffered > _CREE_LIVE_WINDOW_SECONDS and len(window) > 1:
                buffered -= window.pop(0).size / 16000.0

            if pending is None and since >= _CREE_LIVE_HOP_SECONDS and buffered >= 1.0:
                audio = np.concatenate(window).astype(np.float32)
                since = 0.0
                pending = loop.run_in_executor(pool, _cree_live_read, transcriber, audio)

            if pending is not None and pending.done():
                future, pending = pending, None
                try:
                    payload = future.result()
                except Exception as exc:  # noqa: BLE001
                    print(f"[ws/live-transcribe] Cree preview decode failed: {exc}")
                    payload = {"sro": ""}
                text = (payload.get("sro") or "").strip()
                if text and text != last_sent:
                    last_sent = text
                    await ws.send_text(json.dumps({
                        "type": "partial",
                        "text": text,
                        "syllabics": payload.get("syllabics", ""),
                        "anglicized": payload.get("anglicized", ""),
                        "language": "crk",
                    }))
    except WebSocketDisconnect:
        pass
    except Exception as exc:  # noqa: BLE001
        print(f"[ws/live-transcribe error] {exc}")
    finally:
        pool.shutdown(wait=False)

@app.websocket("/ws/live-transcribe")
async def ws_live_transcribe(ws: WebSocket):
    await ws.accept()

    try:
        source_sr = int(float(ws.query_params.get("sample_rate", "48000")))
    except ValueError:
        source_sr = 48000

    if _is_cree_language(ws.query_params.get("language")):
        await _cree_live_captions(ws, source_sr)
        return

    if vosk_model is None:
        await ws.send_text(json.dumps({"type": "error", "message": vosk_load_error or "Vosk not loaded"}))
        await ws.close()
        return

    import vosk as _vosk
    recognizer = _vosk.KaldiRecognizer(vosk_model, 16000)
    recognizer.SetWords(False)

    try:
        while True:
            message = await ws.receive()
            if message.get("type") == "websocket.disconnect":
                break
            data = message.get("bytes")
            if not data:
                continue

            frame = np.frombuffer(data, dtype=np.float32)
            if len(frame) == 0:
                continue

            resampled = _resample_float(frame, source_sr, 16000)

            pcm16 = np.clip(resampled, -1.0, 1.0)
            pcm16 = (pcm16 * 32767.0).astype(np.int16)

            def _vosk_process_chunk(pcm_bytes: bytes):
                if recognizer.AcceptWaveform(pcm_bytes):
                    return "final", json.loads(recognizer.Result()).get("text", "")
                return "partial", json.loads(recognizer.PartialResult()).get("partial", "")

            kind, text = await asyncio.to_thread(_vosk_process_chunk, pcm16.tobytes())
            if text:
                await ws.send_text(json.dumps({"type": kind, "text": text}))
    except WebSocketDisconnect:
        pass
    except Exception as e:
        print(f"[ws/live-transcribe error] {e}")

def _apply_neural_timbre(audio: np.ndarray, sample_rate: int, decision) -> np.ndarray:
    if neural_timbre is None or not neural_timbre.enabled:
        return audio
    return neural_timbre.convert(audio, sample_rate, decision.target_hz, voice_index=0)

def _declick_loop_seam(audio: np.ndarray, fade_samples: int = 128) -> np.ndarray:
    n = len(audio)
    fade_samples = min(fade_samples, n // 4)
    if fade_samples < 2:
        return audio
    out = audio.copy()
    ramp = np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)
    out[:fade_samples] *= ramp
    out[-fade_samples:] *= ramp[::-1]
    return out

class _SyllableCycler:
    ATTACK_S = 0.05
    GAP_TOLERANCE_S = 2.5

    def __init__(self):
        self.vocable: str | None = None
        self.syllables: list | None = None
        self.syllable_idx = 0
        self.read_pos = 0
        self.was_voiced = False
        self._last_onset_id = None
        self._typical_rms: float | None = None
        self._gain = 1.0
        self._silence_s = 0.0
        self._phrase_env = 0.0
        self._last_tail: np.ndarray | None = None
        self._xfade_n = 0
        self._in_release_tail = False
        self._release_tail_s = 0.0

    def _ensure_loaded(self, vocable: str):
        if vocable == self.vocable and self.syllables is not None:
            return
        global synthesizer
        bank = getattr(synthesizer, "_neural_bank", None) if synthesizer else None
        bases = bank._bases.get(vocable) if bank else None
        if not bases:
            self.syllables = None
            return
        raw_audio = np.asarray(bases[0].audio, dtype=np.float32)
        dsp_cfg = _dsp_config_for(vocable)
        self.syllables = _segment_into_syllables(raw_audio, bank.sample_rate, min_syllable_s=dsp_cfg["min_syllable_s"])
        self.vocable = vocable
        self.syllable_idx = 0
        self.read_pos = 0
        self._xfade_n = max(24, int(dsp_cfg["xfade_ms"] / 1000 * bank.sample_rate))
        self._last_tail = None

    def _read_syllables(self, n_samples: int) -> np.ndarray:
        starts_on_fresh_syllable = (self.read_pos == 0)
        out = np.empty(n_samples, dtype=np.float32)
        filled = 0
        guard = 0
        splice_offsets = []
        while filled < n_samples:
            guard += 1
            if guard > len(self.syllables) + 4:
                out[filled:] = 0.0
                break
            syll = self.syllables[self.syllable_idx % len(self.syllables)]
            n = len(syll)
            if n == 0:
                self.syllable_idx += 1
                self.read_pos = 0
                continue
            take = min(n_samples - filled, n - self.read_pos)
            out[filled:filled + take] = syll[self.read_pos:self.read_pos + take]
            filled += take
            self.read_pos += take
            if self.read_pos >= n and filled < n_samples:
                splice_offsets.append(filled)
                self.syllable_idx += 1
                self.read_pos = 0

        if self._xfade_n > 1:
            _apply_internal_crossfades(
                out, splice_offsets, self._xfade_n,
                prev_tail=self._last_tail if starts_on_fresh_syllable else None,
            )
            self._last_tail = out[-min(self._xfade_n, len(out)):].copy()
        return out

    def next_chunk(self, vocable: str, is_voiced: bool, onset_id, input_rms: float, n_samples: int, sample_rate: int):
        self._ensure_loaded(vocable)
        if not self.syllables:
            self._gain = 1.0
            self._phrase_env = 0.0
            self.was_voiced = False
            return None

        if is_voiced:
            self._silence_s = 0.0
            bridged_voiced = True
        else:
            self._silence_s += n_samples / float(sample_rate)
            bridged_voiced = self.was_voiced and (self._silence_s <= self.GAP_TOLERANCE_S)

        if not bridged_voiced:
            if not self.was_voiced:
                self._gain = 1.0
                self._in_release_tail = False
                return None

            RELEASE_GRACE_S = 0.35
            if not self._in_release_tail:
                self._in_release_tail = True
                self._release_tail_s = 0.0
            self._release_tail_s += n_samples / float(sample_rate)

            syll = self.syllables[self.syllable_idx % len(self.syllables)]
            n = len(syll)
            if self.read_pos < n and self._release_tail_s <= RELEASE_GRACE_S:
                take = min(n_samples, n - self.read_pos)
                out = np.zeros(n_samples, dtype=np.float32)
                out[:take] = syll[self.read_pos:self.read_pos + take]
                self.read_pos += take
                return out * self._gain
            else:
                self.was_voiced = False
                self._gain = 1.0
                self._phrase_env = 0.0
                self._in_release_tail = False
                return None

        if not self.was_voiced:
            self.syllable_idx += 1
            self.read_pos = 0
            self._last_onset_id = onset_id
            self._last_tail = None
        elif onset_id is not None and onset_id != self._last_onset_id:
            self._last_onset_id = onset_id
            self.syllable_idx += 1
            self.read_pos = 0
        self.was_voiced = True

        attack_step = n_samples / (sample_rate * self.ATTACK_S)
        start_env, end_env = self._phrase_env, min(1.0, self._phrase_env + attack_step)
        env_ramp = np.linspace(start_env, end_env, n_samples, dtype=np.float32)
        self._phrase_env = end_env

        input_rms = max(float(input_rms), 1e-6)
        if self._typical_rms is None:
            self._typical_rms = input_rms
        else:
            self._typical_rms = 0.98 * self._typical_rms + 0.02 * input_rms
        target_gain = float(np.clip(input_rms / max(self._typical_rms, 1e-6), 0.1, 2.0))
        self._gain = 0.72 * self._gain + 0.28 * target_gain

        chunk = self._read_syllables(n_samples)
        return chunk * env_ramp * self._gain

def run_local_pipeline(stop_event, input_device: int):
    global pipeline_running
    try:
        from config.config_loader import get_config
        from core.audio_capture import AudioCapture
        from core.preprocessor import Preprocessor
        from analysis.pitch_detector import PitchDetector
        from analysis.rhythm_analyzer import RhythmAnalyzer
        from analysis.phonetic_analysis import CreeTokenizer
        from core.timing_sync import TimingSync
        import librosa as _lib

        cfg          = get_config()
        cfg["audio"]["input_device"] = input_device
        capture      = AudioCapture()
        preprocessor = Preprocessor()
        pitch        = PitchDetector()
        rhythm       = RhythmAnalyzer()
        cree         = CreeTokenizer()
        harmony      = harmony_engine
        timing       = TimingSync()
        syllable_cycler = _SyllableCycler()

        timing.start()
        capture.start()
        currently_singing = False
        start = time.perf_counter()

        while not stop_event.is_set():
            try:
                frame = capture.queue.get(timeout=0.1)
            except Exception:
                continue

            clean, is_voiced = preprocessor.process(frame)
            rhythm.push_frame(clean, is_voiced)

            archer_hz = None
            if is_voiced:
                pitch_input = frame if pitch.method == "rmvpe" else clean
                hz, conf = pitch.detect(pitch_input)
                if hz:
                    archer_hz = hz
                cree.analyze(clean)
            else:
                pitch.reset()

            timing.update_tempo(rhythm.current_tempo)
            phrase = rhythm.phrase_state
            if archer_hz and phrase in ("silence", "phrase_end"):
                phrase = "singing"

            harmony.protocol.check_sound_cue(archer_hz, is_voiced, time.perf_counter() - start)

            decision = harmony.decide(
                archer_hz=archer_hz, phrase_state=phrase,
                tempo_bpm=rhythm.current_tempo,
                phoneme_profile=cree._neutral_profile,
            )

            if harmony._vocable_override:
                is_singing = bool(is_voiced and archer_hz)
                input_rms = float(np.sqrt(np.mean(clean.astype(np.float64) ** 2))) if is_singing else 0.0
                chunk = syllable_cycler.next_chunk(
                    harmony._vocable_override, is_singing, rhythm.latest_onset, input_rms, len(clean),
                    cfg["audio"]["sample_rate"],
                )
                if chunk is not None:
                    timing.schedule(chunk, "sing")
                    currently_singing = True
                elif currently_singing:
                    timing.flush()
                    currently_singing = False

            if archer_hz:
                msg = {
                    "type":         "pitch",
                    "singer_hz":    round(archer_hz, 1),
                    "singer_note":  _lib.hz_to_note(archer_hz),
                    "robot_hz":     round(decision.target_hz, 1) if decision.target_hz else None,
                    "robot_note":   _lib.hz_to_note(decision.target_hz) if decision.target_hz and decision.target_hz > 0 else None,
                    "action":       decision.action,
                    "mode":         decision.mode.value,
                    "mode_note":    decision.mode_note,
                    "texture":      decision.texture,
                    "num_voices":   decision.num_voices,
                    "protocol_enabled": harmony.protocol.enabled,
                    "tempo_bpm":    round(rhythm.current_tempo, 1),
                    "phrase_state": phrase,
                    "elapsed_s":    round(time.perf_counter() - start, 1),
                    "pitch_method": pitch.method,
                }
                try:
                    broadcast_queue.put_nowait(msg)
                except _queue.Full:
                    pass
    except Exception as e:
        import traceback
        print(f"[pipeline error] {e}")
        traceback.print_exc()
    finally:
        pipeline_running = False

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("-port", default=8000, type=int)
    args = parser.parse_args()
    port = int(os.environ.get("PORT", args.port))
    host = os.environ.get("HOST", "0.0.0.0")
    print(f"\n  Archer-Robot server starting")
    print(f"  Open http://localhost:{port} in your browser")
    print(f"  Local audio hardware: {'available' if AUDIO_AVAILABLE else 'not available (cloud mode)'}\n")
    uvicorn.run(app, host=host, port=port, log_level="warning")
