from __future__ import annotations

import math
import os
import pathlib
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

from analysis.cree_orthography import (
    anglicize,
    is_syllabics,
    macron_to_circumflex,
    normalize_sro,
    syllabify,
    to_sro,
    to_syllabics,
)
from analysis.cree_corpus import CREE_LETTERS, CreTextModel, load_text_model

__all__ = [
    "SAMPLE_RATE", "CreeASRConfig", "TranscriptSegment", "CreeTranscript",
    "MMSCreeASR", "CTCDecoder", "VocableRecognizer", "CreeTranscriber",
    "get_transcriber", "isolate_vocals", "find_voiced_spans",
]

_HERE = pathlib.Path(__file__).resolve().parent
_ROOT = _HERE.parent

SAMPLE_RATE = 16000
_DEFAULT_MODEL_DIR = _ROOT / "data" / "models" / "cree"

_VOWELS = set("aeiouâêîô")
_NON_CREE_SYMBOLS = set("dbfgvxjquz") | {"9", "7", "6", "8", "0"}

_BLANK_FOLD_SYMBOLS = set("-‐—–'") | set("‘’") | {"​"}

_JUNK_TOKENS = {"<pad>", "<s>", "</s>", "<unk>", ""}


@dataclass
class CreeASRConfig:
    model_dir: pathlib.Path = _DEFAULT_MODEL_DIR
    adapters: tuple[str, ...] = ("crk-script_latin", "crk-script_syllabics")
    threads: int = 0
    chunk_seconds: float = 20.0
    chunk_overlap_seconds: float = 2.0

    isolation: str = "auto"
    highpass_hz: float = 55.0
    peak_normalize: float = 0.72
    silence_floor_db: float = -52.0
    silence_margin_db: float = 30.0

    beam_width: int = 40
    symbols_per_frame: int = 10
    n_best: int = 6
    lm_order: int = 6
    lm_weight: float = 0.3
    word_weight: float = 0.4
    phono_weight: float = 0.15
    adapter_weights: dict = field(default_factory=lambda: {
        "crk-script_latin": 1.0, "crk-script_syllabics": 1.0})
    insertion_bonus: float = 1.2
    oov_prefix_penalty: float = 1.0
    illegal_piece_penalty: float = 2.0
    acoustic_scale: float = 1.0
    max_word_chars: int = 30
    max_chars_per_second: float = 17.0
    frames_per_second: float = 50.0

    min_segment_seconds: float = 0.4
    max_gap_seconds: float = 0.5
    pad_seconds: float = 0.1

    rank_char_weight: float = 0.16
    rank_word_weight: float = 0.05
    rank_phono_weight: float = 0.05
    rank_agree_weight: float = 0.04
    rank_repeat_weight: float = 0.8
    repeat_penalty: float = 0.0
    repeat_ngram: int = 6

    quality_high: float = -1.25
    quality_low: float = -4.0
    lexical_confidence: float = 0.40
    vocable_confidence: float = 0.30
    vocable_margin: float = 0.12

    def resolved_threads(self) -> int:
        if self.threads:
            return int(self.threads)
        return max(1, min(8, os.cpu_count() or 4))

@dataclass
class TranscriptSegment:
    start: float
    end: float
    sro: str
    syllabics: str = ""
    anglicized: str = ""
    kind: str = "cree"
    confidence: float = 0.0
    words: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.sro and not self.syllabics:
            self.syllabics = to_syllabics(self.sro)
        if self.sro and not self.anglicized:
            self.anglicized = anglicize(self.sro)

    def to_dict(self) -> dict:
        return {
            "start": round(self.start, 3), "end": round(self.end, 3),
            "sro": self.sro, "syllabics": self.syllabics, "anglicized": self.anglicized,
            "label": self.anglicized or self.sro,
            "kind": self.kind, "confidence": round(self.confidence, 4),
            "confident": self.kind in ("cree", "mixed"),
            "words": self.words, "notes": self.notes,
            "type": "vocal",
        }

@dataclass
class CreeTranscript:
    segments: list[TranscriptSegment]
    language: str = "crk"
    duration: float = 0.0
    detection_results: list | None = None
    timing: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    @property
    def sro(self) -> str:
        return " ".join(s.sro for s in self.segments if s.sro).strip()

    @property
    def syllabics(self) -> str:
        return " ".join(s.syllabics for s in self.segments if s.syllabics).strip()

    @property
    def anglicized(self) -> str:
        return " ".join(s.anglicized for s in self.segments if s.anglicized).strip()

    def to_dict(self) -> dict:
        return {
            "language": self.language,
            "duration": round(self.duration, 2),
            "segments": [s.to_dict() for s in self.segments],
            "text": self.sro,
            "sro": self.sro,
            "syllabics": self.syllabics,
            "anglicized": self.anglicized,
            "has_lexical_speech": any(s.kind in ("cree", "mixed") for s in self.segments),
            "words": [w for s in self.segments for w in s.words],
            "timing": self.timing,
            "notes": self.notes,
            "detection_results": self.detection_results,
        }

def _harmonic_vocal_hint(audio: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    import librosa

    y = np.asarray(audio, dtype=np.float32)
    if y.size < 2048:
        return y
    harmonic, _percussive = librosa.effects.hpss(y, margin=(1.0, 3.0))
    return np.ascontiguousarray(harmonic, dtype=np.float32)

_DEMUCS_LOCK = threading.Lock()
_DEMUCS_CACHE: tuple | None = None
_DEMUCS_ERROR: str | None = None


def _load_demucs():
    global _DEMUCS_CACHE, _DEMUCS_ERROR
    with _DEMUCS_LOCK:
        if _DEMUCS_CACHE is not None or _DEMUCS_ERROR is not None:
            return _DEMUCS_CACHE
        try:
            from demucs.apply import apply_model
            from demucs.pretrained import get_model

            model = get_model("htdemucs")
            model.eval()
            _DEMUCS_CACHE = (model, apply_model)
        except Exception as exc:  # noqa: BLE001
            _DEMUCS_ERROR = f"{type(exc).__name__}: {exc}"
            print(f"[cree_asr] Demucs unavailable ({_DEMUCS_ERROR}); "
                  f"transcribing the mixture directly")
    return _DEMUCS_CACHE

def isolate_vocals(audio: np.ndarray, sr: int = SAMPLE_RATE,
                   mode: str = "auto") -> tuple[np.ndarray, str]:
    y = np.asarray(audio, dtype=np.float32)
    if mode == "off" or y.size == 0:
        return y, "off"
    if mode in ("auto", "demucs"):
        loaded = _load_demucs()
        if loaded is not None:
            model, apply_model = loaded
            import torch
            from demucs.audio import convert_audio

            with torch.no_grad():
                src = torch.from_numpy(np.ascontiguousarray(y))[None, None, :]
                src = convert_audio(src, sr, model.samplerate, model.audio_channels)
                out = apply_model(model, src, split=True, overlap=0.25,
                                  progress=False, device="cpu")[0]
                index = {name: i for i, name in enumerate(model.sources)}
                vocals = out[index["vocals"]]
                vocals = convert_audio(vocals[None], model.samplerate, sr, 1)[0, 0]
                return np.ascontiguousarray(vocals.numpy(), dtype=np.float32), "demucs"
        return y, "off"
    return _harmonic_vocal_hint(y, sr), "harmonic"

def _condition(audio: np.ndarray, cfg: CreeASRConfig,
               sr: int = SAMPLE_RATE) -> tuple[np.ndarray, list[str]]:
    notes: list[str] = []
    y = np.asarray(audio, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if y.size == 0:
        return y, ["empty audio"]
    try:
        import scipy.signal as sig

        sos = sig.butter(2, cfg.highpass_hz / (sr / 2.0), btype="highpass", output="sos")
        y = sig.sosfiltfilt(sos, y.astype(np.float64)).astype(np.float32)
    except Exception:  # noqa: BLE001
        pass
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 1e-6:
        y = (y * (cfg.peak_normalize / peak)).astype(np.float32)
    else:
        notes.append("silent input")
    return y, notes

def find_voiced_spans(audio: np.ndarray, cfg: CreeASRConfig,
                      sr: int = SAMPLE_RATE) -> list[tuple[float, float]]:
    y = np.asarray(audio, dtype=np.float32)
    if y.size == 0:
        return []
    hop = int(0.01 * sr)
    win = int(0.025 * sr)
    if y.size < win:
        return [(0.0, y.size / sr)]
    n = 1 + (y.size - win) // hop
    frames = np.lib.stride_tricks.as_strided(
        y, shape=(n, win), strides=(hop * y.dtype.itemsize, y.dtype.itemsize)).copy()
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    db = 20.0 * np.log10(rms + 1e-12)
    top = float(np.percentile(db, 98))
    floor = max(cfg.silence_floor_db, top - cfg.silence_margin_db)
    voiced = db > floor

    spans: list[tuple[float, float]] = []
    start = None
    for i, v in enumerate(voiced):
        t = i * hop / sr
        if v and start is None:
            start = t
        elif not v and start is not None:
            spans.append((start, t + win / sr))
            start = None
    if start is not None:
        spans.append((start, len(voiced) * hop / sr + win / sr))

    merged: list[list[float]] = []
    for s, e in spans:
        if merged and s - merged[-1][1] <= cfg.max_gap_seconds:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return [(max(0.0, s - cfg.pad_seconds), min(len(y) / sr, e + cfg.pad_seconds))
            for s, e in merged if e - s >= cfg.min_segment_seconds]

class MMSCreeASR:
    def __init__(self, cfg: CreeASRConfig):
        self.cfg = cfg
        self._lock = threading.Lock()
        self._model = None
        self._tokenizers: dict[str, tuple] = {}
        self._load_error: str | None = None
        self.load_seconds: float = 0.0
        self.notes: list[str] = []

    @property
    def available(self) -> bool:
        return self._model is not None

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def base_dir(self) -> pathlib.Path:
        return pathlib.Path(self.cfg.model_dir) / "facebook--mms-1b-all"

    def load(self) -> bool:
        with self._lock:
            if self._model is not None:
                return True
            base = self.base_dir()
            if not base.is_dir():
                self._load_error = f"no MMS model directory at {base}"
                return False
            try:
                import torch
                from transformers import Wav2Vec2ForCTC

                torch.set_num_threads(self.cfg.resolved_threads())
                t0 = time.perf_counter()
                model = Wav2Vec2ForCTC.from_pretrained(
                    str(base), local_files_only=True, low_cpu_mem_usage=True,
                    dtype=torch.float32)
                model.config._name_or_path = str(base)
                for lang in self.cfg.adapters:
                    self._build_tokenizer(lang)
                    model.load_adapter(lang, local_files_only=True)
                model.eval()
                self._model = model
                self.load_seconds = time.perf_counter() - t0
                self.notes.append(f"MMS-1b + {len(self.cfg.adapters)} crk adapters "
                                  f"loaded in {self.load_seconds:.1f}s")
                return True
            except Exception as exc:  # noqa: BLE001
                self._load_error = f"{type(exc).__name__}: {exc}"
                return False

    def _build_tokenizer(self, lang: str):
        cached = self._tokenizers.get(lang)
        if cached is not None:
            return cached
        import json
        from transformers import Wav2Vec2CTCTokenizer

        base = self.base_dir()
        tsv = base / "vocabs" / f"{lang}.txt"
        js = base / "vocabs" / f"{lang}.json"
        if not tsv.exists():
            raise FileNotFoundError(f"missing MMS vocabulary file {tsv}")
        tokens: list[str] = []
        with open(tsv, encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if not line.strip():
                    continue
                tokens.append(line.rsplit(" ", 1)[0])
        vocab = {t: i for i, t in enumerate(("<pad>", "<s>", "</s>", "<unk>") + tuple(tokens))}
        try:
            if not js.exists() or json.load(open(js, encoding="utf-8")) != vocab:
                with open(js, "w", encoding="utf-8") as f:
                    json.dump(vocab, f, ensure_ascii=False)
        except (OSError, ValueError):
            with open(js, "w", encoding="utf-8") as f:
                json.dump(vocab, f, ensure_ascii=False)

        tok = Wav2Vec2CTCTokenizer(vocab_file=str(js), unk_token="<unk>", pad_token="<pad>",
                                  word_delimiter_token="|", do_lower_case=False)
        blank_id = tok.pad_token_id
        pieces: list[tuple[str, str, bool]] = []
        for i in range(tok.vocab_size):
            token = tok.convert_ids_to_tokens(i)
            if i == blank_id:
                pieces.append((token, "", True))
                continue
            pieces.append((token, _token_to_sro(token), False))
        self._tokenizers[lang] = (tok, pieces)
        return self._tokenizers[lang]

    def tokenizer_for(self, lang: str):
        return self._build_tokenizer(lang)

    def _use_adapter(self, lang: str):
        model = self._model
        if model is None:
            raise RuntimeError("MMS model is not loaded")
        if getattr(model, "target_lang", None) != lang:
            model.load_adapter(lang, local_files_only=True)
        tok, pieces = self._build_tokenizer(lang)
        if tok.vocab_size != model.config.vocab_size:
            raise RuntimeError(
                f"{lang}: tokenizer has {tok.vocab_size} entries but the adapter "
                f"has {model.config.vocab_size} outputs")
        return tok, pieces

    def posteriors(self, audio: np.ndarray, sr: int = SAMPLE_RATE,
                   progress=None) -> dict[str, np.ndarray]:
        import torch

        if not self.load():
            raise RuntimeError(f"MMS model unavailable: {self._load_error}")
        y = np.asarray(audio, dtype=np.float32)
        cfg = self.cfg
        win = int(cfg.chunk_seconds * sr)
        hop = max(1, int((cfg.chunk_seconds - cfg.chunk_overlap_seconds) * sr))
        if y.size <= win:
            windows = [(0, y.size)]
        else:
            windows = []
            pos = 0
            while pos < y.size:
                windows.append((pos, min(y.size, pos + win)))
                if pos + win >= y.size:
                    break
                pos += hop

        out: dict[str, list[np.ndarray]] = {lang: [] for lang in cfg.adapters}
        for w_index, (a, b) in enumerate(windows):
            chunk = y[a:b]
            if chunk.size < 400:
                continue
            tensor = torch.from_numpy(np.ascontiguousarray(chunk))[None]
            for lang in cfg.adapters:
                self._use_adapter(lang)
                with torch.no_grad():
                    logits = self._model(tensor).logits[0]
                arr = torch.log_softmax(logits.float(), dim=-1).numpy()
                if w_index > 0 and cfg.chunk_overlap_seconds > 0 and arr.shape[0] > 1:
                    frames = arr.shape[0]
                    drop = int(round(frames * cfg.chunk_overlap_seconds / cfg.chunk_seconds))
                    drop = max(0, min(drop, frames // 3))
                    arr = arr[drop:]
                out[lang].append(arr)
            if progress:
                progress((w_index + 1) / len(windows))
        return {lang: (np.concatenate(v, axis=0) if v else np.zeros((0, 1), dtype=np.float32))
                for lang, v in out.items()}

def _token_to_sro(token: str) -> str:
    if token in _JUNK_TOKENS:
        return ""
    if token == "|":
        return " "
    if is_syllabics(token):
        return to_sro(token) or token
    if len(token) == 1:
        return macron_to_circumflex(token)
    return macron_to_circumflex(token)

class CTCDecoder:
    def __init__(self, text_model: CreTextModel, cfg: CreeASRConfig):
        self.lm = text_model
        self.cfg = cfg
        self._trie = LexiconTrie(text_model.words)

    def _masked(self, logprobs: np.ndarray,
                pieces: Sequence[tuple[str, str, bool]]) -> np.ndarray:
        work = np.asarray(logprobs, dtype=np.float32).copy()
        floor = float(np.log(1e-12))
        blank_id = next((i for i, p in enumerate(pieces) if p[2]), 0)
        for i, (_token, sro, is_blank) in enumerate(pieces):
            if is_blank or not sro or sro == " ":
                continue
            if all(ch in _BLANK_FOLD_SYMBOLS for ch in sro):
                work[:, blank_id] = np.logaddexp(work[:, blank_id], work[:, i])
                work[:, i] = floor
            elif all(ch in _NON_CREE_SYMBOLS for ch in sro):
                work[:, i] = floor
        return work

    def decode(self, logprobs: np.ndarray, pieces: Sequence[tuple[str, str, bool]],
               n_best: int | None = None) -> list[tuple[float, str]]:
        cfg = self.cfg
        n_best = n_best or cfg.n_best
        frames = int(logprobs.shape[0])
        if frames == 0:
            return []

        work = self._masked(logprobs, pieces)
        blank_id = next((i for i, p in enumerate(pieces) if p[2]), 0)
        vocab_sro = [p[1] for p in pieces]
        lm_cache: dict[tuple[str, str], float] = {}

        beams: dict[tuple, list[float]] = {(): [0.0, -math.inf]}
        meta: dict[tuple, tuple[str, str, str, float, float, int, int]] = {
            (): ("", "", "", 0.0, 0.0, 0, 0)}
        max_chars = max(8, int(frames * cfg.max_chars_per_second / cfg.frames_per_second))

        for t in range(frames):
            row = work[t]
            k = min(cfg.symbols_per_frame, row.size)
            top = np.argpartition(row, row.size - k)[row.size - k:]
            shortlist = [(int(i), float(row[int(i)])) for i in top
                         if int(i) != blank_id and vocab_sro[int(i)]]
            shortlist.sort(key=lambda ip: ip[1], reverse=True)
            p_blank = float(row[blank_id])

            new: dict[tuple, list[float]] = {}

            def bump(key: tuple, pb_delta: float, pnb_delta: float) -> None:
                slot = new.get(key)
                if slot is None:
                    new[key] = [pb_delta, pnb_delta]
                else:
                    slot[0] = _logaddexp(slot[0], pb_delta)
                    slot[1] = _logaddexp(slot[1], pnb_delta)

            for key, (p_b, p_nb) in beams.items():
                if p_b < -1e30 and p_nb < -1e30:
                    continue
                total = _logaddexp(p_b, p_nb)
                bump(key, total + p_blank, -math.inf)
                last = key[-1] if key else -1
                for idx, p in shortlist:
                    if idx == last:
                        if p_nb > -1e30:
                            bump(key, -math.inf, p_nb + p)
                        if p_b > -1e30:
                            self._extend(key, idx, p_b + p, meta, vocab_sro,
                                         lm_cache, bump)
                    else:
                        if total > -1e30:
                            self._extend(key, idx, total + p, meta, vocab_sro,
                                         lm_cache, bump)

            scored: list[tuple[float, tuple]] = []
            for key, (p_b, p_nb) in new.items():
                entry = meta.get(key)
                if entry is None:
                    continue
                text, _hist, _word, lm_sum, word_sum, n, n_chars = entry
                if n_chars > max_chars:
                    continue
                s = (cfg.acoustic_scale * _logaddexp(p_b, p_nb) + lm_sum + word_sum
                     + cfg.insertion_bonus * n)
                scored.append((s, key))
            if len(scored) > cfg.beam_width:
                scored.sort(key=lambda kv: kv[0], reverse=True)
                del scored[cfg.beam_width:]
            beams = {key: new[key] for _s, key in scored}

        results: list[tuple[float, str]] = []
        seen: set[str] = set()
        for key, (p_b, p_nb) in beams.items():
            entry = meta.get(key)
            if entry is None:
                continue
            text, _hist, word, lm_sum, word_sum, n, _n_chars = entry
            tail = self._word_charge(word) if word else 0.0
            score = (cfg.acoustic_scale * _logaddexp(p_b, p_nb) + lm_sum + word_sum
                     + tail + cfg.insertion_bonus * n)
            cleaned = _tidy(text)
            if not cleaned or cleaned in seen:
                continue
            seen.add(cleaned)
            results.append((score, cleaned))
        greedy_text = _tidy("".join(self._pieces_from(work, pieces)))
        if greedy_text and greedy_text not in seen:
            results.append((self.score(work, pieces, greedy_text)[2], greedy_text))
            results.sort(key=lambda kv: kv[0], reverse=True)
        return results[:n_best]

    def _pieces_from(self, logprobs: np.ndarray,
                     pieces: Sequence[tuple[str, str, bool]]) -> list[str]:
        if logprobs.shape[0] == 0:
            return []
        blank_id = next((i for i, p in enumerate(pieces) if p[2]), 0)
        vocab_sro = [p[1] for p in pieces]
        ids = np.argmax(logprobs, axis=-1)
        out: list[str] = []
        previous: int | None = None
        for i in ids:
            i = int(i)
            if i != previous:
                previous = i
                piece = vocab_sro[i] if 0 <= i < len(vocab_sro) else ""
                if i != blank_id and piece:
                    out.append(piece)
        return out

    def _word_charge(self, word: str) -> float:
        cfg = self.cfg
        evidence = min(1.0, len(word) / 4.0)
        if not self.lm.is_known(word):
            evidence = 0.0
        charge = cfg.word_weight * evidence
        charge += cfg.phono_weight * self.lm.phonotactic_relative(word)
        if len(word) > cfg.max_word_chars:
            charge -= cfg.illegal_piece_penalty
        return charge

    def _piece_charge(self, piece: str, hist: str, word: str,
                      lm_cache) -> tuple[float, str, str]:
        cfg = self.cfg
        if piece == " ":
            charge = self._word_charge(word) if word else 0.0
            return charge, "", ""
        charge = self._lm_charge(piece, hist, lm_cache)
        if not _legal_piece(piece, self.lm):
            charge -= cfg.illegal_piece_penalty
        new_word = word + piece
        if new_word and not self._trie.is_prefix(new_word):
            charge -= cfg.oov_prefix_penalty
        return charge, hist + piece, new_word

    def language_value(self, text: str) -> float:
        lm_cache: dict[tuple[str, str], float] = {}
        hist, word, total = "", "", 0.0
        for piece in _text_to_pieces(text, _CANONICAL_PIECES):
            charge, hist, word = self._piece_charge(piece, hist, word, lm_cache)
            total += self.cfg.lm_weight * charge
        if word:
            total += self.cfg.lm_weight * self._word_charge(word)
        return total

    def language_score(self, text: str, pieces: Sequence[tuple[str, str, bool]]
                       ) -> float:
        lm_cache: dict[tuple[str, str], float] = {}
        hist, word, total = "", "", 0.0
        for piece in _text_to_pieces(text, pieces):
            charge, hist, word = self._piece_charge(piece, hist, word, lm_cache)
            total += self.cfg.lm_weight * charge
        if word:
            total += self.cfg.lm_weight * self._word_charge(word)
        return total

    def rank_value(self, text: str, acoustic: float, frames: int,
                   agreeing: bool = False) -> float:
        if not text.strip():
            return -1e9
        cfg = self.cfg
        lm = self.lm
        words = [w for w in text.split(" ") if w]
        per_frame = cfg.rank_char_weight * (lm.text_quality(text) - lm.char_baseline)
        per_frame -= cfg.rank_repeat_weight * lm.repetition_ratio(text)
        if words:
            per_frame += cfg.rank_word_weight * sum(lm.word_quality(w) for w in words) / len(words)
        syllables = [s for s in syllabify(text) if s]
        if syllables:
            per_frame += cfg.rank_phono_weight * (
                lm.phonotactic_score(text) - lm.syllable_baseline * len(syllables)
            ) / len(syllables)
        if agreeing:
            per_frame += cfg.rank_agree_weight
        return acoustic + max(1, frames) * per_frame

    def greedy(self, logprobs: np.ndarray,
               pieces: Sequence[tuple[str, str, bool]]) -> str:
        return _tidy("".join(self._pieces_from(self._masked(logprobs, pieces), pieces)))

    def acoustic_value(self, logprobs: np.ndarray,
                       pieces: Sequence[tuple[str, str, bool]], text: str) -> float:
        labels = _text_to_indices(text, pieces)
        frames = int(logprobs.shape[0])
        if not labels or frames == 0:
            return -math.inf
        blank_id = next((i for i, p in enumerate(pieces) if p[2]), 0)
        states: list[int] = [blank_id]
        for lab in labels:
            states.extend((lab, blank_id))
        n_states = len(states)
        alpha = [-math.inf] * n_states
        alpha[0] = float(logprobs[0, blank_id])
        if n_states > 1:
            alpha[1] = float(logprobs[0, labels[0]])
        for t in range(1, frames):
            row = logprobs[t]
            nxt = [-math.inf] * n_states
            for s in range(n_states):
                best = alpha[s]
                if s - 1 >= 0:
                    best = _logaddexp(best, alpha[s - 1])
                if s - 2 >= 0 and states[s] != blank_id and states[s] != states[s - 2]:
                    best = _logaddexp(best, alpha[s - 2])
                if best > -math.inf:
                    nxt[s] = best + float(row[states[s]])
            alpha = nxt
        return _logaddexp(alpha[n_states - 1],
                          alpha[n_states - 2] if n_states > 1 else alpha[0])

    def score(self, logprobs: np.ndarray, pieces: Sequence[tuple[str, str, bool]],
              text: str) -> tuple[float, float, float]:
        cfg = self.cfg
        logprobs = self._masked(logprobs, pieces)
        labels = _text_to_indices(text, pieces)
        if not labels or int(logprobs.shape[0]) == 0:
            return -math.inf, 0.0, -math.inf
        acoustic = self.acoustic_value(logprobs, pieces, text)
        language = self.language_value(text)
        n_symbols = len(labels)
        total = (cfg.acoustic_scale * acoustic + language
                 + cfg.insertion_bonus * n_symbols)
        return acoustic, language, total

    def _extend(self, key: tuple, idx: int, prob: float, meta, vocab_sro,
                lm_cache, bump) -> None:
        cfg = self.cfg
        piece = vocab_sro[idx]
        new_key = key + (idx,)
        text, hist, word, lm_sum, word_sum, n, n_chars = meta[key]
        charge, new_hist, new_word = self._piece_charge(piece, hist, word, lm_cache)
        new_text = text + piece
        size = cfg.repeat_ngram
        if size and len(new_text) >= size and new_text[-size:] in new_text[:-1]:
            charge -= cfg.repeat_penalty
        meta[new_key] = (new_text, new_hist, new_word,
                         lm_sum + cfg.lm_weight * charge, word_sum, n + 1,
                         n_chars + len(piece.strip()))
        bump(new_key, -math.inf, prob)

    def _lm_charge(self, piece: str, hist: str, cache: dict[tuple[str, str], float]) -> float:
        order = self.cfg.lm_order
        key = (hist[-(order - 1):], piece)
        cached = cache.get(key)
        if cached is None:
            total = 0.0
            h = hist
            for ch in piece:
                total += self.lm.char_logprob(h, ch)
                h += ch
            cached = cache[key] = total
            if len(cache) > 200_000:
                cache.clear()
                cache[key] = cached
        return cached

def _logaddexp(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    if a < b:
        a, b = b, a
    return a + math.log1p(math.exp(b - a))

def _tidy(text: str) -> str:
    text = normalize_sro(text)
    return " ".join(w for w in text.split(" ") if w)

def _piece_map(pieces: Sequence[tuple[str, str, bool]]) -> dict[str, int]:
    mapping: dict[str, int] = {}
    for i, (_token, sro, is_blank) in enumerate(pieces):
        if is_blank or not sro:
            continue
        mapping.setdefault(sro, i)
    return mapping

def _piece_alignment(text: str, pieces: Sequence[tuple[str, str, bool]]) -> list[int]:
    mapping = _piece_map(pieces)
    if not mapping:
        return []
    longest = max(len(k) for k in mapping)
    out: list[int] = []
    i = 0
    while i < len(text):
        for length in range(min(longest, len(text) - i), 0, -1):
            chunk = text[i:i + length]
            index = mapping.get(chunk)
            if index is not None:
                out.append(index)
                i += length
                break
        else:
            i += 1
    return out

def _text_to_pieces(text: str, pieces: Sequence[tuple[str, str, bool]]) -> list[str]:
    return [pieces[i][1] for i in _piece_alignment(text, pieces)]

def _text_to_indices(text: str, pieces: Sequence[tuple[str, str, bool]]) -> list[int]:
    return _piece_alignment(text, pieces)

_CANONICAL_PIECES: tuple[tuple[str, str, bool], ...] = tuple(
    [("<pad>", "", True)]
    + [(ch, ch, False) for ch in sorted(CREE_LETTERS)]
    + [("|", " ", False)]
)


def _legal_piece(piece: str, lm: CreTextModel) -> bool:
    if not piece or piece == " ":
        return True
    if any(ch not in CREE_LETTERS for ch in piece):
        return False
    for syllable in syllabify(piece):
        if any(ch in _VOWELS for ch in syllable):
            continue
        if syllable not in lm.codas:
            return False
    return True

class LexiconTrie:
    def __init__(self, words: Iterable[str]):
        self.root: dict = {}
        self.words = set(words)
        for word in words:
            node = self.root
            for ch in word:
                node = node.setdefault(ch, {})
            node["$"] = True

    def is_prefix(self, text: str) -> bool:
        node = self.root
        for ch in text:
            node = node.get(ch)
            if node is None:
                return False
        return True

    def is_word(self, text: str) -> bool:
        return text in self.words

VOCABLE_INVENTORY: tuple[str, ...] = (
    "way", "hay", "ho", "hô", "ha", "hi", "ya", "yô", "yo", "yê", "wê", "wâ",
    "nê", "na", "no", "ni", "aye", "hê", "hey", "ê", "a", "ô", "oho", "hoho",
    "waya", "haya", "yaho", "hiya", "naha", "waha", "yaha", "hoya",
)

_IPA_TO_CREE: dict[str, str] = {
    "p": "p", "b": "p", "ph": "p", "pː": "p", "ɸ": "p", "f": "p", "v": "w", "β": "w",
    "t": "t", "d": "t", "th": "th", "θ": "th", "ð": "th", "t̪": "t", "tː": "t",
    "k": "k", "g": "k", "ɡ": "k", "q": "k", "ɟ": "k", "kh": "k", "kʲ": "k",
    "c": "c", "ts": "c", "t͡s": "c", "tsh": "c", "tʃ": "c", "dʒ": "c", "tɕ": "c",
    "dʑ": "c", "tɕh": "c", "ts.": "c",
    "m": "m", "n": "n", "ŋ": "n", "ɲ": "n", "n̩": "n", "ɳ": "n", "ɴ": "n",
    "s": "s", "z": "s", "ʃ": "s", "ʒ": "s", "ɕ": "s", "ʑ": "s", "ʂ": "s",
    "s̪": "s", "s.": "s", "h": "h", "x": "h", "χ": "h", "ɣ": "h", "ʁ": "h",
    "ç": "h", "ħ": "h", "ʕ": "h", "ɦ": "h", "ɬ": "th", "ɮ": "th",
    "w": "w", "ʋ": "w", "j": "y", "ʎ": "l", "l": "l", "ɫ": "l", "ɭ": "l",
    "r": "r", "ɾ": "r", "ɹ": "r", "ɻ": "r", "ʀ": "r",
    "a": "a", "ä": "a", "ɐ": "a", "ʌ": "a", "ə": "a", "ɜ": "a", "æ": "a",
    "e": "ê", "e̞": "ê", "ɛ": "ê", "ɪ": "i", "i": "i", "ᵻ": "i", "ɨ": "i",
    "ɯ": "i", "y": "i", "ø": "i", "œ": "i",
    "o": "o", "o̞": "o", "ɔ": "o", "u": "o", "ʊ": "o", "ʉ": "o", "ɵ": "o", "ɒ": "o",
    "aː": "â", "ɑː": "â", "ɑ": "â", "ɐː": "â",
    "eː": "ê", "ɛː": "ê", "ɜː": "ê", "ei": "ê", "eɪ": "ê",
    "iː": "î", "ɨː": "î", "iy": "î",
    "oː": "ô", "ɔː": "ô", "ɔːɹ": "ô", "uː": "ô",
    "aɪ": "ay", "aɪə": "aya", "aɪɚ": "aya", "aʊ": "aw", "ɔɪ": "oy", "oʊ": "ô",
    "ou": "ô", "əʊ": "ô", "iə": "iya", "ja": "ya", "ju": "yo",
}
_IPA_VOWEL_MAP_KEYS = {k for k, v in _IPA_TO_CREE.items() if v[:1] in _VOWELS or v in ("â", "ê", "î", "ô")}
_LONG_MARK = "ː"
_STRESS_MARKS = "ˈˌ"
_DROP_TOKEN = re.compile(r"^[0-9.\-\[\]()?!,;:]+$")


class VocableRecognizer:
    def __init__(self, model_dir: pathlib.Path | None = None):
        self._dir = (pathlib.Path(model_dir or _DEFAULT_MODEL_DIR)
                     / "facebook--wav2vec2-lv-60-espeak-cv-ft")
        self._model = None
        self._processor = None
        self._tokenizer = None
        self._error: str | None = None
        self._lock = threading.Lock()

    @property
    def available(self) -> bool:
        return self._model is not None

    @property
    def error(self) -> str | None:
        return self._error

    def load(self) -> bool:
        with self._lock:
            if self._model is not None:
                return True
            if not self._dir.is_dir():
                self._error = f"no phone model directory at {self._dir}"
                return False
            try:
                from transformers import AutoModelForCTC, Wav2Vec2CTCTokenizer, Wav2Vec2FeatureExtractor

                vocab_file = self._dir / "vocab.json"
                if not vocab_file.exists():
                    raise FileNotFoundError(f"no vocabulary at {vocab_file}")
                self._processor = Wav2Vec2FeatureExtractor.from_pretrained(
                    str(self._dir), local_files_only=True)
                self._tokenizer = Wav2Vec2CTCTokenizer(
                    vocab_file=str(vocab_file), unk_token="<unk>", pad_token="<pad>",
                    word_delimiter_token="|", do_lower_case=False)
                self._model = AutoModelForCTC.from_pretrained(
                    str(self._dir), local_files_only=True)
                self._model.eval()
                return True
            except Exception as exc:  # noqa: BLE001
                self._error = f"{type(exc).__name__}: {exc}"
                return False

    def phones(self, audio: np.ndarray, sr: int = SAMPLE_RATE) -> list[str]:
        if not self.load():
            return []
        import torch

        y = np.asarray(audio, dtype=np.float32)
        if y.size < 1600:
            return []
        inputs = self._processor(y, sampling_rate=sr, return_tensors="pt")
        with torch.no_grad():
            logits = self._model(**inputs).logits[0]
        ids = torch.argmax(logits, dim=-1).tolist()
        vocab = self._tokenizer.convert_ids_to_tokens
        phones: list[str] = []
        previous = None
        for i in ids:
            if i == previous:
                continue
            previous = i
            token = vocab(int(i))
            if not token or token in _JUNK_TOKENS:
                continue
            phones.append(token)
        return phones

    def transcribe(self, audio: np.ndarray, sr: int = SAMPLE_RATE
                   ) -> tuple[str, float, list[str]]:
        phones = self.phones(audio, sr)
        if not phones:
            return "", 0.0, ["no phones recognised"]
        syllables, notes = self._syllabify(phones)
        if not syllables:
            return "", 0.0, ["phones did not group into syllables"]
        words = self._snap(syllables)
        sro = normalize_sro(" ".join(words).strip())
        confidence = min(0.80, 0.26 + 0.07 * len(syllables))
        return sro, confidence, notes

    def _to_cree(self, token: str) -> str | None:
        base = token
        for mark in _STRESS_MARKS:
            base = base.replace(mark, "")
        base = base.strip()
        if not base or _DROP_TOKEN.match(base):
            return None
        if base in _IPA_TO_CREE:
            return _IPA_TO_CREE[base]
        long_vowel = base.endswith(_LONG_MARK)
        if long_vowel:
            base = base.rstrip(_LONG_MARK)
            if base in _IPA_TO_CREE:
                mapped = _IPA_TO_CREE[base]
                return {"a": "â", "ê": "ê", "e": "ê", "i": "î", "o": "ô"}.get(mapped, mapped)
        for length in (3, 2):
            for i in range(0, max(0, len(base) - length + 1)):
                chunk = base[i:i + length]
                if chunk in _IPA_TO_CREE:
                    return _IPA_TO_CREE[chunk]
        return None

    def _syllabify(self, phones: list[str]) -> tuple[list[str], list[str]]:
        notes: list[str] = []
        letters: list[tuple[str, bool]] = []
        for token in phones:
            cree = self._to_cree(token)
            if cree is None:
                notes.append(f"dropped phone {token!r}")
                continue
            for i, ch in enumerate(cree):
                letters.append((ch, ch in _VOWELS))

        syllables: list[str] = []
        pending = ""
        for ch, is_vowel in letters:
            if is_vowel:
                syllables.append(pending + ch)
                pending = ""
            else:
                if pending:
                    if syllables:
                        syllables[-1] += pending
                    pending = ch
                else:
                    pending = ch
        if pending:
            if syllables:
                syllables[-1] += pending
            else:
                syllables.append(pending)
        return [s for s in syllables if s], notes

    def _snap(self, syllables: list[str]) -> list[str]:
        import difflib

        snapped: list[str] = []
        for syllable in syllables:
            if syllable in VOCABLE_INVENTORY:
                snapped.append(syllable)
                continue
            key = _syllable_key(syllable)
            best, best_ratio = None, 0.0
            for candidate in VOCABLE_INVENTORY:
                ratio = difflib.SequenceMatcher(None, key, _syllable_key(candidate)).ratio()
                if ratio > best_ratio:
                    best, best_ratio = candidate, ratio
            if best is not None and best_ratio >= 0.70:
                snapped.append(best)
            else:
                snapped.append(syllable)

        words: list[str] = []
        buffer: list[str] = []
        for syllable in snapped:
            buffer.append(syllable)
            if len("".join(buffer)) >= 7:
                words.append("".join(buffer))
                buffer = []
        if buffer:
            words.append("".join(buffer))
        return words

def _syllable_key(syllable: str) -> str:
    match = re.match(r"^([^aeiouâêîô]*)([aeiouâêîô]+)([^aeiouâêîô]*)$", syllable)
    if not match:
        return syllable
    onset, nucleus, coda = match.groups()
    return f"{onset[:1]}|{nucleus}|{coda[:1]}"

class CreeTranscriber:
    def __init__(self, cfg: CreeASRConfig | None = None,
                 text_model: CreTextModel | None = None):
        self.cfg = cfg or CreeASRConfig()
        self._text_model = text_model
        self._asr = MMSCreeASR(self.cfg)
        self._vocables = VocableRecognizer(self.cfg.model_dir)
        self._decoder: CTCDecoder | None = None
        self._decoder_lock = threading.Lock()

    @property
    def text_model(self) -> CreTextModel:
        if self._text_model is None:
            self._text_model = load_text_model()
        return self._text_model

    def decoder(self) -> CTCDecoder:
        with self._decoder_lock:
            if self._decoder is None:
                self._decoder = CTCDecoder(self.text_model, self.cfg)
        return self._decoder

    @property
    def available(self) -> bool:
        return self._asr.load()

    def health(self) -> dict:
        return {
            "engine": "mms-1b-all + crk-script_latin + crk-script_syllabics",
            "mms": {"available": self._asr.available, "error": self._asr.load_error,
                    "adapters": list(self.cfg.adapters)},
            "vocable_model": {"available": self._vocables.available,
                              "error": self._vocables.error},
            "demucs": {"available": _DEMUCS_CACHE is not None, "error": _DEMUCS_ERROR},
            "text_model": self.text_model.stats(),
        }

    def transcribe(self, audio: np.ndarray, sr: int = SAMPLE_RATE, *,
                   isolate: str | None = None, language: str = "crk") -> CreeTranscript:
        started = time.perf_counter()
        timing: dict[str, float] = {}
        notes: list[str] = []

        y = np.asarray(audio, dtype=np.float32)
        if y.ndim > 1:
            y = y.mean(axis=1)
        if sr != SAMPLE_RATE:
            import librosa

            y = librosa.resample(y, orig_sr=sr, target_sr=SAMPLE_RATE).astype(np.float32)
            sr = SAMPLE_RATE
        duration = y.size / sr

        if not self._asr.load():
            return CreeTranscript([], duration=duration, notes=notes,
                                  timing={"error": self._asr.load_error or "unavailable"})

        mode = isolate or self.cfg.isolation
        t0 = time.perf_counter()
        vocals, method = isolate_vocals(y, sr, mode)
        timing["isolation"] = time.perf_counter() - t0
        if mode in ("auto", "demucs") and method == "off":
            notes.append("Demucs weights unavailable; transcribed the mixture directly")

        conditioned, conditioning_notes = _condition(vocals, self.cfg, sr)
        notes.extend(conditioning_notes)

        spans = find_voiced_spans(conditioned, self.cfg, sr)
        timing["segmentation"] = time.perf_counter() - t0 - timing["isolation"]
        if not spans:
            return CreeTranscript([], duration=duration, timing=timing, notes=notes)

        segments: list[TranscriptSegment] = []
        t_decode = time.perf_counter()
        for (a, b) in spans:
            clip = conditioned[int(a * sr):int(b * sr)]
            if clip.size < int(0.2 * sr):
                continue
            segment = self._transcribe_span(clip, a, b, notes)
            if segment is not None:
                segments.append(segment)
        timing["decode"] = time.perf_counter() - t_decode

        segments = _merge_adjacent(segments, self.cfg)
        timing["total"] = time.perf_counter() - started
        timing["audio_seconds"] = duration
        if duration:
            timing["realtime_factor"] = timing["total"] / duration
        return CreeTranscript(segments, duration=duration, timing=timing, notes=notes)

    def _transcribe_span(self, clip: np.ndarray, start: float, end: float,
                         notes: list[str],
                         posteriors: dict[str, np.ndarray] | None = None
                         ) -> TranscriptSegment | None:
        cfg = self.cfg
        if posteriors is None:
            try:
                posteriors = self._asr.posteriors(clip, SAMPLE_RATE)
            except Exception as exc:  # noqa: BLE001
                notes.append(f"span {start:.1f}-{end:.1f} failed: {type(exc).__name__}")
                return None

        candidates = self.candidates(posteriors, notes)
        if not candidates:
            return None
        _rank, acoustic_text, agreeing = candidates[0]
        lm = self.text_model
        acoustic_conf = text_confidence(lm, acoustic_text, bool(agreeing), cfg)

        vocable_text, vocable_conf, vocable_notes = self._vocables.transcribe(clip)
        notes.extend(vocable_notes[:2])
        vocable_conf = _vocable_confidence(lm, vocable_text, vocable_conf, cfg)

        if not acoustic_text and not vocable_text:
            return TranscriptSegment(start=start, end=end, sro="", kind="uncertain",
                                     confidence=0.0, notes=vocable_notes[:2])

        acoustic_quality = lm.text_quality(acoustic_text) if acoustic_text else -1e9
        vocable_quality = lm.text_quality(vocable_text) if vocable_text else -1e9
        use_vocable = vocable_quality > acoustic_quality + cfg.vocable_margin

        if use_vocable:
            kind = "vocable" if vocable_conf >= cfg.vocable_confidence else "uncertain"
            if kind == "vocable" and acoustic_conf >= cfg.lexical_confidence:
                kind = "mixed"
            return TranscriptSegment(start=start, end=end, sro=vocable_text, kind=kind,
                                     confidence=vocable_conf, notes=vocable_notes[:2])

        words = [w for w in acoustic_text.split(" ") if w]
        if not words:
            return TranscriptSegment(start=start, end=end, sro="", kind="uncertain",
                                     confidence=0.0, notes=vocable_notes[:2])
        kind = "cree" if acoustic_conf >= cfg.lexical_confidence else "uncertain"
        if kind == "cree" and acoustic_conf < cfg.lexical_confidence + 0.2:
            kind = "mixed"
        return TranscriptSegment(
            start=start, end=end, sro=" ".join(words), kind=kind,
            confidence=acoustic_conf,
            words=[{"word": w, "kind": "cree" if lm.is_known(w) else "legal",
                    "syllabics": to_syllabics(w), "anglicized": anglicize(w),
                    "known": lm.is_known(w)} for w in words],
            notes=(["both adapters agree"] if agreeing else [])
                  + (["low confidence"] if kind == "uncertain" else []),
        )

    def candidates(self, posteriors: dict[str, np.ndarray],
                   notes: list[str]) -> list[tuple]:
        decoder = self.decoder()
        cfg = self.cfg

        order: list[str] = []
        seen: set[str] = set()
        best_per_adapter: dict[str, str] = {}
        for adapter in cfg.adapters:
            logprobs = posteriors.get(adapter)
            if logprobs is None or logprobs.shape[0] == 0:
                continue
            pieces = self._asr.tokenizer_for(adapter)[1]
            try:
                hypotheses = decoder.decode(logprobs, pieces, n_best=cfg.n_best)
            except Exception as exc:  # noqa: BLE001
                notes.append(f"{adapter} decode failed: {type(exc).__name__}: {str(exc)[:70]}")
                continue
            if hypotheses:
                best_per_adapter[adapter] = hypotheses[0][1]
            for _score, text in hypotheses:
                if text and text not in seen:
                    seen.add(text)
                    order.append(text)

        scored: list[tuple[float, str, str]] = []
        frames = {adapter: max(1, int(logp.shape[0]))
                  for adapter, logp in posteriors.items() if logp is not None}
        for text in order:
            acoustic, used = 0.0, []
            for adapter in cfg.adapters:
                logprobs = posteriors.get(adapter)
                if logprobs is None or logprobs.shape[0] == 0:
                    continue
                pieces = self._asr.tokenizer_for(adapter)[1]
                try:
                    value = decoder.acoustic_value(logprobs, pieces, text)
                except Exception:  # noqa: BLE001
                    continue
                if value == -math.inf:
                    continue
                weight = float(cfg.adapter_weights.get(adapter, 1.0))
                acoustic += weight * value
                used.append(adapter)
            if not used:
                continue
            acoustic /= len(used)
            span_frames = sum(frames[a] for a in used) / len(used)
            rank = decoder.rank_value(text, acoustic, span_frames)
            scored.append((rank, text, "+".join(a.split("-")[-1] for a in used)))

        if not scored:
            return []
        scored.sort(key=lambda c: c[0], reverse=True)
        agreeing = (len(best_per_adapter) > 1
                    and len(set(best_per_adapter.values())) == 1)
        return [(rank, text, agreeing) for rank, text, _label in scored]

def _legal_syllable_share(lm: CreTextModel, text: str) -> float:
    syllables = [s for s in syllabify(text) if s]
    if not syllables:
        return 0.0
    legal = 0
    for syllable in syllables:
        match = re.match(r"^([^aeiouâêîô]*)([aeiouâêîô]+)([^aeiouâêîô]*)$", syllable)
        if not match:
            continue
        onset, nucleus, coda = match.groups()
        if (not onset or onset in lm.onsets) and nucleus in lm.nuclei \
                and (not coda or coda in lm.codas):
            legal += 1
    return legal / len(syllables)

def text_confidence(lm: CreTextModel, text: str, agreeing: bool,
                    cfg: CreeASRConfig) -> float:
    if not text.strip():
        return 0.0
    words = [w for w in text.split(" ") if w]
    quality = lm.text_quality(text)
    span = max(1e-6, cfg.quality_high - cfg.quality_low)
    curve = min(1.0, max(0.0, (quality - cfg.quality_low) / span))
    evidence = (sum(lm.word_quality(w) for w in words) / len(words)) if words else 0.0
    known_share = (sum(1 for w in words if lm.is_known(w)) / len(words)) if words else 0.0
    confidence = 0.56 * curve + 0.22 * evidence + 0.12 * known_share
    confidence *= 0.90 + 0.10 * _legal_syllable_share(lm, text)
    confidence *= min(1.0, sum(len(w) for w in words) / 4.0)
    if agreeing:
        confidence = min(1.0, confidence * 1.10)
    return float(max(0.0, min(1.0, confidence)))

def _vocable_confidence(lm: CreTextModel, text: str, raw: float,
                        cfg: CreeASRConfig) -> float:
    if not text.strip():
        return 0.0
    legal_share = _legal_syllable_share(lm, text)
    quality = lm.text_quality(text)
    span = max(1e-6, cfg.quality_high - cfg.quality_low)
    curve = min(1.0, max(0.0, (quality - cfg.quality_low) / span))
    return float(max(0.0, min(1.0,
        0.45 * legal_share + 0.35 * curve + 0.20 * min(1.0, raw))))

def _merge_adjacent(segments: list[TranscriptSegment], cfg: CreeASRConfig
                    ) -> list[TranscriptSegment]:
    if not segments:
        return []
    out = [segments[0]]
    for segment in segments[1:]:
        previous = out[-1]
        if (previous.kind == segment.kind and segment.start - previous.end <= cfg.max_gap_seconds
                and previous.sro and segment.sro):
            previous.end = segment.end
            previous.sro = f"{previous.sro} {segment.sro}".strip()
            previous.syllabics = to_syllabics(previous.sro)
            previous.anglicized = anglicize(previous.sro)
            previous.words = previous.words + segment.words
            previous.confidence = max(previous.confidence, segment.confidence)
        else:
            out.append(segment)
    return out

_TRANSCRIBER: CreeTranscriber | None = None
_TRANSCRIBER_LOCK = threading.Lock()


def get_transcriber(cfg: CreeASRConfig | None = None) -> CreeTranscriber:
    global _TRANSCRIBER
    with _TRANSCRIBER_LOCK:
        if _TRANSCRIBER is None:
            _TRANSCRIBER = CreeTranscriber(cfg)
    return _TRANSCRIBER

def warmup() -> CreeTranscriber:
    transcriber = get_transcriber()
    transcriber._asr.load()
    return transcriber
