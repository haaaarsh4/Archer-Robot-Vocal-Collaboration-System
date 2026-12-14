from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable

__all__ = [
    "Verdict", "language_of", "predict", "per_word", "cree_share", "cree_run",
    "is_cree", "WORD_DECIDED",
    "is_english", "normalise", "train", "save", "is_held_out", "MODEL_PATH",
    "CREE_MIN_POSTERIOR",
]

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(__file__).resolve().parent / "language_id_model.json"

NGRAM_RANGE = (2, 5)
MIN_COEF = 0.01
SENTENCE_FEATURES = 60_000
WORD_FEATURES = 30_000

WORD_DECIDED = 0.60

_SYLLABICS = re.compile(r"[\u1400-\u167F\u18B0-\u18FF]")
_LETTERS = re.compile(r"[^\W\d_]", re.UNICODE)
_WORD = re.compile(r"[^\W\d_][^\W\d_'’-]*", re.UNICODE)


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", str(text))

def normalise(text: str) -> str:
    text = _nfc(text).lower().replace("’", "'")
    text = re.sub(r"[^a-zâêîôûāēīōū' ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def _padded(text: str) -> str:
    return f" {normalise(text)} "

def _grams(text: str, ngram: tuple[int, int] = NGRAM_RANGE) -> Counter:
    padded = _padded(text)
    counts: Counter = Counter()
    for n in range(ngram[0], ngram[1] + 1):
        for i in range(len(padded) - n + 1):
            counts[padded[i:i + n]] += 1
    return counts

def _fit(padded_texts: list[str], labels: list[int], max_features: int,
         ngram: tuple[int, int] = NGRAM_RANGE, c_value: float = 4.0) -> dict:
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.linear_model import LogisticRegression

    vectoriser = CountVectorizer(
        analyzer="char",
        ngram_range=ngram,
        min_df=3,
        max_features=max_features,
        lowercase=False,
    )
    matrix = vectoriser.fit_transform(padded_texts)
    model = LogisticRegression(
        max_iter=300,
        C=c_value,
        class_weight="balanced",
        solver="liblinear",
    )
    model.fit(matrix, labels)
    names = vectoriser.get_feature_names_out()
    weights = model.coef_[0]
    return {
        "intercept": round(float(model.intercept_[0]), 5),
        "features": int(matrix.shape[1]),
        "ngram": list(ngram),
        "coef": {
            str(names[i]): round(float(weights[i]), 4)
            for i in range(len(names))
            if abs(float(weights[i])) >= MIN_COEF
        },
    }

def train(sentence_rows: Iterable[tuple[str, str]],
          word_rows: Iterable[tuple[str, str]] | None = None) -> dict:
    sentences: dict[str, str] = {}
    for text, label in sentence_rows:
        key = normalise(text)
        if key and key not in sentences:
            sentences[key] = label
    words: dict[str, str] = {}
    for text, label in (word_rows or []):
        key = normalise(text)
        if key and " " not in key and key not in words:
            words[key] = label

    def split(rows: dict[str, str]) -> tuple[list[str], list[int], int, int]:
        texts = [f" {key} " for key in rows]
        labels = [1 if rows[key] == "cr" else 0 for key in rows]
        return texts, labels, sum(labels), len(labels) - sum(labels)

    sentence_texts, sentence_labels, cr_docs, en_docs = split(sentences)
    word_texts, word_labels, word_cr, word_en = split(words)
    if not sentence_texts:
        raise ValueError("no training sentences")

    model = {
        "version": 2,
        "ngram": list(NGRAM_RANGE),
        "documents": {"cr": cr_docs, "en": en_docs,
                      "word_cr": word_cr, "word_en": word_en},
        "sentence": _fit(sentence_texts, sentence_labels, SENTENCE_FEATURES),
        "word": _fit(word_texts, word_labels, WORD_FEATURES,
                     ngram=(1, 4), c_value=2.0) if word_texts else None,
    }
    return model

def save(model: dict, path: Path | None = None) -> Path:
    path = Path(path or MODEL_PATH)
    path.write_text(json.dumps(model, ensure_ascii=False, separators=(",", ":")),
                    encoding="utf-8")
    return path

_MODEL: dict | None = None
_SUB: dict[str, dict] | None = None


def _bootstrap() -> dict | None:
    processed = ROOT / "data" / "processed"
    rows: list[tuple[str, str]] = []
    pairs = processed / "parallel_cr_en.jsonl"
    if pairs.exists():
        with pairs.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if row.get("cree"):
                    rows.append((str(row["cree"]), "cr"))
                if row.get("english"):
                    rows.append((str(row["english"]), "en"))
    corpus = processed / "cree_corpus.jsonl"
    if corpus.exists():
        with corpus.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    text = json.loads(line).get("text")
                except ValueError:
                    continue
                if text:
                    rows.append((str(text), "cr"))
    words = processed / "watkins_dictionary_pairs.jsonl"
    word_rows: list[tuple[str, str]] = []
    if words.exists():
        with words.open(encoding="utf-8") as fh:
            for line in fh:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                for key, label in (("cree", "cr"), ("english", "en")):
                    value = str(row.get(key) or "").strip()
                    if value:
                        rows.append((value, label))
                        if " " not in value:
                            word_rows.append((value, label))
    if not rows:
        return None
    model = train(rows, word_rows)
    try:
        save(model)
    except OSError:
        pass
    return model

def _load() -> dict | None:
    global _MODEL, _SUB
    if _SUB is not None:
        return _MODEL
    model = None
    if MODEL_PATH.exists():
        try:
            model = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
        except ValueError:
            model = None
    if not model or model.get("version") != 2:
        model = _bootstrap()
    _MODEL = model
    if not model:
        _SUB = {}
        return None
    sub = {}
    for name in ("sentence", "word"):
        data = model.get(name)
        if data:
            sub[name] = {
                "intercept": float(data["intercept"]),
                "coef": {str(k): float(v) for k, v in data["coef"].items()},
                "ngram": tuple(data.get("ngram", NGRAM_RANGE)),
            }
    _SUB = sub
    return model

def _posterior_cree(text: str, which: str) -> float:
    sub = _SUB or {}
    data = sub.get(which) or sub.get("sentence")
    if not data:
        return 0.5
    grams = _grams(text, data["ngram"])
    logit = data["intercept"]
    coef = data["coef"]
    for gram, count in grams.items():
        weight = coef.get(gram)
        if weight:
            logit += count * weight
    if logit >= 0:
        return 1.0 / (1.0 + math.exp(-logit))
    return math.exp(logit) / (1.0 + math.exp(logit))

def predict(text: str) -> tuple[float, float]:
    _load()
    tokens = _WORD.findall(_nfc(text))
    which = "word" if len(tokens) == 1 else "sentence"
    return _posterior_cree(text, which), cree_share(text)

@lru_cache(maxsize=2048)
def per_word(text: str) -> tuple[tuple[str, str, float], ...]:
    _load()
    out: list[tuple[str, str, float]] = []
    for match in _WORD.finditer(_nfc(text)):
        word = match.group(0)
        if _SYLLABICS.search(word):
            out.append((word, "cr", 1.0))
            continue
        if len(normalise(word)) < 3:
            out.append((word, "und", 0.0))
            continue
        p_cree = _posterior_cree(word, "word")
        confidence = max(p_cree, 1.0 - p_cree)
        if p_cree >= WORD_DECIDED:
            out.append((word, "cr", confidence))
        elif p_cree <= 1.0 - WORD_DECIDED:
            out.append((word, "en", confidence))
        else:
            out.append((word, "und", confidence))
    return tuple(out)

def cree_share(text: str) -> float:
    decided = [label for _word, label, _conf in per_word(text) if label in {"cr", "en"}]
    if not decided:
        return 0.0
    return sum(label == "cr" for label in decided) / len(decided)

def cree_run(text: str) -> int:
    best = run = 0
    for _word, label, _conf in per_word(text):
        if label == "cr":
            run += 1
            best = max(best, run)
        elif label == "en":
            run = 0
    return best

@dataclass(frozen=True)
class Verdict:
    lang: str
    confidence: float
    p_cree: float
    cree_share: float
    words: tuple[tuple[str, str, float], ...] = ()

@lru_cache(maxsize=4096)
def language_of(text: str) -> Verdict:
    text = _nfc(text)
    words = per_word(text)
    letters = len(_LETTERS.findall(text))
    syllabic = len(_SYLLABICS.findall(text))
    if not letters:
        return Verdict("und", 0.0, 0.5, 0.0, words)
    if syllabic and syllabic / max(letters, 1) >= 0.3:
        return Verdict("cr", 1.0, 1.0, 1.0, words)

    tokens = _WORD.findall(text)
    p_cree = _posterior_cree(text, "word" if len(tokens) == 1 else "sentence")
    confidence = max(p_cree, 1.0 - p_cree)
    share = cree_share(text)
    run = cree_run(text)
    cr_words = sum(1 for _w, label, _c in words if label == "cr")
    en_words = sum(1 for _w, label, _c in words if label == "en")
    if cr_words >= 2 and en_words >= 2 and run >= 2 and 0.25 <= share <= 0.95:
        return Verdict("mixed", confidence, p_cree, share, words)
    if cr_words == 0 and len(tokens) > 1:
        return Verdict("en", confidence, p_cree, share, words)
    if en_words >= 3 and cr_words <= 2 and run < 3:
        return Verdict("en", confidence, p_cree, share, words)
    return Verdict("cr" if p_cree >= 0.5 else "en", confidence, p_cree, share, words)

@lru_cache(maxsize=2048)
def is_cree(text: str) -> bool:
    verdict = language_of(text)
    return verdict.lang == "cr" or (
        verdict.lang == "mixed" and verdict.cree_share >= 0.5
    )

def is_english(text: str) -> bool:
    return language_of(text).lang == "en"

def is_held_out(text: str, of: int = 10) -> bool:
    digest = hashlib.sha1(normalise(text).encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % of == 0
