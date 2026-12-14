from __future__ import annotations

import glob
import json
import math
import os
import pathlib
import re
import unicodedata
from collections import Counter, defaultdict

from analysis.cree_orthography import (
    fold_doubled_vowels,
    is_syllabics,
    looks_like_syllabics,
    normalize_sro,
    syllabify,
    to_sro,
)

__all__ = [
    "CreTextModel", "WORD_BOUNDARY", "load_text_model", "build_text_model",
    "CREE_LETTERS", "cree_letters_only", "text_model_path",
]

_HERE = pathlib.Path(__file__).resolve().parent
_ROOT = _HERE.parent
_LM_DIR = _ROOT / "data" / "models" / "cree" / "lm"
_MODEL_PATH = _LM_DIR / "cre_text_model.json"

CREE_LETTERS = set("ptkcsmnhwy" "lr" "aeio" "âêîô")

_CORPUS_GLOBS = (
    "data/PlainsCree/**/*_cr.txt",
    "data/PlainsCree/**/*_syllabics.txt",
)

_LEXICON_GLOBS = (
    "data/models/cree/lm/lexicon*.txt",
)

WORD_BOUNDARY = " "


def text_model_path() -> pathlib.Path:
    return _MODEL_PATH

def cree_letters_only(word: str) -> bool:
    if not word:
        return False
    return all(ch in CREE_LETTERS for ch in word)

def _tokens_from_line(line: str, fold_doubled: bool) -> list[str]:
    line = str(line).strip()
    if not line:
        return []
    if looks_like_syllabics(line):
        line = to_sro(line)
    line = normalize_sro(line, fold_doubled=fold_doubled)
    out: list[str] = []
    for token in line.split(" "):
        core = "".join(ch for ch in token if ch in CREE_LETTERS or ch.isalpha() or ch in "âêîô")
        if not core:
            continue
        if not cree_letters_only(core):
            continue
        if len(core) < 2:
            continue
        out.append(core)
    return out

def read_corpus(root: pathlib.Path | None = None,
                extra_globs: tuple[str, ...] = _LEXICON_GLOBS) -> tuple[Counter, dict]:
    root = root or _ROOT
    counts: Counter = Counter()
    doubled_words: set[str] = set()
    sources: dict[str, dict] = {}

    files: list[pathlib.Path] = []
    for pattern in _CORPUS_GLOBS:
        files.extend(sorted(root.glob(pattern)))
    for pattern in extra_globs:
        files.extend(sorted(root.glob(pattern)))

    for path in files:
        name = path.name
        if "_en" in name:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        is_lexicon = "lexicon" in name
        tokens: list[str] = []
        for line in text.splitlines():
            if is_lexicon:
                line = normalize_sro(line)
                core = "".join(ch for ch in line if ch in CREE_LETTERS)
                if core and cree_letters_only(core) and len(core) > 1:
                    tokens.append(core)
                    if re.search(r"aa|ee|ii|oo|uu", core):
                        doubled_words.add(core)
                continue
            fold = bool(re.search(r"aa|ee|ii|oo|uu", line))
            toks = _tokens_from_line(line, fold_doubled=fold)
            if fold:
                for t in toks:
                    if re.search(r"aa|ee|ii|oo|uu", t):
                        doubled_words.add(t)
            tokens.extend(toks)
        for t in tokens:
            counts[t] += 1
        rel = str(path.relative_to(root)) if path.is_relative_to(root) else str(path)
        key = os.path.dirname(rel) or rel
        entry = sources.setdefault(key, {"files": 0, "tokens": 0})
        entry["files"] += 1
        entry["tokens"] += len(tokens)

    report = {
        "files": len(files),
        "tokens": sum(counts.values()),
        "types": len(counts),
        "doubled_vowel_types": len(doubled_words),
        "sources": dict(sorted(sources.items())),
    }
    return counts, report

def _syllable_parts(syllable: str) -> tuple[str, str, str] | None:
    m = re.match(r"^([^aeiouâêîô]*)([aeiouâêîô]+)([^aeiouâêîô]*)$", syllable)
    if not m:
        return None
    onset, nucleus, coda = m.group(1), m.group(2), m.group(3)
    if not nucleus:
        return None
    return onset, nucleus, coda

class CreTextModel:
    def __init__(self, words: dict[str, int], char_ctx: dict[str, dict[str, int]],
                 report: dict | None = None, order: int = 6, discount: float = 0.75):
        self.words = words
        self.order = order
        self.discount = discount
        self.report = report or {}
        self._char_ctx = char_ctx
        self._ctx_total: dict[str, int] = {}
        self._ctx_types: dict[str, int] = {}
        for ctx, row in self._char_ctx.items():
            self._ctx_total[ctx] = sum(row.values())
            self._ctx_types[ctx] = len(row)
        self._accepted_vocab = set(CREE_LETTERS) | {"▲"}
        self._uni_total = 0
        self._uni_counts: dict[str, int] = {}
        for row in self._char_ctx.get("", {}).items():
            self._uni_counts[row[0]] = row[1]
            self._uni_total += row[1]

        self.total_words = sum(words.values())
        self._word_alpha = 0.35
        self._word_denom = self.total_words + self._word_alpha * max(1, len(words))

        onsets: Counter = Counter()
        codas: Counter = Counter()
        nuclei: Counter = Counter()
        for word, count in words.items():
            for syl in syllabify(word):
                parts = _syllable_parts(syl)
                if parts is None:
                    continue
                o, n, c = parts
                onsets[o] += count
                nuclei[n] += count
                codas[c] += count
        self.onsets = dict(onsets)
        self.nuclei = dict(nuclei)
        self.codas = dict(codas)
        self._max_onset = max((len(o) for o in onsets), default=3)
        self._max_coda = max((len(c) for c in codas), default=3)
        self._prob_cache: dict[str, dict[str, float]] = {}
        self._word_logprob_cache: dict[str, float] = {}

        self.char_baseline = self._entropy(self._char_ctx.get("", {}))
        self.syllable_baseline = (self._entropy(onsets) + self._entropy(nuclei)
                                  + self._entropy(codas))

    @staticmethod
    def _entropy(counts: dict[str, int]) -> float:
        total = sum(counts.values())
        if total <= 0:
            return 0.0
        out = 0.0
        for count in counts.values():
            if count <= 0:
                continue
            p = count / total
            out += p * math.log(p)
        return out

    def is_known(self, word: str) -> bool:
        return word in self.words

    def word_count(self, word: str) -> int:
        return self.words.get(word, 0)

    def word_logprob(self, word: str) -> float:
        if word in self._word_logprob_cache:
            return self._word_logprob_cache[word]
        c = self.words.get(word, 0)
        if c:
            val = math.log((c + self._word_alpha) / self._word_denom)
        else:
            val = math.log(self._word_alpha / self._word_denom)
        self._word_logprob_cache[word] = val
        return val

    @property
    def unknown_word_logprob(self) -> float:
        return math.log(self._word_alpha / self._word_denom)

    def is_legal_word(self, word: str) -> bool:
        if not word or not cree_letters_only(word):
            return False
        syllables = syllabify(word)
        if not syllables:
            return False
        for syl in syllables:
            parts = _syllable_parts(syl)
            if parts is None:
                return False
            onset, nucleus, coda = parts
            if onset not in self.onsets and onset:
                return False
            if nucleus not in self.nuclei:
                return False
            if coda not in self.codas and coda:
                return False
        return True

    def syllable_baseline_of(self, word: str) -> float:
        return self.syllable_baseline * len(syllabify(word))

    def phonotactic_relative(self, word: str) -> float:
        return self.phonotactic_score(word) - self.syllable_baseline_of(word)

    def phonotactic_score(self, word: str) -> float:
        if not word:
            return -20.0
        total_o = sum(self.onsets.values()) or 1
        total_n = sum(self.nuclei.values()) or 1
        total_c = sum(self.codas.values()) or 1
        out = 0.0
        syllables = syllabify(word)
        for syl in syllables:
            parts = _syllable_parts(syl)
            if parts is None:
                out += -8.0
                continue
            onset, nucleus, coda = parts
            out += math.log(max(self.onsets.get(onset, 0), 0.5) / (total_o + 1.0))
            out += math.log(max(self.nuclei.get(nucleus, 0), 0.5) / (total_n + 1.0))
            out += math.log(max(self.codas.get(coda, 0), 0.5) / (total_c + 1.0))
        return out if syllables else -20.0

    def phonotactic_logprob(self, word: str) -> float:
        syllables = syllabify(word)
        if not syllables:
            return -20.0
        return self.phonotactic_score(word) / len(syllables)

    def row(self, history: str) -> dict[str, float]:
        cached = self._prob_cache.get(history)
        if cached is None:
            cached = self._compute_prob_row(history)
            if len(self._prob_cache) > 40000:
                self._prob_cache.clear()
            self._prob_cache[history] = cached
        return cached

    def char_logprob(self, history: str, ch: str) -> float:
        return self.row(history).get(ch, self._floor)

    def text_quality(self, text: str) -> float:
        total = 0.0
        count = 0
        history = ""
        for ch in text.lower():
            if not ch.isalpha():
                history = ""
                continue
            total += self.char_logprob(history, ch)
            count += 1
            history += ch
        if not count:
            return self._floor
        return total / count

    def repetition_ratio(self, text: str, n: int = 6) -> float:
        letters = "".join(ch for ch in text.lower() if ch.isalpha())
        if len(letters) < n:
            return 0.0
        grams = [letters[i:i + n] for i in range(len(letters) - n + 1)]
        if not grams:
            return 0.0
        return 1.0 - len(set(grams)) / len(grams)

    def word_quality(self, word: str) -> float:
        if not word:
            return 0.0
        count = self.words.get(word, 0)
        if count:
            return min(1.0, 0.55 + 0.45 * (math.log1p(count) / math.log1p(150)))
        if self.is_legal_word(word):
            return 0.42
        quality = self.text_quality(word)
        if quality > -3.0:
            return 0.22 * min(1.0, (quality + 3.0) / 1.5)
        return 0.0

    def char_logprob_vector(self, history: str, vocab: list[str]) -> list[float]:
        row = self.row(history)
        return [row.get(ch, self._floor) for ch in vocab]

    @property
    def _floor(self) -> float:
        return math.log(self._word_alpha / (self._uni_total + 1.0))

    def _compute_prob_row(self, history: str) -> dict[str, float]:
        max_order = self.order
        hist = history
        total1 = self._ctx_total.get("", 0) or 1
        types1 = self._ctx_types.get("", 0) or 1
        base: dict[str, float] = {}
        for ch, c in self._char_ctx.get("", {}).items():
            base[ch] = max(c - self.discount, 0.0) / total1
        seen1 = sum(base.values())
        uniform = max(0.0, 1.0 - seen1) / max(1, len(CREE_LETTERS))
        lower: dict[str, float] = dict(base)
        for ch in CREE_LETTERS:
            lower[ch] = lower.get(ch, 0.0) + uniform

        for k in range(2, max_order + 1):
            padded = "^" * max(0, (k - 1) - len(hist)) + hist
            ctx = padded[-(k - 1):]
            row = self._char_ctx.get(ctx)
            if not row:
                continue
            n = self._ctx_total.get(ctx, 0) or 1
            ntypes = self._ctx_types.get(ctx, 0)
            lam = min(0.99, self.discount * ntypes / n)
            cur: dict[str, float] = {}
            for ch, c in row.items():
                cur[ch] = max(c - self.discount, 0.0) / n
            for ch, p in lower.items():
                cur[ch] = cur.get(ch, 0.0) + lam * p
            lower = cur
        floor = self._floor
        return {ch: max(math.log(p), floor) if p > 0 else floor for ch, p in lower.items()}

    def stats(self) -> dict:
        return {
            "words": len(self.words),
            "word_tokens": self.total_words,
            "char_contexts": len(self._char_ctx),
            "order": self.order,
            "onsets": len(self.onsets),
            "nuclei": len(self.nuclei),
            "codas": len(self.codas),
            **{k: v for k, v in self.report.items() if k != "sources"},
        }

    def to_json(self) -> dict:
        return {
            "meta": {
                "order": self.order,
                "discount": self.discount,
                "report": self.report,
                "stats": self.stats(),
            },
            "words": self.words,
            "char_ctx": self._char_ctx,
        }

    @classmethod
    def from_json(cls, payload: dict) -> "CreTextModel":
        meta = payload.get("meta", {})
        return cls(payload["words"], payload["char_ctx"],
                   report=meta.get("report", {}),
                   order=meta.get("order", 6),
                   discount=meta.get("discount", 0.75))

def _build_char_ngrams(words: Counter, order: int) -> dict[str, dict[str, int]]:
    ctx: dict[str, dict[str, int]] = {}
    for word, count in words.items():
        padded = "^" * (order - 1) + word + "$"
        for i in range(order - 1, len(padded)):
            ch = padded[i]
            for k in range(1, order + 1):
                hist = padded[max(0, i - (k - 1)):i]
                row = ctx.setdefault(hist, {})
                row[ch] = row.get(ch, 0) + count
    return ctx

def build_text_model(root: pathlib.Path | None = None, *,
                     order: int = 6, save: bool = True) -> CreTextModel:
    counts, report = read_corpus(root)
    char_ctx = _build_char_ngrams(counts, order)
    model = CreTextModel(dict(counts), char_ctx, report=report, order=order)
    if save:
        _MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = _MODEL_PATH.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(model.to_json(), f, ensure_ascii=False)
        tmp.replace(_MODEL_PATH)
    return model

def load_text_model(path: pathlib.Path | None = None, *, rebuild_if_missing: bool = True,
                    rebuild_if_stale: bool = True) -> CreTextModel:
    path = path or _MODEL_PATH
    if path.exists():
        stale = False
        if rebuild_if_stale:
            try:
                newest = max(
                    (p.stat().st_mtime for pattern in _CORPUS_GLOBS
                     for p in _ROOT.glob(pattern)), default=0.0)
                stale = newest > path.stat().st_mtime
            except OSError:
                stale = False
        if not stale:
            with open(path, encoding="utf-8") as f:
                return CreTextModel.from_json(json.load(f))
    if not rebuild_if_missing:
        raise FileNotFoundError(f"no Cree text model at {path}")
    return build_text_model(save=True)

if __name__ == "__main__":  # pragma: no cover
    import time
    t0 = time.time()
    model = build_text_model()
    print(f"built in {time.time() - t0:.1f}s")
    for k, v in model.stats().items():
        print(f"  {k}: {v}")
    print("\ntop words:", model.words and sorted(model.words.items(), key=lambda kv: -kv[1])[:12])
    for probe in ["tânisi", "nêhiyawêwin", "kwestion", "thōse", "machmate", "ohoho"]:
        print(f"  {probe!r}: known={model.is_known(probe)} legal={model.is_legal_word(probe)} "
              f"word_lp={model.word_logprob(probe):.2f}")
