#!/usr/bin/env python3
"""English concept -> verified Plains Cree form, for the app's own lookups.

The chat app can already explain a Cree word from the project's dictionaries
(chat/cree_glossary.py). This is the other direction, and it exists for the same
reason: a model asked for the Cree word for "dog" answers with the same
confidence whether or not it knows, so the answer is read from a checked table
instead of guessed.

The table is `data/processed/common_words_cr_en.jsonl`, built by
eval/build_vocab_set.py: everyday English concepts, each mapped to a form that
the GiellaLT analyzer accepts as a citation form. It is small on purpose. A word
that is not in it gets no answer from here, and the caller says so rather than
letting the model fill the gap.

Nothing in this module calls a model.
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

__all__ = ["load", "forms_for", "answer_for", "asked_concept"]

ROOT = Path(__file__).resolve().parents[1]
GLOSSARY = ROOT / "data" / "processed" / "common_words_cr_en.jsonl"

_INDEX: dict[str, list[str]] = {}
_ALIASES: dict[str, str] = {}

# A request for the Cree word for one English concept. These are the shapes the
# panel receives; the router has already decided the message is a translation,
# so this only has to name the concept.
# Optional brackets the panel writes after "Cree": (SRO), (syllabics), (SRO/Cans).
_TAIL = r"(?:\s*\([^)]*\))?\s*[?.!]*$"
_WORD_FOR = re.compile(
    r"^\s*(?:what(?:'s|\s+is)\s+)?(?:the\s+)?(?:plains\s+)?(?:cree\s+)?"
    r"(?:word|translation)\s+for\s+(?P<word>.+?)" + _TAIL, re.I)
_MEANS = re.compile(
    r"^\s*which\s+(?:plains\s+)?cree\s+word\s+(?:means|is)\s+(?P<word>.+?)" + _TAIL, re.I)
_HOW_SAY = re.compile(
    r"^\s*how\s+(?:do|would|can)\s+(?:you|i|one)\s+say\s+(?P<word>.+?)"
    r"(?:\s+in\s+(?:plains\s+)?cree)?" + _TAIL, re.I)
_IN_CREE = re.compile(
    r"^\s*what(?:'s|\s+is)\s+(?P<word>.+?)\s+in\s+(?:plains\s+)?cree" + _TAIL, re.I)
_GIVE_ME = re.compile(
    r"^\s*(?:please\s+)?(?:give|tell)\s+me\s+(?:the\s+)?(?:plains\s+)?cree\s+"
    r"(?:word\s+)?(?:for\s+)?(?P<word>.+?)" + _TAIL, re.I)
_TRANSLATE = re.compile(
    r"^\s*(?:please\s+)?(?:translate|say|write)\s+(?P<word>.+?)\s+"
    r"(?:in|into|to)\s+(?:plains\s+)?cree" + _TAIL, re.I)

_SKIP = {"this", "that", "it", "the", "a", "an", "word", "sentence", "phrase"}


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", str(text)).strip().strip("\"'“”‘’.,!?;:").lower()


def _singular(word: str) -> str:
    """Enough English inflection for a lookup, not a stemmer."""
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("es") and len(word) > 3 and word[-3] in "sxzh":
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss") and len(word) > 3:
        return word[:-1]
    return word


def load(path: Path = GLOSSARY) -> dict[str, list[str]]:
    """The table, read once. A missing file means no lookup, not a crash."""
    global _INDEX, _ALIASES
    if _INDEX:
        return _INDEX
    index: dict[str, list[str]] = {}
    aliases: dict[str, str] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        _INDEX = {}
        return _INDEX
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        concept = _norm(row.get("concept", ""))
        forms = [_norm(f) for f in row.get("accepted", []) if str(f).strip()]
        if not concept or not forms:
            continue
        index[concept] = forms
        aliases[concept] = concept
        for alias in row.get("aliases", []) or []:
            alias = _norm(alias)
            if alias and alias != concept:
                aliases[alias] = concept
    _INDEX, _ALIASES = index, aliases
    return _INDEX


def forms_for(word: str) -> list[str]:
    """Verified Cree forms for one English word, or an empty list."""
    load()
    key = _norm(word)
    if not key:
        return []
    for candidate in (key, _singular(key)):
        if candidate in _INDEX:
            return list(_INDEX[candidate])
        concept = _ALIASES.get(candidate)
        if concept:
            return list(_INDEX[concept])
    return []


def asked_concept(message: str) -> str | None:
    """The English concept a message asks the Cree word for, if it does."""
    text = unicodedata.normalize("NFC", str(message)).strip()
    for pattern in (_WORD_FOR, _MEANS, _HOW_SAY, _IN_CREE, _GIVE_ME, _TRANSLATE):
        match = pattern.match(text)
        if not match:
            continue
        word = _norm(match.group("word").strip().strip("\"“”‘’'"))
        word = re.sub(r"^(?:the\s+)?(?:cree\s+)?(?:word|translation)\s+", "", word)
        word = re.sub(r"^(?:the|a|an)\s+", "", word)
        word = re.sub(r"\s+(?:in|into)\s+(?:plains\s+)?cree$", "", word).strip()
        if not word or word in _SKIP or len(word.split()) > 2:
            return None
        return word
    return None


def answer_for(message: str) -> tuple[str, list[str]] | None:
    """The concept and its verified forms, when the message is a lookup.

    Returns None when this is not a one-word lookup or the word is not in the
    table, so the caller can fall back to the model for real sentences.
    """
    concept = asked_concept(message)
    if not concept:
        return None
    forms = forms_for(concept)
    if not forms:
        return None
    return concept, forms


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Cree forms for a common English word")
    ap.add_argument("words", nargs="+")
    args = ap.parse_args()
    for w in args.words:
        print(f"{w:16s} {forms_for(w) or '(not in the table)'}")
