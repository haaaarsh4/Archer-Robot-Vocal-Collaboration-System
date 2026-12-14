#!/usr/bin/env python3

from __future__ import annotations

import re
import unicodedata

__all__ = [
    "SYLLABICS", "scripts_of", "foreign_scripts", "is_foreign_script",
    "normalise_syllabics", "is_noisy_syllabics", "strip_invisible",
    "FOREIGN_SCRIPT_REPLY",
]

SYLLABICS = ((0x1400, 0x167F), (0x18B0, 0x18FF))
SYLLABIC_HYPHEN = 0x1400

BLOCKS: tuple[tuple[str, int, int], ...] = (
    ("Han", 0x3400, 0x4DBF), ("Han", 0x4E00, 0x9FFF), ("Han", 0xF900, 0xFAFF),
    ("Hiragana", 0x3040, 0x309F), ("Katakana", 0x30A0, 0x30FF),
    ("Hangul", 0xAC00, 0xD7AF), ("Hangul", 0x1100, 0x11FF),
    ("Cyrillic", 0x0400, 0x04FF), ("Greek", 0x0370, 0x03FF),
    ("Arabic", 0x0600, 0x06FF), ("Hebrew", 0x0590, 0x05FF),
    ("Devanagari", 0x0900, 0x097F), ("Bengali", 0x0980, 0x09FF),
    ("Thai", 0x0E00, 0x0E7F), ("Armenian", 0x0530, 0x058F),
    ("Georgian", 0x10A0, 0x10FF), ("Ethiopic", 0x1200, 0x137F),
    ("Khmer", 0x1780, 0x17FF), ("Myanmar", 0x1000, 0x109F),
)

_INVISIBLE = re.compile("[\u200b-\u200f\u2060\ufeff\u00ad]")
_SPACE = re.compile(r"[ \t\u00a0]+")


def _is_syllabic(ch: str) -> bool:
    code = ord(ch)
    return any(lo <= code <= hi for lo, hi in SYLLABICS)

def strip_invisible(text: str) -> str:
    return _INVISIBLE.sub("", unicodedata.normalize("NFC", str(text)))

def scripts_of(text: str) -> set[str]:
    text = strip_invisible(text)
    found: set[str] = set()
    for ch in text:
        if _is_syllabic(ch):
            found.add("Cans")
            continue
        code = ord(ch)
        if ("a" <= ch.lower() <= "z") or ch in "âêîôûāēīōū'’":
            found.add("Latn")
            continue
        for name, lo, hi in BLOCKS:
            if lo <= code <= hi:
                found.add(name)
                break
    return found

def foreign_scripts(text: str) -> set[str]:
    return scripts_of(text) - {"Latn", "Cans"}

def is_foreign_script(text: str) -> bool:
    return bool(foreign_scripts(text))

def normalise_syllabics(text: str) -> str:
    text = unicodedata.normalize("NFC", str(text))
    clean = strip_invisible(text)
    if not any(_is_syllabic(ch) for ch in clean):
        return clean
    wide = re.search(r"[ \t]{2,}", clean)
    if not wide:
        return clean
    marked = re.sub(r"[ \t]{2,}", "\x00", clean)
    out: list[str] = []
    for i, ch in enumerate(marked):
        if ch in " \t":
            prev = next((c for c in reversed(out) if c not in " \t"), "")
            nxt = next((c for c in marked[i + 1:] if c not in " \t"), "")
            if _is_syllabic(prev) and _is_syllabic(nxt):
                continue
        out.append(ch)
    return " ".join(" ".join("".join(out).split("\x00")).split())

def is_noisy_syllabics(text: str) -> bool:
    raw = unicodedata.normalize("NFC", str(text))
    if strip_invisible(raw) != raw:
        return True
    if not any(_is_syllabic(ch) for ch in raw):
        return False
    return normalise_syllabics(raw) != raw

FOREIGN_SCRIPT_REPLY = (
    "I can translate between English and Plains Cree, in SRO or syllabics, but "
    "I cannot read {script} text, so I will not guess at a translation of it. "
    "Send the sentence in English or Plains Cree and I will answer that."
)
