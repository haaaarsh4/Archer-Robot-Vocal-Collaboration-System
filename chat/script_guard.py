#!/usr/bin/env python3
"""Which writing system is this, and can the pipeline read it?

The chat app handles three scripts: English/Latin, Plains Cree in SRO (Latin with
long-vowel marks) and Plains Cree in syllabics. Anything else is not a smaller
version of the same problem. Asked to translate a Chinese or Russian sentence,
the model does not refuse: it produces a Cree-looking string that has no relation
to the input, and nothing downstream can tell. The reader cannot either.

So the script is decided before the model is called, from Unicode ranges rather
than from a list of words. A message whose payload is in a script the app does
not read is answered with that fact.

Syllabics arrive noisy in practice. People space the characters out (`ᐊ ᑎ ᒼ`),
paste them with zero-width joiners, or mix syllabics with SRO in one line. The
normaliser here is what keeps those from looking like foreign text: spacing
between syllabic characters is removed, and the result is re-tested.
"""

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

# The blocks that matter for this app: a message in one of these is not English
# and not Cree. Kept as ranges so a new character in the block is covered.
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
    """The writing systems present in `text`, by Unicode block."""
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
    """Scripts in `text` that the app cannot read. Latin and syllabics are not."""
    return scripts_of(text) - {"Latn", "Cans"}


def is_foreign_script(text: str) -> bool:
    return bool(foreign_scripts(text))


def normalise_syllabics(text: str) -> str:
    """Undo spacing and joiners inside syllabic writing, without merging words.

    Two noisy shapes are recoverable and one is not:

    * invisible characters (ZWSP, ZWJ, BOM) from a copy and paste: removed.
    * syllabics spaced out character by character while word boundaries are
      wider than one space (the shape a display produces): the single spaces
      inside a word are removed and the wider gap becomes one space.
    * uniform one-space-between-every-syllable: a word boundary and an
      intra-word space are then the same character, so the boundaries cannot be
      recovered from the text alone and it is deliberately left untouched. The
      earlier version joined every space and turned `atim pimipahtâw` into
      `atimpimipahtâw`, which is worse than the noise.
    """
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
    """Syllabics carrying invisible joiners or recoverable wide spacing."""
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
