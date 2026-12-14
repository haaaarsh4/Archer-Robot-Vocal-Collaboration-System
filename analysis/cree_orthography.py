from __future__ import annotations

import re
import unicodedata

__all__ = [
    "SRO_VOWELS", "LONG_VOWELS", "SYLLABICS_FINALS",
    "macron_to_circumflex", "circumflex_to_macron", "fold_doubled_vowels", "normalize_sro",
    "is_syllabics", "looks_like_syllabics",
    "to_syllabics", "to_sro",
    "syllabify", "syllables_to_sro",
    "anglicize", "anglicize_word", "ANGLICIZED_STYLES",
    "describe", "orthography_self_test",
]

SRO_VOWELS = ("a", "e", "i", "o")
LONG_VOWELS = {"a": "â", "e": "ê", "i": "î", "o": "ô"}

_CONSONANT_SERIES: dict[str, dict[str, str]] = {
    "c": {"a": "ᒐ", "i": "ᒋ", "o": "ᒍ", "â": "ᒑ", "ê": "ᒉ", "î": "ᒌ", "ô": "ᒎ"},
    "k": {"a": "ᑲ", "i": "ᑭ", "o": "ᑯ", "â": "ᑳ", "ê": "ᑫ", "î": "ᑮ", "ô": "ᑰ"},
    "m": {"a": "ᒪ", "i": "ᒥ", "o": "ᒧ", "â": "ᒫ", "ê": "ᒣ", "î": "ᒦ", "ô": "ᒨ"},
    "n": {"a": "ᓇ", "i": "ᓂ", "o": "ᓄ", "â": "ᓈ", "ê": "ᓀ", "î": "ᓃ", "ô": "ᓅ"},
    "p": {"a": "ᐸ", "i": "ᐱ", "o": "ᐳ", "â": "ᐹ", "ê": "ᐯ", "î": "ᐲ", "ô": "ᐴ"},
    "s": {"a": "ᓴ", "i": "ᓯ", "o": "ᓱ", "â": "ᓵ", "ê": "ᓭ", "î": "ᓰ", "ô": "ᓲ"},
    "t": {"a": "ᑕ", "i": "ᑎ", "o": "ᑐ", "â": "ᑖ", "ê": "ᑌ", "î": "ᑏ", "ô": "ᑑ"},
    "y": {"a": "ᔭ", "i": "ᔨ", "o": "ᔪ", "â": "ᔮ", "ê": "ᔦ", "î": "ᔩ", "ô": "ᔫ"},
    "w": {"a": "ᐘ", "i": "ᐏ", "o": "ᐓ", "â": "ᐚ", "ê": "ᐍ", "î": "ᐑ", "ô": "ᐕ"},
}
_W_SERIES: dict[str, dict[str, str]] = {
    "c": {"a": "ᒝ", "i": "ᒕ", "o": "ᒙ", "â": "ᒟ", "ê": "ᒓ", "î": "ᒗ", "ô": "ᒛ"},
    "k": {"a": "ᑿ", "i": "ᑷ", "o": "ᑻ", "â": "ᒁ", "ê": "ᑵ", "î": "ᑹ", "ô": "ᑽ"},
    "m": {"a": "ᒷ", "i": "ᒯ", "o": "ᒳ", "â": "ᒹ", "ê": "ᒭ", "î": "ᒱ", "ô": "ᒵ"},
    "n": {"a": "ᓌ", "i": "ᣇ", "o": "ᣋ", "â": "ᓎ", "ê": "ᓊ", "î": "ᣉ", "ô": "ᣍ"},
    "p": {"a": "ᑅ", "i": "ᐽ", "o": "ᑁ", "â": "ᑇ", "ê": "ᐻ", "î": "ᐿ", "ô": "ᑃ"},
    "s": {"a": "ᔁ", "i": "ᓹ", "o": "ᓽ", "â": "ᔃ", "ê": "ᓷ", "î": "ᓻ", "ô": "ᓿ"},
    "t": {"a": "ᑢ", "i": "ᑚ", "o": "ᑞ", "â": "ᑤ", "ê": "ᑘ", "î": "ᑜ", "ô": "ᑠ"},
    "y": {"a": "ᔺ", "i": "ᔲ", "o": "ᔶ", "â": "ᔼ", "ê": "ᔰ", "î": "ᔴ", "ô": "ᔸ"},
}
_VOWEL_GLYPHS = {"a": "ᐊ", "i": "ᐃ", "o": "ᐅ", "â": "ᐋ", "ê": "ᐁ", "î": "ᐄ", "ô": "ᐆ"}
_TH_SERIES = {"a": "ᖬ", "e": "ᖧ", "i": "ᖨ", "o": "ᖪ"}
SYLLABICS_FINALS = {
    "c": "ᐨ", "h": "ᐦ", "k": "ᐠ", "m": "ᒼ", "n": "ᐣ", "p": "ᑊ",
    "s": "ᐢ", "t": "ᐟ", "w": "ᐤ", "y": "ᕀ", "l": "ᓬ", "r": "ᕒ",
}
_FINALS_TO_SRO = {v: k for k, v in SYLLABICS_FINALS.items()}
_HK_GLYPH = "ᕽ"
_FULL_STOP = "᙮"
_DOTTED_W = "ᐧ"

_SRO_TO_CANS: dict[str, str] = {}


def _add(sro: str, cans: str) -> None:
    _SRO_TO_CANS[sro] = cans

for _c, _row in _W_SERIES.items():
    for _v, _g in _row.items():
        _add(_c + "w" + _v, _g)
for _c, _row in _CONSONANT_SERIES.items():
    for _v, _g in _row.items():
        _add(_c + _v, _g)
for _c, _row in _TH_SERIES.items():
    _add("th" + _c, _row)
for _v, _g in _VOWEL_GLYPHS.items():
    _add(_v, _g)
_add("hk", _HK_GLYPH)
for _c, _g in SYLLABICS_FINALS.items():
    _add(_c, _g)
_add(".", _FULL_STOP)
_add("e", _VOWEL_GLYPHS["ê"])

_SRO_KEYS_BY_LENGTH = sorted(_SRO_TO_CANS, key=len, reverse=True)

_CANS_TO_SRO: dict[str, str] = {}
for _sro, _cans in _SRO_TO_CANS.items():
    if len(_cans) == 1 and _sro not in ("e",):
        _CANS_TO_SRO.setdefault(_cans, _sro)
_COMPOSED_W: dict[str, str] = {}
_COMPOSED_W_SRO: dict[str, str] = {}
for _c, _row in _CONSONANT_SERIES.items():
    for _v, _g in _row.items():
        _COMPOSED_W[_g] = _c + "w" + _v
        _COMPOSED_W_SRO[_c + _v] = _c + "w" + _v
for _v, _g in _VOWEL_GLYPHS.items():
    _COMPOSED_W[_g] = "w" + _v
    _COMPOSED_W_SRO[_v] = "w" + _v

def macron_to_circumflex(text: str) -> str:
    return text.translate(str.maketrans({"ā": "â", "ē": "ê", "ī": "î", "ō": "ô",
                                        "Ā": "Â", "Ē": "Ê", "Ī": "Î", "Ō": "Ô"}))

def circumflex_to_macron(text: str) -> str:
    return text.translate(str.maketrans({"â": "ā", "ê": "ē", "î": "ī", "ô": "ō",
                                        "Â": "Ā", "Ê": "Ē", "Î": "Ī", "Ô": "Ō"}))

_DOUBLED_TO_LONG = {"aa": "â", "ii": "î", "oo": "ô", "uu": "ô"}


def fold_doubled_vowels(text: str, ee: str = "ê") -> str:
    text = str(text)
    text = re.sub(r"aa|ii|oo|uu", lambda m: _DOUBLED_TO_LONG[m.group(0)], text)
    return re.sub(r"ee", "ê" if ee != "î" else "î", text)

def normalize_sro(text: str, *, fold_doubled: bool = False, ee: str = "ê") -> str:
    text = unicodedata.normalize("NFC", str(text))
    if fold_doubled:
        text = fold_doubled_vowels(text, ee=ee)
    text = macron_to_circumflex(text)
    text = text.replace("|", " ").replace("\u2010", "-").replace("\u2014", "-")
    return re.sub(r"\s+", " ", text).strip().lower()

_SYLLABICS_RANGE = ((0x1400, 0x167F), (0x18B0, 0x18FF))


def is_syllabics(ch: str) -> bool:
    cp = ord(ch)
    return any(lo <= cp <= hi for lo, hi in _SYLLABICS_RANGE)

def looks_like_syllabics(text: str) -> bool:
    return any(is_syllabics(ch) for ch in str(text))

def to_syllabics(sro: str) -> str:
    text = normalize_sro(sro)
    text = text.replace("e", "ê")
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        for size in (3, 2, 1):
            chunk = text[i:i + size]
            if len(chunk) == size and chunk in _SRO_TO_CANS:
                out.append(_SRO_TO_CANS[chunk])
                i += size
                break
        else:
            out.append(text[i])
            i += 1
    return "".join(out)

def to_sro(syllabics: str, long_vowels: str = "circumflex") -> str:
    text = unicodedata.normalize("NFC", str(syllabics))
    out: list[str] = []
    last_glyph: str | None = None
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == _DOTTED_W:
            if last_glyph is not None:
                out[-1] = _COMPOSED_W.get(last_glyph, out[-1] + "w")
                last_glyph = None
            else:
                out.append("w")
            i += 1
            continue
        last_glyph = None
        if ch in _CANS_TO_SRO:
            out.append(_CANS_TO_SRO[ch])
            last_glyph = ch
        elif ch in _FINALS_TO_SRO:
            out.append(_FINALS_TO_SRO[ch])
        elif ch == _HK_GLYPH:
            out.append("hk")
        elif ch == _FULL_STOP:
            out.append(".")
        else:
            out.append(ch)
        i += 1
    text = "".join(out)
    if long_vowels == "macron":
        text = circumflex_to_macron(text)
    return text

_VOWEL_CHARS = set("aeiouâêîô")
_LONG_CHARS = set("âêîô")
_CONSONANTS = set("ckmnstpwyhlr") | {"th", "hk"}


def syllabify(sro: str) -> list[str]:
    text = normalize_sro(sro).replace("e", "ê")
    syllables: list[str] = []
    onset = ""

    def _consonant(tok: str) -> None:
        nonlocal onset
        if onset:
            if syllables:
                syllables[-1] += onset
            else:
                syllables.append(onset)
        onset = tok

    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in _VOWEL_CHARS:
            syllables.append(onset + ch)
            onset = ""
            i += 1
            continue
        if ch == "w" and i + 1 < n and text[i + 1] in _VOWEL_CHARS and onset:
            onset += "w"
            i += 1
            continue
        if ch == "h" and i + 1 < n and text[i + 1] == "k":
            if syllables:
                syllables[-1] += "hk"
            elif onset:
                onset += "hk"
            else:
                onset = "hk"
            i += 2
            continue
        if text.startswith("th", i):
            _consonant("th")
            i += 2
            continue
        _consonant(ch)
        i += 1
    if onset:
        if syllables:
            syllables[-1] += onset
        else:
            syllables.append(onset)
    return [s for s in syllables if s]

def syllables_to_sro(syllables: list[str]) -> str:
    return "".join(syllables)

ANGLICIZED_STYLES = ("syllables", "plain")

_RESPELL = {
    "â": "aa", "ê": "ay", "î": "ee", "ô": "oo",
    "a": "a", "e": "ay", "i": "i", "o": "o",
    "c": "ts", "k": "k", "m": "m", "n": "n", "p": "p",
    "s": "s", "t": "t", "w": "w", "y": "y",
    "h": "h", "l": "l", "r": "r", "th": "th",
}
_FINAL_RESPELL = {"c": "ts", "h": "h", "k": "k", "m": "m", "n": "n", "p": "p",
                  "s": "s", "t": "t", "w": "w", "y": "y", "l": "l", "r": "r"}

def _respell_xs(text: str) -> str:
    out: list[str] = []
    i = 0
    while i < len(text):
        pair = text[i:i + 2]
        if pair in _RESPELL:
            out.append(_RESPELL[pair])
            i += 2
            continue
        ch = text[i]
        out.append(_RESPELL.get(ch, ch))
        i += 1
    return "".join(out)

def anglicize_word(sro: str, *, style: str = "syllables", keep_source: bool = False,
                   separator: str = "-") -> str:
    word = normalize_sro(sro)
    if not word:
        return ""
    if looks_like_syllabics(word):
        word = to_sro(word)
    parts = syllabify(word)
    if not parts:
        return word
    spelled = []
    for part in parts:
        body = _respell_xs(part)
        if part and part[0] not in _VOWEL_CHARS and not any(c in _VOWEL_CHARS for c in part):
            body = body + "a" if body.endswith(("k", "t", "p", "ts")) else body
        spelled.append(body)
    text = separator.join(spelled) if style == "syllables" else "".join(spelled)
    if keep_source:
        text = f"{text} ({word})"
    return text

def anglicize(text: str, *, style: str = "syllables", keep_source: bool = False) -> str:
    line = normalize_sro(text)
    if looks_like_syllabics(line):
        line = to_sro(line)
    out = []
    for token in line.split(" "):
        if not token:
            continue
        core = "".join(ch for ch in token if ch.isalpha() or ch in "âêîô")
        tail = token[len(core):] if core and token.startswith(core) else ""
        if not core:
            out.append(token)
            continue
        out.append(anglicize_word(core, style=style, keep_source=False) + tail)
    result = " ".join(out)
    if keep_source:
        result = f"{result} ({line})"
    return result

def describe(text: str) -> dict:
    sro = normalize_sro(text)
    if looks_like_syllabics(sro):
        sro = to_sro(sro)
    cans = to_syllabics(sro)
    return {
        "sro": sro,
        "syllabics": cans,
        "anglicized": anglicize(sro),
        "syllables": _phrase_syllables(sro),
    }

def _phrase_syllables(sro: str) -> list[str]:
    import re

    syllables: list[str] = []
    for word in re.split(r"[\s,.;:!?\"“”()\[\]{}]+", sro):
        for part in re.split(r"[-/]+", word):
            syllables.extend(syllabify(part))
    return syllables

def orthography_self_test(verbose: bool = False) -> dict:
    import pathlib

    failures: list[str] = []

    def check(label: str, got, want) -> None:
        if got != want:
            failures.append(f"{label}: got {got!r}, expected {want!r}")
        elif verbose:
            print(f"  [ok] {label}: {got!r}")

    check("itwêwina test case", to_syllabics("atim"), "ᐊᑎᒼ")
    check("tânisi", to_syllabics("tânisi"), "ᑖᓂᓯ")
    check("tânisi round trip", to_sro("ᑖᓂᓯ"), "tânisi")
    check("dotted w-series", to_sro("ᑲᐧ"), "kwa")
    check("precomposed w-series", to_sro("ᑿ"), "kwa")
    check("hk final", to_syllabics("ohk"), "ᐅᕽ")
    check("nêhiyawêwin", to_syllabics("nêhiyawêwin"), "ᓀᐦᐃᔭᐍᐏᐣ")
    check("macron input", to_syllabics("tānisi"), "ᑖᓂᓯ")
    check("syllables tânisi", syllabify("tânisi"), ["tâ", "ni", "si"])
    check("syllables nêhiyawêwin", syllabify("nêhiyawêwin"),
          ["nê", "hi", "ya", "wê", "win"])
    check("syllables atim", syllabify("atim"), ["a", "tim"])
    check("anglicized tânisi", anglicize_word("tânisi"), "taa-ni-si")
    check("anglicized nêhiyawêwin", anglicize_word("nêhiyawêwin"),
          "nay-hi-ya-way-win")
    check("anglicized mîkis", anglicize_word("mîkis"), "mee-kis")
    check("anglicized cîmân", anglicize_word("cîmân"), "tsee-maan")

    root = pathlib.Path(__file__).resolve().parent.parent / "data" / "PlainsCree"
    canonical: set[str] = set()
    doubled: set[str] = set()
    non_cree = set("bdfgjquvxz")
    if root.is_dir():
        for path in sorted(root.rglob("*_cr.txt")):
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                for token in normalize_sro(line).split(" "):
                    core = "".join(ch for ch in token if ch.isalpha() or ch in "âêîô")
                    if not core or looks_like_syllabics(core):
                        continue
                    if non_cree & set(core):
                        continue
                    (doubled if re.search(r"aa|ee|ii|oo|uu", core) else canonical).add(core)
    def mod_e(word: str) -> str:
        return word.replace("e", "ê")

    round_trip_bad = 0
    strict_syllabics_bad = 0
    syllable_bad = 0
    for word in sorted(canonical):
        cans = to_syllabics(word)
        if to_syllabics(to_sro(cans)) != cans:
            strict_syllabics_bad += 1
            if strict_syllabics_bad <= 5:
                failures.append(f"syllabics round trip {cans!r} -> {to_sro(cans)!r} -> "
                                f"{to_syllabics(to_sro(cans))!r}")
        back = to_sro(cans)
        if back != word and mod_e(word) != back:
            round_trip_bad += 1
            if round_trip_bad <= 5:
                failures.append(f"round trip {word!r} -> {cans!r} -> {back!r}")
        if "ch" in word:
            continue
        word_syllables = syllabify(word)
        if any(not any(c in _VOWEL_CHARS for c in part) for part in word_syllables):
            continue
        gly_count = sum(1 for ch in cans
                        if is_syllabics(ch) and ch not in _FINALS_TO_SRO
                        and ch not in (_HK_GLYPH, _DOTTED_W, _FULL_STOP))
        if gly_count != len(syllabify(word)):
            syllable_bad += 1
            if syllable_bad <= 5:
                failures.append(
                    f"syllable count {word!r}: syllabify gives {len(syllabify(word))} "
                    f"({syllabify(word)}), syllabics use {gly_count} ({cans})")
    return {
        "words_checked": len(canonical),
        "doubled_vowel_words": len(doubled),
        "round_trip_failures": round_trip_bad,
        "syllabics_round_trip_failures": strict_syllabics_bad,
        "syllable_count_failures": syllable_bad,
        "failures": failures,
    }

if __name__ == "__main__":  # pragma: no cover
    report = orthography_self_test(verbose=True)
    print(f"\ncorpus words checked: {report['words_checked']} "
          f"(+{report['doubled_vowel_words']} in the doubled-vowel convention)")
    print(f"SRO round-trip failures: {report['round_trip_failures']}")
    print(f"syllabics round-trip failures: {report['syllabics_round_trip_failures']}")
    print(f"syllable-count mismatches: {report['syllable_count_failures']}")
    for f in report["failures"]:
        print(f"  [FAIL] {f}")
    raise SystemExit(1 if report["failures"] else 0)
