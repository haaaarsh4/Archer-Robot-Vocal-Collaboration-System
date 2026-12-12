# The attested vocabulary, and the decoder that cannot leave it.
#
# A model that composes plausible-looking Cree is the failure that matters most
# for a language with this few speakers: `nêhiyawwiêrr` is not a misspelling of
# nêhiyawêwin that a reader can correct, it is a word that does not exist, and a
# learner has no way to tell it from one that does.
#
# Asking the model not to do it, and retrying with the offending strings banned,
# was measured here: 8 of 40 sentences came out clean, and after four retries
# with 100 banned forms it reached 11. A prompt cannot constrain a vocabulary.
#
# So the constraint is in the decoder. Every token in the vocabulary is
# classified once by what it would do to the word being written: continue it,
# end it, or start a new one. At each step only tokens whose result is a prefix
# of an attested word, or an attested word followed by a boundary, are allowed
# to receive probability. A word that is in neither the lexicon nor the corpus
# is then not merely unlikely; it is unreachable.
#
# What counts as attested is deliberately generous and entirely real: the 57,579
# lexicon forms, the word forms of the 63k-sentence corpus, and the analysed
# Ahenakew-Wolfart and Bloomfield inventories. The reference translations score
# 0.86 against that set, so it is stricter than human usage, not looser.

import re as _re

ATTESTED_MIN_LEN = 2
_WORD_RUN = _re.compile(r"[a-zâêîô'\-]+")
_SRO_WORD = _re.compile(r"[^\W\d_]+")


def attested_vocabulary() -> frozenset[str]:
    """Every word form this run can prove someone has written."""
    words: set[str] = set()
    lex = jload(PROC / "lexicon.json") if (PROC / "lexicon.json").exists() else {}
    for word in lex:
        word = normalize_sro(word)
        if ATTESTED_MIN_LEN <= len(word) <= 40 and _WORD_RUN.fullmatch(word):
            words.add(word)
    for split in ("train", "dev"):
        path = PROC / f"lm_{split}.jsonl"
        if not path.exists():
            continue
        for row in read_jsonl(path):
            for word in _WORD_RUN.findall(normalize_sro(row["text"])):
                if ATTESTED_MIN_LEN <= len(word) <= 40:
                    words.add(word)
    return frozenset(words)


ATTESTED = attested_vocabulary()
ATTESTED_PREFIXES = frozenset(
    word[:i] for word in ATTESTED for i in range(1, len(word) + 1)
) | frozenset({""})


def _byte_decoder() -> dict[str, int]:
    """The inverse of the byte-to-unicode map a ByteLevel tokenizer uses.

    A token's string is not its text: `Ãª` is the two bytes of `ê`, and
    `tok.decode([id])` on such a token returns a replacement character because
    the sequence is only complete in context. Classifying tokens by what
    `decode` returns silently turned every accented token into "no letters",
    which made the mask permissive exactly where Cree lives.
    """
    bs = (list(range(ord("!"), ord("~") + 1))
          + list(range(ord("¡"), ord("¬") + 1))
          + list(range(ord("®"), ord("ÿ") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def unattested_words(text: str) -> list[str]:
    """The words in `text` that no source in this run attests.

    Syllabics are converted first: an answer written in syllabics is the same
    words, and scoring it as invention because of the script would be wrong.
    """
    out: list[str] = []
    text = to_sro(text) if looks_like_syllabics(text) else text
    for word in _SRO_WORD.findall(normalize_sro(text)):
        if word not in ATTESTED:
            out.append(word)
    return out


class _TokenTable:
    """What each token does to the word it lands in, decided once.

    A token is a run of characters, not a word: `" mistahi"` starts a word,
    `"kî"` continues one, `"âc"` can end one. Walking every token against the
    trie on every decoding step is far too slow, so each token is reduced to
    the one question that depends on the current suffix: does `suffix + text`
    stay inside the vocabulary? Everything after the token's first word
    boundary is checked against the vocabulary by itself, with no suffix, and
    that answer is static.
    """

    @staticmethod
    def _usable(runs: list[str], ends_open: bool) -> bool:
        """Is this token's fixed part (everything but a leading word run) real?

        Middle runs are followed by a boundary, so they have to be complete
        words. The last run may be cut short by the end of the token, in which
        case only being a prefix of a real word is required.
        """
        if not runs:
            return True
        if not all(run in ATTESTED for run in runs[:-1]):
            return False
        last = runs[-1]
        return last in ATTESTED_PREFIXES if ends_open else last in ATTESTED

    @staticmethod
    def token_texts(tok) -> list[str | None]:
        """The text each token writes, or None when it cannot be known alone.

        Added tokens carry their string directly. Base tokens carry the
        ByteLevel form, which is turned back into bytes here; a token holding
        half of a multi-byte character has no text of its own, and is marked
        unusable rather than guessed at, because guessing is what removes the
        guarantee.
        """
        info = jload(PROC / "new_tokens.json")
        start = int(info["new_token_start"])
        added = set(range(start, start + len(info["tokens"])))
        specials = set(getattr(tok, "all_special_ids", []) or [])
        rev = _byte_decoder()
        out: list[str | None] = []
        for i in range(len(tok)):
            if i in specials:
                out.append("")
                continue
            piece = tok.convert_ids_to_tokens(i)
            if i in added:
                out.append(piece)
                continue
            try:
                out.append(bytes(rev[c] for c in piece).decode("utf-8"))
            except (KeyError, UnicodeDecodeError):
                out.append(None)
        return out

    def __init__(self, tok):
        self.tok = tok
        self.text = self.token_texts(tok)
        pure: list[int] = []
        open_single: dict[str, list[int]] = {}
        closed_single: dict[str, list[int]] = {}
        multi: dict[str, list[int]] = {}
        leads: list[int] = []
        for i, text in enumerate(self.text):
            if text is None:
                continue
            low = text.lower()
            runs = _WORD_RUN.findall(low)
            if not runs:
                pure.append(i)
                continue
            starts_with_word = _WORD_RUN.match(low) is not None
            last_match = None
            for last_match in _WORD_RUN.finditer(low):
                pass
            ends_open = bool(last_match and last_match.end() == len(low))

            if not starts_with_word:
                # Opens on a boundary, so the word already written must be
                # complete, and this token's own words are fixed: check once.
                if self._usable(runs, ends_open):
                    leads.append(i)
                continue

            if len(runs) == 1:
                target = open_single if ends_open else closed_single
                target.setdefault(runs[0], []).append(i)
            elif runs[0] in ATTESTED and self._usable(runs[1:], ends_open):
                multi.setdefault(runs[0], []).append(i)
        self.pure = pure
        self.leads = leads
        self.open_single = open_single
        self.closed_single = closed_single
        self.multi = multi
        self._cache: dict[str, list[int]] = {}

    def allowed(self, suffix: str) -> list[int]:
        """Token ids that keep the word a prefix of something attested."""
        cached = self._cache.get(suffix)
        if cached is not None:
            return cached
        out: list[int] = []
        if suffix == "" or suffix in ATTESTED:
            out.extend(self.pure)
            out.extend(self.leads)
        for run, ids in self.open_single.items():
            if suffix + run in ATTESTED_PREFIXES:
                out.extend(ids)
        for run, ids in self.closed_single.items():
            if suffix + run in ATTESTED:
                out.extend(ids)
        for run, ids in self.multi.items():
            if suffix + run in ATTESTED:
                out.extend(ids)
        self._cache[suffix] = out
        return out


def _advance(suffix: str, text: str) -> str:
    """The partial word after `text` is appended to `suffix`."""
    combined = (suffix + text).lower()
    last = None
    for match in _WORD_RUN.finditer(combined):
        last = match
    if last is None:
        return ""
    # Text after the final word run is a boundary, so no partial word is open.
    if last.end() < len(combined):
        return ""
    return combined[last.start():]


class AttestedLogitsProcessor:
    """A `LogitsProcessor` that makes an unattested word unreachable.

    transformers only requires a callable with `(input_ids, scores)`, so this
    is plain Python rather than a subclass: it has to work on the transformers
    version the run already has, not the one this file was written against.
    """

    def __init__(self, tok, prompt_width: int, eos_ids: set[int] | None = None):
        self.table = _TokenTable(tok)
        self.prompt_width = prompt_width
        self.eos_ids = eos_ids or set()
        self.suffix: dict[int, str] = {}
        self.seen: dict[int, int] = {}
        self.calls = 0

    def _update(self, row: int, ids) -> None:
        start = self.seen.get(row, self.prompt_width)
        suffix = self.suffix.get(row, "")
        for token_id in ids[start:]:
            text = self.table.text[token_id] if 0 <= token_id < len(self.table.text) else ""
            suffix = _advance(suffix, text or "")
        self.seen[row] = max(start, len(ids))
        self.suffix[row] = suffix

    def __call__(self, input_ids, scores):
        rows = input_ids.shape[0]
        self.calls += 1
        for row in range(rows):
            self._update(row, input_ids[row].tolist())
        for row in range(rows):
            suffix = self.suffix.get(row, "")
            allowed = self.table.allowed(suffix)
            mask = torch.zeros(scores.shape[-1], dtype=torch.bool, device=scores.device)
            if allowed:
                mask[torch.tensor(allowed, device=scores.device, dtype=torch.long)] = True
            # End of sequence is only reachable on a word boundary. Otherwise
            # the answer would end on a prefix that no source attests, which is
            # the same invented word by another route: a short one.
            if suffix == "" or suffix in ATTESTED:
                for token_id in self.eos_ids:
                    if 0 <= token_id < mask.shape[0]:
                        mask[token_id] = True
            scores[row] = scores[row].masked_fill(~mask, float("-inf"))
        return scores


# The sentence returned when even a constrained decode cannot be produced. It
# is checked against the vocabulary at import time, so the run cannot ship a
# fallback that is itself an invented word.
_FALLBACK_CANDIDATES = (
    "Namôya kiskêyihtên.",
    "Namôya ni-kiskêyihtên.",
    "Namôya kaskihtân.",
)


def attested_fallback() -> str:
    for sentence in _FALLBACK_CANDIDATES:
        if not unattested_words(sentence):
            return sentence
    # No candidate verified: an empty answer is honest, an invented one is not.
    return ""


def finish_answer(text: str) -> str:
    """Trim a reply that stopped mid-word at the token limit.

    The mask keeps end-of-sequence away from an incomplete word, so this only
    fires when `max_new_tokens` cuts a word in half. Dropping that fragment is
    the difference between a short true sentence and a long invented word.
    """
    text = text.strip()
    if not text or not unattested_words(text):
        return text
    words = text.split()
    while words and unattested_words(words[-1]):
        words.pop()
    return " ".join(words).rstrip(" ,;:-—")


FALLBACK_SENTENCE = attested_fallback()

log(f"attested vocabulary: {len(ATTESTED):,} word forms "
    f"({len(ATTESTED_PREFIXES):,} prefixes)")
if FALLBACK_SENTENCE:
    log(f"attested fallback: {FALLBACK_SENTENCE!r}")
else:
    log("attested fallback: none of the candidates verified; refusals return an empty answer")
