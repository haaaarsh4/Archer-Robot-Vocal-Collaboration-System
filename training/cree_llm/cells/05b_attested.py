import re as _re

ATTESTED_MIN_LEN = 2
_WORD_RUN = _re.compile(r"[a-zâêîô'\-]+")
_SRO_WORD = _re.compile(r"[^\W\d_]+")


def attested_vocabulary() -> frozenset[str]:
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
    out: list[str] = []
    text = to_sro(text) if looks_like_syllabics(text) else text
    for word in _SRO_WORD.findall(normalize_sro(text)):
        if word not in ATTESTED:
            out.append(word)
    return out

class _TokenTable:
    @staticmethod
    def _usable(runs: list[str], ends_open: bool) -> bool:
        if not runs:
            return True
        if not all(run in ATTESTED for run in runs[:-1]):
            return False
        last = runs[-1]
        return last in ATTESTED_PREFIXES if ends_open else last in ATTESTED

    @staticmethod
    def token_texts(tok) -> list[str | None]:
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
    combined = (suffix + text).lower()
    last = None
    for match in _WORD_RUN.finditer(combined):
        last = match
    if last is None:
        return ""
    if last.end() < len(combined):
        return ""
    return combined[last.start():]

class AttestedLogitsProcessor:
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
            if suffix == "" or suffix in ATTESTED:
                for token_id in self.eos_ids:
                    if 0 <= token_id < mask.shape[0]:
                        mask[token_id] = True
            scores[row] = scores[row].masked_fill(~mask, float("-inf"))
        return scores

_FALLBACK_CANDIDATES = (
    "Namôya kiskêyihtên.",
    "Namôya ni-kiskêyihtên.",
    "Namôya kaskihtân.",
)


def attested_fallback() -> str:
    for sentence in _FALLBACK_CANDIDATES:
        if not unattested_words(sentence):
            return sentence
    return ""

def finish_answer(text: str) -> str:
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
