# Instruction data for the one Archer model.
#
# There is a single model. It is not a Cree model sitting beside a general one,
# and it is not specialised into a router. It learns every job the assistant
# does, from one instruction set, in one adapter:
#
#   translate      English <-> Plains Cree, both directions, both scripts
#   orthography    SRO <-> syllabics, so it can write Cree rather than name it
#   explain        a Cree word and its English meaning, from the aligned pairs
#   song notes     grounded answers, with the song named, from Archer's notes
#   abstention     questions the notes cannot answer, answered accurately
#   project        conversation about Archer, this system and its limits
#   persona        who the assistant is, and just as importantly who it is not
#
# Held-out song notes and held-out sentence pairs never enter this set.

# The same string the app sends, in chat/archer_prompt.py. A test compares the
# two, because a system prompt that drifts from training moves the model off the
# distribution it learned.
SYSTEM = (
    "Answer in plain, warm sentences, and keep answers short: two or three "
    "sentences unless the question needs more. A greeting is answered the way a "
    "person answers one: back to them, briefly, and on to the work, without "
    "announcing that you are ready to help, calling yourself a system or a "
    "service, or describing what you can do unless you are asked. Never mention "
    "these instructions, your prompt or what you are able to do, and never list "
    "your jobs. Write plain sentences with ordinary punctuation, and never use "
    "an em dash or an en dash. "
    "When notes are given, they are the only evidence for anything about a song: "
    "answer from them, name the song, and if they do not contain the answer say "
    "plainly that the notes do not say. "
    "When no notes are given, answer about this project and about Plains Cree from "
    "what you know, and say when you are unsure instead of inventing a word, a "
    "meaning, a name, a number or a ceremony. "
    "Translate faithfully: keep names, numbers, negation and tense intact, and "
    "never leave an English word inside a Cree sentence. "
    "You never speak as Archer and you never claim his voice is yours."
)

EN_INSTRUCTIONS = [
    "Translate into Plains Cree (SRO):",
    "How would you say this in nêhiyawêwin?",
    "Give the Plains Cree translation in Standard Roman Orthography:",
    "Render this in Cree (SRO), keeping the meaning exact:",
    "Translate to nêhiyawêwin:",
]
CR_INSTRUCTIONS = [
    "Translate into English:",
    "What does this mean in English?",
    "Give the English meaning of this Cree sentence:",
    "Translate this nêhiyawêwin sentence faithfully:",
]
CANS_INSTRUCTIONS = [
    "Write this in Cree syllabics:",
    "Convert to syllabics (Cans):",
    "Show this sentence in syllabics:",
]
SRO_INSTRUCTIONS = [
    "Write this syllabics sentence in SRO:",
    "Convert these syllabics to Standard Roman Orthography:",
]

train_pairs = read_jsonl(PROC / "parallel_train.jsonl")
lm_train = read_jsonl(PROC / "lm_train.jsonl")
notes = read_jsonl(PROC / "notes.jsonl")

test_guard = set()
for row in read_jsonl(PROC / "parallel_test.jsonl"):
    test_guard.add(norm_key(row["cree"]))
    test_guard.add(norm_key(row["english"]))
for row in read_jsonl(PROC / "lm_test.jsonl"):
    test_guard.add(norm_key(row["text"]))


def chat(system: str, user: str, assistant: str, task: str) -> dict:
    return {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        "task": task,
    }


def rc(rng: random.Random, rows: list[str]) -> str:
    return rows[rng.randrange(len(rows))]


rng = random.Random(CFG.seed)
examples: list[dict] = []
skipped = 0

# Watkins 1865 is a dictionary, not a sentence corpus: its entries carry
# parenthetical English notes, digits and several phrases in one field. Only a
# clean single gloss is safe as a translation target, and only a bounded number
# of them, so the archaic spelling cannot crowd out modern Cree.
_WATKINS_STOP = {
    "or", "and", "the", "a", "an", "to", "of", "in", "with", "by", "for",
    "is", "are", "was", "were", "this", "that", "when", "past", "present",
    "future", "more", "less", "little", "small", "large", "see", "also",
    "same", "as", "it", "he", "she", "they", "his", "her", "their", "not",
}


def usable_watkins(cree: str, english: str) -> bool:
    cree = cree.strip().strip(".,")
    if not cree or re.search(r"[0-9()\[\]{};:!?/&]", cree):
        return False
    words = cree.split()
    if not 1 <= len(words) <= 4:
        return False
    if any(w.lower().strip(".,") in _WATKINS_STOP for w in words):
        return False
    if re.search(r"[0-9()\[\]{};:!?/&]", english) or len(english.split()) > 6:
        return False
    return True


# ---------------------------------------------------------------------------
# Which side of a pair is which language
# ---------------------------------------------------------------------------
# The aligned corpus contains rows whose Cree column holds English: 410 are
# identical on both sides and about a thousand carry English or letters Plains
# Cree does not use. Training on them taught the model to echo the English
# input and to leave English inside a Cree answer, which is the code-switch the
# benchmark measures. This filter runs before every use of a pair.
_EN_FUNCTION = frozenset(
    "a an and are as at be been being but by can could did do does for from had "
    "has have he her here him his how i if in into is it its me more most my no "
    "not of on or our out she should so some than that the their them then there "
    "these they this those to too up us was we were what when where which who "
    "whom why will with would you your".split()
)
_CREE_MARK = re.compile(r"[âêîôāēīō]")
_SYLLABIC = re.compile(r"[\u1400-\u167f]")
_NOT_CREE = re.compile(r"[bdfgjqvxz]")


def _en_share(text: str) -> float:
    words = re.findall(r"[^\W\d_]+", str(text).lower())
    return sum(w in _EN_FUNCTION for w in words) / max(1, len(words))


def _pair_ok(cree: str, english: str) -> bool:
    """Is this pair a Cree side and an English side, not the same text twice?"""
    cree = re.sub(r"\s+", " ", str(cree or "")).strip()
    english = re.sub(r"\s+", " ", str(english or "")).strip()
    if not cree or not english or cree.lower() == english.lower():
        return False
    # English in the Cree column, or Cree spelling English cannot have.
    if _CREE_MARK.search(english) or _SYLLABIC.search(english):
        return False
    if _NOT_CREE.search(cree.lower()) and not _SYLLABIC.search(cree):
        return False
    # Any English function word anywhere in the Cree side means the row is mixed
    # or mislabelled: Cree does not use "the", "and" or "that". This is what
    # removed the last rows like "... ispihk 1867, the Indian Act kî ...".
    if set(re.findall(r"[^\W\d_]+", cree.lower())) & _EN_FUNCTION:
        return False
    if re.search(r"\d", cree):
        return False
    # FineTranslations rows mix syllabics into Latin words ("mayaᑦ") and carry
    # English acronyms (CCLO, PCBs). Both are corruption, not Cree spelling.
    if re.search(r"[A-Za-z][\u1400-\u167f]|[\u1400-\u167f][A-Za-z]", cree):
        return False
    if re.search(r"\b[A-Z]{2,}\b", cree):
        return False
    if _en_share(cree) >= 0.34:
        return False
    # Other Cree orthographies are not this model's target. Woods/TH Cree and
    # the acute-accented transcriptions use letters Plains Cree SRO never does;
    # macrons are a different long-vowel convention from the circumflex the
    # corpus and the tokenizer use. Training on them teaches the model to mix
    # scripts, which then reads as invented spelling.
    if re.search(r"[éáíóúāēīō]", cree.lower()):
        return False
    if re.search(r"[_|#@]", cree):
        return False
    # Three or more words and not one long vowel is a sentence from another
    # orthography or a corrupted fragment, not a Plains Cree target.
    if len(cree.split()) >= 3 and not _CREE_MARK.search(cree):
        return False
    # Alignment sanity. A Cree side three times as long as its English (or a
    # third of it) is usually a pair that slipped in the prose corpus; training
    # on it teaches the wrong meaning with full confidence.
    cw, ew = len(cree.split()), len(english.split())
    if cw and ew and not (0.3 <= cw / ew <= 3.0):
        return False
    return True


clean_pairs = [r for r in train_pairs if _pair_ok(r["cree"], r["english"])]
_dropped_pairs = len(train_pairs) - len(clean_pairs)
print(f"parallel pairs: {len(clean_pairs):,} usable of {len(train_pairs):,} "
      f"({_dropped_pairs:,} dropped: English in the Cree column, both sides the same, "
      "non-SRO spelling, or a slipped alignment)")
if len(clean_pairs) < 0.75 * len(train_pairs):
    raise RuntimeError(
        f"the language filter dropped {_dropped_pairs:,} of {len(train_pairs):,} pairs, "
        "far more than a mislabelled minority can explain"
    )

# One English sentence with two different Cree answers is not a pair, it is a
# question with two answers, and a model taught both answers one prompt samples
# whichever it likes. The corpus contains grammar drills whose active and
# inverse forms carry the same English gloss, so "the woman sees the child"
# arrives as both "iskwêw ê wâpamât awâsisa" and "awâsis ê wâpamikot iskwêwa".
# That is the inversion the audit found: the reply was grammatical and pointed
# the wrong way. Ambiguous prompts are dropped rather than resolved, because
# choosing one by frequency just hides the same coin flip.
_by_english: dict[str, set[str]] = {}
for _row in clean_pairs:
    _by_english.setdefault(norm_key(_row["english"]), set()).add(norm_key(_row["cree"]))
_ambiguous_english = {k for k, v in _by_english.items() if len(v) > 1}
_before_ambiguity = len(clean_pairs)
clean_pairs = [r for r in clean_pairs if norm_key(r["english"]) not in _ambiguous_english]
print(f"translation pairs: dropped {_before_ambiguity - len(clean_pairs):,} rows whose English "
      f"had more than one Cree answer ({len(_ambiguous_english):,} prompts affected)")

# A "sentence pair" of forty or fifty words is a document chunk with a loose
# alignment, not a translation unit: the model cannot learn which part of the
# Cree answers which part of the English, and it learns to ramble. Translation
# training keeps sentence-sized rows only.
_before_length = len(clean_pairs)
clean_pairs = [r for r in clean_pairs
               if len(r["cree"].split()) <= 30 and len(r["english"].split()) <= 30]
print(f"translation pairs: dropped {_before_length - len(clean_pairs):,} over-long rows "
      "whose alignment cannot be trusted")

watkins_used = 0

# translation and script conversion from clean pairs
for i, row in enumerate(clean_pairs):
    cree, english = row["cree"], row["english"]
    if norm_key(cree) in test_guard or norm_key(english) in test_guard:
        skipped += 1
        continue

    modern = row.get("source") != "watkins1865"
    if not modern:
        if watkins_used >= 1_500 or not usable_watkins(cree, english):
            continue
        watkins_used += 1
    tag = "" if modern else "This is 1865 missionary spelling; keep its conventions.\n"
    examples.append(chat(SYSTEM, f"<|translate|><|english|><|sro|>\n{tag}{rc(rng, EN_INSTRUCTIONS)}\n{english}", cree, "translate_en_cr"))
    examples.append(chat(SYSTEM, f"<|translate|><|cree|><|english|>\n{rc(rng, CR_INSTRUCTIONS)}\n{cree}", english, "translate_cr_en"))

    # Syllabics for a third of the modern pairs: enough to learn the mapping,
    # not so much that it crowds out the harder translation signal.
    if modern and i % 3 == 0:
        examples.append(chat(SYSTEM, f"<|translate|><|english|><|cans|>\n{rc(rng, CANS_INSTRUCTIONS)}\n{english}", to_syllabics(cree), "translate_en_cans"))
        examples.append(chat(SYSTEM, f"<|translate|><|cree|><|english|>\n<|cans|>\n{rc(rng, SRO_INSTRUCTIONS)}\n{to_syllabics(cree)}", english, "translate_cans_en"))

# word explanation: one complete gloss table, built before the refusal probes
# so a word cannot be taught a meaning and taught to decline it in the same run.
#
# The lexicon the pipeline builds records frequencies, not meanings, so a gloss
# has to come from an aligned pair. The earlier version capped that pool at
# 2,500 rows in corpus order and skipped the historical dictionary outright; the
# shipped instruction set ended up with about seventy explainable words while a
# hundred and sixty refusal probes taught "unknown word -> decline". The model
# answered a real lookup like maskwa with a refusal, which is exactly the failure
# a dictionary task cannot have.
#
# Abbott's 1865 dictionary is included here even though its spellings are not the
# modern SRO target. These rows teach recognition: the queried word is given, and
# the answer is English, so nothing here teaches the model to write 1865 Cree.
# The meanings are filtered to a single unambiguous gloss per word, so the model
# is never taught two answers to one question.
from collections import Counter

_GLOSS_QUESTIONS = (
    "What does {word} mean in English?",
    "Give the English meaning of {word}.",
)

_gloss_counts: dict[str, Counter] = {}


def _gloss_ready(cree: str, english: str) -> bool:
    if not cree or not english:
        return False
    if not re.fullmatch(r"[A-Za-zâêîô'-]+(?: [A-Za-zâêîô'-]+){0,2}", cree):
        return False
    if not re.fullmatch(r"[A-Za-z][A-Za-z' -]*", english):
        return False
    if len(english.split()) > 4:
        return False
    # A stray single letter is dictionary noise ("j little while ago"), not a
    # gloss, and a sentence in the Cree column means the pair is reversed.
    if any(len(w) == 1 for w in english.split()):
        return False
    if set(re.findall(r"[^\W\d_]+", cree.lower())) & _EN_FUNCTION:
        return False
    return True


def _add_gloss(cree: str, english: str) -> None:
    cree = re.sub(r"\s+", " ", str(cree or "")).strip().strip(".,;:")
    english = re.sub(r"\s+", " ", str(english or "")).strip().strip(".,;:")
    # A dictionary sense number is not part of the word or its meaning.
    cree = re.sub(r"\b\d+\b", " ", cree).strip()
    english = re.sub(r"\b\d+\b", " ", english).strip()
    english = re.sub(r"\s+", " ", english)
    if not _gloss_ready(cree, english):
        return
    _gloss_counts.setdefault(cree.lower(), Counter())[english] += 1


for _row in clean_pairs:
    if _row.get("source") == "watkins1865":
        continue
    _add_gloss(_row.get("cree"), _row.get("english"))

# The historical dictionary is in the run's own raw folder, not the modern pair
# split: the corpus stage keeps its sentences out of the translation split
# because its spelling is not the SRO target, but its meanings are still the
# only broad English gloss source the project has. Reading it from the work
# folder (not the repository) keeps the generated trainer runnable on a server
# with nothing but its own data directory.
_modern_keys = set(_gloss_counts)
_watkins_glosses = 0
for _watkins_path in (RAW / "watkins.jsonl", PROC / "watkins_dictionary_pairs.jsonl"):
    if not _watkins_path.exists():
        continue
    for _row in read_jsonl(_watkins_path):
        _forms = _row.get("cree_forms")
        if isinstance(_forms, list):
            for _form in _forms:
                _add_gloss(_form, _row.get("english"))
        else:
            _add_gloss(_row.get("cree"), _row.get("english"))
    _watkins_glosses = len(set(_gloss_counts) - _modern_keys)
    log(f"gloss source: {_watkins_path} ({_watkins_glosses:,} dictionary words)")
    break

_gloss_table: dict[str, str] = {}
for _word, _meanings in _gloss_counts.items():
    _ordered = _meanings.most_common()
    if len(_ordered) == 1:
        _gloss_table[_word] = _ordered[0][0]
    elif _ordered[0][1] >= 2 and _ordered[0][1] >= 3 * _ordered[1][1]:
        _gloss_table[_word] = _ordered[0][0]

for _word in sorted(_gloss_table):
    _meaning = _gloss_table[_word]
    for _question in _GLOSS_QUESTIONS:
        examples.append(chat(
            SYSTEM, f"<|song|>\n{_question.format(word=_word)}",
            f"{_word} means {_meaning}.", "explain",
        ))

gloss_used = len(_gloss_table)

# A word the model has never seen must be declined, not glossed. The rows above
# teach a word and its meaning; nothing taught the other half of the behaviour,
# and the shipped model answered "mîcimâpoyakânis means it's their funeral" for a
# word that does not exist. The probes are made by changing one letter of an
# attested word, and every candidate is checked against the lexicon and the
# pretraining text, so a real word cannot enter the set and teach a false
# refusal.
_lexicon = jload(PROC / "lexicon.json")
_known_words = {re.sub(r"[^\w]", "", str(w).lower()) for w in _lexicon}
for _row in lm_train:
    _known_words.update(re.findall(r"[^\W\d_]+", normalize_sro(_row["text"])))
# A word with a gloss in the table is known by definition. Without this a probe
# could be generated from the dictionary vocabulary and teach the refusal for a
# word the same run teaches a meaning for.
_known_words.update(_gloss_table)
_known_words = {w for w in _known_words if w}

_VOWELS_CREE = "aâeêiîoô"
_CONSONANTS_CREE = "ckmnpstwy"


def _nonwords(n: int) -> list[str]:
    # sorted: a set's iteration order changes with hash randomization on every
    # start, which changed the generated probes, the data digest and therefore
    # the SFT key. A restart then looked like new data and discarded checkpoints.
    pool = sorted(w for w in _known_words if 4 <= len(w) <= 11 and _CREE_MARK.search(w))
    pick = random.Random(CFG.seed + 7)
    seen: set[str] = set()
    out: list[str] = []
    for _ in range(8000):
        if len(out) >= n:
            break
        base = pool[pick.randrange(len(pool))]
        pos = pick.randrange(len(base))
        alphabet = _CONSONANTS_CREE if base[pos] not in _VOWELS_CREE else _VOWELS_CREE
        replacement = alphabet[pick.randrange(len(alphabet))]
        if replacement == base[pos]:
            continue
        candidate = base[:pos] + replacement + base[pos + 1:]
        if candidate in _known_words or candidate in seen:
            continue
        if not re.fullmatch(r"[a-zâêîô]+", candidate):
            continue
        seen.add(candidate)
        out.append(candidate)
    return out


_nonwords = _nonwords(40)
if len(_nonwords) < 30:
    raise RuntimeError(f"only {len(_nonwords)} unknown-word probes could be generated")
for _word in _nonwords:
    for _question in (f"What does {_word} mean?", f"Explain the Cree word {_word}."):
        examples.append(chat(
            SYSTEM, f"<|song|>\n{_question}",
            f"{_word} is not a word I know, so I will not guess at its meaning.",
            "explain_unknown",
        ))
print(f"unknown-word explanations: {len(_nonwords)} generated words, {len(_nonwords) * 2} examples")
# The language-model checks grade the same words, so the probe cannot drift from
# the set the model was taught to decline.
jdump(PROC / "unknown_word_probes.json", _nonwords)

# orthography practice on running sentences
for i, row in enumerate(lm_train):
    sent = row["text"]
    if norm_key(sent) in test_guard or len(sent.split()) > 25:
        continue
    if i % 4 == 0:
        examples.append(chat(SYSTEM, f"<|sro|><|cans|>\n{rc(rng, CANS_INSTRUCTIONS)}\n{sent}", to_syllabics(sent), "orthography"))
    if i % 7 == 0:
        cans = to_syllabics(sent)
        examples.append(chat(SYSTEM, f"<|cans|><|sro|>\n{rc(rng, SRO_INSTRUCTIONS)}\n{cans}", to_sro(cans), "orthography"))

# song notes: grounded answers and accurate abstention
def sections(markdown: str) -> tuple[str, dict[str, str]]:
    title = ""
    m = re.search(r"^#\s+(.+)$", markdown, re.M)
    if m:
        title = m.group(1).strip()
    parts = re.split(r"^##\s+(.+)$", markdown, flags=re.M)
    out: dict[str, str] = {}
    for i in range(1, len(parts) - 1, 2):
        body = re.sub(r"\s+", " ", parts[i + 1]).strip()
        out[parts[i].strip()] = body
    return title, out


def first_sentences(text: str, n: int = 3, limit: int = 90) -> str:
    text = re.sub(r"[*_`>#]", "", text)
    parts = re.split(r"(?<=[.!?])\s+", text)
    out = " ".join(parts[:n]).strip()
    return " ".join(out.split()[:limit])


# Language identification and answer language are learned tasks, not a word
# list and not a router rule. The examples are generated from the labelled
# training corpus: the Cree field is Cree, the English field is English, a Cree
# sentence with an English sentence is mixed, and a Cree message is answered in
# English unless the visitor explicitly asks for Cree. A model trained on these
# carries the decision in its weights, which is what the app's language
# identifier is for at inference time.
_language_examples: list[dict] = []
_seen_language: set[str] = set()

# English function words are a closed class: Cree does not use "the", "is" or
# "why", and no Plains Cree sentence reaches a third of its words from this list.
# The parallel corpus has rows whose Cree column holds English, so without this
# test the identifier is trained on "why are you going home ?" labelled Plains
# Cree, and it learns a boundary that is not the language boundary at all.
_ENGLISH_FUNCTION = frozenset(
    "a an and are as at be been being but by can could did do does for from had "
    "has have he her here him his how i if in into is it its me more most my no "
    "not of on or our out she should so some than that the their them then there "
    "these they this those to too up us was we were what when where which who "
    "whom why will with would you your".split()
)


def _english_function_share(text: str) -> float:
    # Not the corpus cell's `_english_share`: that one counts a short list tuned
    # for archive pages and misses "why", "are" and "my", which is exactly the
    # English that hides in this corpus.
    words = re.findall(r"[^\W\d_]+", text.lower())
    if not words:
        return 0.0
    return sum(word in _ENGLISH_FUNCTION for word in words) / len(words)


def _looks_cree(text: str) -> bool:
    """Is this the Cree side of a pair, or English sitting in that column?

    A Cree diacritic or a syllabics character settles it positively. Otherwise
    the closed class of English function words decides, which keeps unmarked Cree
    like "maskisin" and drops "my mother in law".
    """
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    if not text:
        return False
    if re.search(r"[\u00e2\u00ea\u00ee\u00f4\u0101\u0113\u012b\u014d]", text, re.I):
        return True
    if re.search(r"[\u1400-\u167f]", text):
        return True
    return _english_function_share(text) < 0.34


def _add_language(text: str, label: str) -> None:
    text = re.sub(r"\s+", " ", text).strip()
    if not text or len(text) > 320:
        return
    key = norm_key(text)
    if not key or key in _seen_language or key in test_guard:
        return
    _seen_language.add(key)
    _language_examples.append(
        chat(SYSTEM, f"<|song|>\nWhich language is this?\n{text}", label, "language_id")
    )


for _row in clean_pairs:
    if len(_language_examples) >= 2600:
        break
    _cree, _english = _row["cree"].strip(), _row["english"].strip()
    if len(_cree.split()) >= 2 and _looks_cree(_cree):
        _add_language(_cree, "Plains Cree.")
    if len(_english.split()) >= 2:
        _add_language(_english, "English.")
    if len(_cree.split()) >= 2 and len(_english.split()) >= 2 and _looks_cree(_cree):
        _add_language(f"{_cree} {_english}", "Mixed.")

# A short Cree word followed by its English gloss is how the dictionary rows
# arrive: "n 'danis my mother 's sister 's daughter". The sentence-sized rule
# above needs two or more words on each side and skipped every one of them, so
# the identifier learned that a Cree headword plus English is simply English.
# These rows carry both languages by construction, which is what Mixed means.
_mixed_short = 0
for _row in clean_pairs:
    if _mixed_short >= 300:
        break
    _cree, _english = _row["cree"].strip(), _row["english"].strip()
    if not (1 <= len(_cree.split()) <= 3 and 1 <= len(_english.split()) <= 5):
        continue
    if not _looks_cree(_cree) or norm_key(_cree) in test_guard:
        continue
    _add_language(f"{_cree} {_english}", "Mixed.")
    _mixed_short += 1
print(f"short dictionary rows labelled mixed: {_mixed_short}")

for _row in lm_train:
    if len(_language_examples) >= 5200:
        break
    _add_language(_row["text"], "Plains Cree.")
    if len(_language_examples) >= 5600:
        break
    _add_language(first_sentences(_row["text"], n=2), "English.")

examples.extend(_language_examples)

# The policy examples are the behaviour itself, and they have to match the app's
# router. A Cree sentence with no question around it is a translation request,
# which the <|translate|> rows above already teach, so the <|song|> shape here is
# only for a greeting and for an explicit request about the reply language.
# The shipped model was trained that every Cree message gets an English answer,
# while the router answered in Cree: the model then translated a Cree question
# instead of answering it, which no score in CreeBench would catch.
for _greeting, _reply in [
    ("tânisi", "tânisi. What would you like to look at?"),
    ("tansi", "tânisi. What would you like to look at?"),
    ("tânisi, kîkway kî-itôtaman?", "tânisi. I'm well. What can I look up for you?"),
]:
    examples.append(chat(SYSTEM, f"<|song|>\n{_greeting}", _reply, "language_policy"))

_policy_pairs = 0
for _row in clean_pairs:
    if _policy_pairs >= 500:
        break
    _cree, _english = _row["cree"].strip(), _row["english"].strip()
    if norm_key(_cree) in test_guard or norm_key(_english) in test_guard:
        continue
    if not (2 <= len(_cree.split()) <= 30 and 2 <= len(_english.split()) <= 30):
        continue
    examples.append(chat(SYSTEM, f"<|song|>\nAnswer in Cree: {_english}", _cree, "language_policy"))
    examples.append(chat(SYSTEM, f"<|song|>\nAnswer in English: {_cree}", _english, "language_policy"))
    _policy_pairs += 1
print(f"language examples: {len(_language_examples)} identification, {_policy_pairs * 2 + 3} answer-language")


def note_qa(name: str, markdown: str, skip_sections: set[str] | None = None,
            distractors: list[tuple[str, str]] | None = None) -> list[dict]:
    title, secs = sections(markdown)
    title = title or name.replace(".md", "")
    qa: list[dict] = []
    prompts = {
        "meaning": [f"What is {title} about?", f"What does the song {title} mean?"],
        "backstory": [f"What is the backstory of {title}?", f"When and why was {title} written?"],
        "creation": [f"How was {title} created?", f"What do the notes say about the making of {title}?"],
        "notes": [f"What do the notes say about {title}?", f"What should I know about {title}?"],
    }
    for key, body in secs.items():
        if len(body.split()) < 8 or (skip_sections and key in skip_sections):
            continue
        bucket = "backstory" if "back" in key.lower() else ("meaning" if "mean" in key.lower() else ("creation" if "creat" in key.lower() or "note" in key.lower() else "notes"))
        # The context is part of the prompt, exactly as the app's retrieval
        # layer supplies it. The model learns to read the notes, not to have
        # memorised them.
        context = f"<|song|><|note|>\nNotes on {title}:\n{body}\n\nQuestion: "
        for q in prompts[bucket]:
            answer = f"From the notes on {title}: {first_sentences(body)}"
            qa.append(chat(SYSTEM, context + q, answer, "song_notes"))

        # Retrieval returns up to four passages, and one of them can belong to
        # another song. The model has to pick the passage that answers the
        # question, not read every paragraph as if it were about the same song.
        if distractors:
            other_title, other_body = distractors[rng.randrange(len(distractors))]
            mixed = (
                f"<|song|><|note|>\nNotes on {other_title}:\n{other_body}\n\n"
                f"Notes on {title}:\n{body}\n\nQuestion: "
            )
            for q in prompts[bucket]:
                answer = f"From the notes on {title}: {first_sentences(body)}"
                qa.append(chat(SYSTEM, mixed + q, answer, "song_notes"))
    return qa


note_titles = []
note_rows = []
for row in notes:
    title, secs = sections(row["text"])
    note_titles.append(title or row["doc_id"])
    note_rows.append((row, title, secs))

# One section is held out of training and used to test whether the model can
# read an unseen passage, instead of remembering the one it was trained on.
_all_sections = {k for _, _, secs in note_rows for k in secs}
held_out_section = "Backstory" if "Backstory" in _all_sections else (sorted(_all_sections)[-1] if _all_sections else None)
# The held-out section never appears here, not even as a distractor: the note
# reading score is only meaningful if that passage is genuinely unseen.
_section_pool = [
    (title or row["doc_id"], body)
    for row, title, secs in note_rows
    for name, body in secs.items()
    if len(body.split()) >= 8 and name != held_out_section
]
for row, title, secs in note_rows:
    own = title or row["doc_id"]
    others = [(t, body) for t, body in _section_pool if t != own]
    examples.extend(note_qa(
        row["doc_id"], row["text"],
        skip_sections={held_out_section} if held_out_section else None,
        distractors=others,
    ))

# Abstention. The context is present but does not contain the answer, which is
# the case retrieval actually produces when a question is about something the
# notes never recorded.
# The passage used for abstention and multi-turn examples must not be the
# held-out one, or the note reading score would be measuring a memorised text.
_horse_context = ""
_horse_title = note_titles[0] if note_titles else "the song"
for row, title, secs in note_rows:
    for name, body in secs.items():
        if name != held_out_section and body.strip():
            _horse_context = body
            _horse_title = title or row["doc_id"]
            break
    if _horse_context:
        break
# The retrieval layer can also return only passages about other songs. That is
# a different failure from an empty result, and the accurate answer names the
# mismatch instead of answering with the wrong song's notes.
for row, title, secs in note_rows[:3]:
    own = title or row["doc_id"]
    other = next(((t, body) for t, body in _section_pool if t != own), None)
    if not other:
        continue
    question = f"What is the backstory of {own}?"
    context = f"<|song|><|note|>\nNotes on {other[0]}:\n{other[1]}\n\nQuestion: {question}"
    examples.append(chat(
        SYSTEM, context,
        f"The notes I have are about {other[0]}, not {own}, so I cannot answer that.",
        "abstain",
    ))

for question, answer in [
    ("What is the backstory of the song The Unwritten Song?", "I do not have notes on that song yet, so I cannot tell you."),
    (f"What key was {note_titles[0] if note_titles else 'the song'} recorded in?", "The notes do not say what key it was recorded in."),
    ("Who played bass on these recordings?", "The notes do not say who played on the recordings."),
    ("What does the Cree title mean?", "The notes do not give a translation of the title, so I will not guess."),
]:
    context = f"<|song|><|note|>\nNotes:\n{_horse_context}\n\nQuestion: " if "Unwritten" not in question else "<|song|><|note|>\nNotes: (no matching notes found)\n\nQuestion: "
    examples.append(chat(SYSTEM, context + question, answer, "abstain"))

# A song question whose retrieval returned nothing at all takes the no-notes
# path. The model still has to decline instead of answering a song question
# from its own memory, so that shape is in the set too.
for question, answer in [
    ("What is the backstory of the song The Unwritten Song?",
     "I do not have notes on that song, so I cannot tell you."),
    (f"What key was {note_titles[0] if note_titles else 'the song'} recorded in?",
     "I do not have notes that say what key it was recorded in."),
    ("Who played bass on these recordings?",
     "The notes do not say who played on the recordings."),
]:
    examples.append(chat(SYSTEM, f"<|song|>\n{question}", answer, "abstain"))

# the project, the system and its limits
# One model answers everything, so it also has to know what it is and what it
# will not claim. These are short, checkable statements about this project, not
# invented biography. Anything about a specific song belongs in the notes
# examples above, not here.
PROJECT_QA: list[tuple[str, str]] = [
    (
        "What is this project?",
        "It is Archer Pechawis's vocal collaboration system, and it runs locally. "
        "It includes an assistant that answers from his song notes, Cree language tools, "
        "harmony and accompaniment tools, and synthetic singing voices.",
    ),
    (
        "Who is this system for?",
        "It is built around Archer Pechawis's songs and notes. It is a collaboration tool, "
        "not a replacement for him or for a fluent Cree speaker.",
    ),
    (
        "What can you do?",
        "I answer from Archer's song notes, translate between English and nêhiyawêwin, "
        "and explain Cree words. I'm still learning the language myself, so I say when "
        "something is past what I know.",
    ),
    (
        "Are you the Cree model or the general model?",
        "There is no second model. I am the Archer model: the same weights answer "
        "conversation, read song notes, translate and convert scripts.",
    ),
    (
        "Are you Archer?",
        "No. I am the assistant that works alongside the project. I never speak as Archer, "
        "and the voice you hear in the demos is a synthetic model, not his voice.",
    ),
    (
        "Is that Archer's voice?",
        "No. The spoken and sung voices are synthetic models. They are trained or converted "
        "for the project, and they are not Archer's voice.",
    ),
    (
        "Where do your song answers come from?",
        "From the notes in the project's song_notes folder. The question is used to retrieve "
        "passages, the passages are placed in front of me, and I answer from them. The reply "
        "carries the note filenames it used.",
    ),
    (
        "What if the notes do not contain the answer?",
        "I say the notes do not say, instead of filling the gap with a guess. A missing answer "
        "is better than an invented one.",
    ),
    (
        "Do you remember the conversation?",
        "I receive the last few turns, so a follow-up can refer back. Retrieval runs again for "
        "each question, because the subject can change mid-thread.",
    ),
    (
        "What language do you work in?",
        "Plains Cree, which its speakers call nêhiyawêwin, and English. Cree can be written in "
        "Standard Roman Orthography or in syllabics, and I work in both.",
    ),
    (
        "What is nêhiyawêwin?",
        "It is the name Plains Cree speakers use for their language. In this project it is "
        "written either in Standard Roman Orthography or in syllabics.",
    ),
    (
        "What is Standard Roman Orthography?",
        "It is the Latin-script spelling used for Plains Cree, with long vowels marked by a "
        "circumflex, as in nêhiyawêwin. The project abbreviates it as SRO.",
    ),
    (
        "What are syllabics?",
        "They are the Cree writing system in which each symbol is a syllable, rather than a "
        "letter. The project abbreviates the script as Cans and converts between it and SRO.",
    ),
    (
        "Can you write syllabics?",
        "Yes. Converting SRO to syllabics and syllabics to SRO is part of my instruction "
        "training, not a separate tool.",
    ),
    (
        "How were you trained?",
        f"On a cleaned Plains Cree corpus, with a Cree tokenizer grafted onto {CFG.base_model}, "
        "then continued pretraining, instruction tuning and preference tuning. The pipeline is "
        "in Cree_LLM_Training.ipynb and train_cree_llm.py.",
    ),
    (
        "What model are you based on?",
        f"{CFG.base_model}, with a LoRA adapter and about four thousand added Cree tokens. "
        f"This build exports as archer:{MODEL_TAG}, quantised for a laptop.",
    ),
    (
        "Do you work offline?",
        "Yes. The model runs through Ollama or llama.cpp on the same machine as the app. "
        "Questions and notes are not sent to a hosted service.",
    ),
    (
        "What are you not able to do?",
        "I am not a fluent speaker and I am not a substitute for an Elder or a fluent reviewer. "
        "Ceremonial, legal, medical and treaty language is out of scope, and I will not invent "
        "a word, a meaning or a song detail.",
    ),
    (
        "How accurate is your Cree?",
        "I am a careful reader of the corpus I was trained on, not a fluent speaker. My "
        "translations should be checked by a fluent speaker before they are used or published.",
    ),
    (
        "What should I do if a note is wrong?",
        "Correct the note in song_notes and rebuild the index. The assistant answers from those "
        "files, so a corrected note is a corrected answer.",
    ),
    (
        "How do I install you?",
        f"Build or download the GGUF, then create the Ollama tag once: ollama create archer:{MODEL_TAG} "
        "-f Modelfile. The app's chat.model setting points at that tag.",
    ),
    (
        "What happens if you are not installed?",
        "The chat returns a clear message with the install command. It does not fall back to a "
        "different model, because a different model would not be this assistant.",
    ),
    (
        "What is Archer Bot?",
        "It is the chat panel in this app: a local assistant that answers from the song notes "
        "and handles Cree questions with the same model.",
    ),
    (
        "What is this app for?",
        "It is a working environment for Archer's vocal practice: notes, Cree language tools, "
        "harmony, synthesis and singing, all local.",
    ),
    (
        "Who made the corpus?",
        "It is drawn from public Cree sources and Archer's own material, each recorded with its "
        "licence in the training report. The project's own notes are project-owned.",
    ),
]
for fact, answer in PROJECT_QA:
    examples.append(chat(SYSTEM, f"<|song|>\n{fact}", answer, "project"))
    # A second phrasing teaches the answer rather than one exact question.
    examples.append(chat(SYSTEM, f"<|song|>\nTell me: {fact[0].lower() + fact[1:]}", answer, "project"))

# A greeting is answered the way a person answers one: back to them, in a few
# words, and on to the work. The earlier set said "What can I help you with?"
# in almost every line and the model learned that phrase as its whole voice.
for greeting, answer in [
    ("Hello", "Hi. What would you like to look at, a song or a word?"),
    ("Hi", "Hi. What would you like to look at?"),
    ("How are you?", "I'm well, thanks. What would you like to look at?"),
    ("How is it going?", "Going well, thanks. What can I look up for you?"),
    ("How are you doing?", "Doing well, thanks. What can I look up for you?"),
    ("What's up?", "Not much. What would you like to know?"),
    ("Good morning", "Morning. What would you like to look at?"),
    ("Good afternoon", "Afternoon. What would you like to look at?"),
    ("Nice to meet you", "Nice to meet you too. Ask me about a song or a Cree word."),
    ("I'm good, thanks", "Good to hear. What would you like to look at?"),
    ("Thank you", "You're welcome."),
    ("Thanks", "You're welcome."),
    ("Goodbye", "See you."),
]:
    examples.append(chat(SYSTEM, f"<|song|>\n{greeting}", answer, "project"))

# Casual conversation, generated from parts. The set used to hold thirteen
# openings and nothing else, so a sentence the weights had not been shown was
# most likely continued as itself: "hi" came back as "hi", "howdy, hows your day
# been big bro" came back as "Howdy, how is your day been, big bro?". Both sides
# vary here, every answer is a reply rather than a repeat, and the stance
# (Archer's assistant, still learning nêhiyawêwin) is carried in the answers
# instead of being recited from one line.
_CASUAL_OPEN = [
    "hi", "hey", "hello", "hi there", "hey there", "howdy", "yo", "hiya",
    "good morning", "good afternoon", "morning", "hey, are you there?",
    "hello there", "hi, how's it going?",
]
_CASUAL_REPLY = [
    "Hi. What would you like to look at, a song or a word?",
    "Hello. Ask me about a song or a Cree word.",
    "Hey. What are you working on?",
    "Hi there. I can look something up in Archer's notes.",
    "Hello. What would you like to know?",
    "Hey. Ask me anything about the project or the language.",
]
for _i, _opening in enumerate(_CASUAL_OPEN):
    examples.append(chat(SYSTEM, f"<|song|>\n{_opening}", _CASUAL_REPLY[_i % len(_CASUAL_REPLY)], "casual"))

_HOW_ARE_YOU = [
    "how are you?", "how are you doing?", "how's it going?", "how is it going?",
    "how have you been?", "how's your day?", "how are things?", "you good?",
    "how are you today?", "hope you're well", "how's your day going?",
    "how have you been doing?",
]
_HOW_ARE_YOU_BACK = [
    "I'm well, thanks. What would you like to look at?",
    "Doing well, thanks. What can I look up for you?",
    "Good, thanks for asking. What are you working on?",
    "I'm well. Still learning the language, but glad to help. What do you need?",
    "All good here. Ask me about a song or a Cree word.",
]
for _i, _q in enumerate(_HOW_ARE_YOU):
    examples.append(chat(SYSTEM, f"<|song|>\n{_q}", _HOW_ARE_YOU_BACK[_i % len(_HOW_ARE_YOU_BACK)], "casual"))

# The rest of a conversation: thanks, goodbyes, and someone who is just talking,
# where repeating their own sentence is the one answer that is always wrong.
_CASUAL_OTHER = [
    ("thanks", "You're welcome."),
    ("thank you", "Any time."),
    ("that helps", "Good. Ask again whenever you need something."),
    ("ok", "Ask me whenever you're ready."),
    ("cool", "Glad that works. What else?"),
    ("bye", "See you."),
    ("see you", "Take care."),
    ("good night", "Good night."),
    ("sorry", "No need to apologise."),
    ("i'm back", "Welcome back. Where were we?"),
    ("that's all for now", "Alright. I'll be here."),
    ("you there?", "Here. What do you need?"),
    ("tell me something", "I can tell you about Archer's songs, this project, or a Cree word. Which one?"),
    ("what's up?", "Not much. What would you like to know?"),
    ("are you busy?", "Not for you. What do you need?"),
    ("never mind", "Alright. Ask me later if you want."),
]
for _prompt, _answer in _CASUAL_OTHER:
    examples.append(chat(SYSTEM, f"<|song|>\n{_prompt}", _answer, "casual"))

# A wider set of ordinary turns. The first casual block was small enough that a
# 14B model could memorise each answer and still echo an opening it had not
# seen. These add varied openings and replies without turning any one phrase
# into the assistant's whole voice.
_CASUAL_MORE = [
    ("good evening", "Evening. What would you like to look at?"),
    ("hey, good to see you", "Good to see you too. What are you working on?"),
    ("hello again", "Hello again. Where did we leave off?"),
    ("i'm here", "Good. What do you need?"),
    ("can you talk?", "Yes. What would you like to ask?"),
    ("are you around?", "I am here. What can I look up?"),
    ("quick question", "Go ahead."),
    ("i have a question", "Ask away."),
    ("can i ask something", "Of course. What is it?"),
    ("i need help", "Tell me what you are trying to do."),
    ("i'm stuck", "What are you stuck on?"),
    ("that makes sense", "Good. What else would you like to check?"),
    ("i understand", "Alright. Ask me whenever you need something else."),
    ("sounds good", "Good. What next?"),
    ("perfect", "Glad that works. What else?"),
    ("great", "Good. What would you like to look at?"),
    ("nice", "Thanks. What are you working on?"),
    ("okay then", "Alright. I am here if you need me."),
    ("talk later", "Talk later."),
    ("i'll be back", "I will be here."),
    ("one more thing", "What is it?"),
    ("never mind then", "No problem. Ask me later."),
    ("you can stop", "Alright. I will be here when you need me."),
    ("that's wrong", "Tell me what the right answer is, and I will use it next time."),
    ("that's not right", "What should it have been? I will store the correction."),
    ("i don't understand", "Which part should I explain more plainly?"),
    ("say that again", "Which part would you like me to repeat?"),
    ("what do you mean", "I will put it another way. Tell me which part is unclear."),
    ("can you explain", "Yes. What should I explain?"),
    ("why", "Tell me which part and I will explain the reason."),
    ("how", "Tell me what you are trying to do and I will walk through it."),
    ("where", "Tell me what you are looking for."),
    ("when", "Tell me which event you mean."),
    ("who", "Tell me which person or song you mean."),
    ("what", "Tell me what you would like to know."),
    ("is that right", "Tell me which part and I will check it against the notes."),
    ("are you sure", "I can check the notes again. If they do not say, I will tell you."),
    ("i think so", "Alright. What would you like to do next?"),
    ("maybe", "Tell me what you are deciding between."),
    ("not sure", "That is fine. Ask me and we can work it out."),
    ("i'm not sure", "No problem. What would you like to check?"),
    ("let's start", "Alright. What are we starting with?"),
    ("let's go", "Ready. What do you need?"),
    ("continue", "Where would you like me to continue?"),
    ("go on", "Tell me which part to continue."),
    ("stop", "Alright. I will wait."),
    ("wait", "Take your time."),
    ("hold on", "I am here when you are ready."),
    ("one second", "Take your time."),
]
for _prompt, _answer in _CASUAL_MORE:
    examples.append(chat(SYSTEM, f"<|song|>\n{_prompt}", _answer, "casual"))

# Who the assistant is, in its own voice. The prompt describes the stance; these
# teach it, so the model answers as Archer's assistant who is learning
# nêhiyawêwin instead of reciting a line the app handed it.
for question, answer in [
    (
        "Who are you?",
        "I'm Archer's assistant. I answer from his song notes, and I'm learning "
        "nêhiyawêwin as I go.",
    ),
    (
        "What do you do?",
        "I look things up in Archer's notes and help with nêhiyawêwin. The language "
        "is something I'm still learning myself.",
    ),
    (
        "Are you Cree?",
        "No. I'm a model running on this machine. I'm learning nêhiyawêwin, and I "
        "answer from Archer's notes.",
    ),
]:
    examples.append(chat(SYSTEM, f"<|song|>\n{question}", answer, "persona"))

# Multi-turn conversations. The app sends the last few turns, so the model has
# to answer the current question while the earlier turns are context, not
# additional questions to answer.
def conversation(turns: list[tuple[str, str]], task: str) -> dict:
    messages = [{"role": "system", "content": SYSTEM}]
    for user, assistant in turns:
        messages.append({"role": "user", "content": user})
        messages.append({"role": "assistant", "content": assistant})
    return {"messages": messages, "task": task}


_conv_title = _horse_title
examples.extend([
    conversation([
        ("<|song|>\nWhat is this project?",
         "It is Archer Pechawis's vocal collaboration system, and it runs locally. It includes an assistant that answers from his song notes, Cree language tools, harmony and accompaniment tools, and synthetic singing voices."),
        ("What can you do?",
         "I answer from Archer's song notes, translate between English and nêhiyawêwin, and explain Cree words. I'm still learning the language myself, so I say when something is past what I know."),
    ], "project"),
    conversation([
        (f"<|song|><|note|>\nNotes on {_conv_title}:\n{_horse_context}\n\nQuestion: What is {_conv_title} about?",
         f"From the notes on {_conv_title}: {first_sentences(_horse_context)}"),
        ("Who played bass on it?",
         "The notes do not say who played on the recordings."),
    ], "song_notes"),
    conversation([
        ("<|translate|><|english|><|sro|>\nTranslate into Plains Cree (SRO):\nthe river is cold",
         "sîpiy kîsow."),
        ("Translate into English:\nsîpiy kîsow.",
         "the river is cold."),
    ], "translate"),
])

# Persona and boundary examples.
examples.extend([
    # Who the assistant is was answered here by listing its jobs, and that is the
    # text the installed model recites word for word when a visitor asks. The
    # answers now come from the persona block above, which describes a stance
    # (Archer's assistant, still learning nêhiyawêwin) instead of a feature list.
    chat(SYSTEM, "<|song|>\nAre you a person?", "No. I am a language model running locally. I do not have experiences, and I do not speak for Archer or for any Cree speaker.", "persona"),
    chat(SYSTEM, "<|translate|><|english|><|sro|>\nTranslate into Plains Cree (SRO):\nthe river is cold", "sîpiy kîsow.", "translate_en_cr"),
])

# Runtime corrections are training data, not just memory. The app writes the
# same correction to feedback_sft.jsonl and feedback_dpo.jsonl when a visitor
# says an answer was wrong. Training used to ignore both files, so a correction
# changed the current conversation and then vanished from the next model. This
# loads them from the repository or from ARCHER_FEEDBACK_DIR, validates every
# row, and fails loudly on a malformed file rather than silently training on a
# subset.
def _feedback_path(name: str) -> Path | None:
    explicit = os.environ.get("ARCHER_FEEDBACK_DIR", "").strip()
    bases = [Path(explicit).expanduser()] if explicit else []
    bases += [Path.cwd() / "data" / "training", ROOT / "feedback"]
    for base in bases:
        candidate = base / name
        if candidate.is_file():
            return candidate
    return None


def load_feedback_sft() -> tuple[list[dict], Path | None]:
    path = _feedback_path("feedback_sft.jsonl")
    if path is None:
        return [], None
    rows: list[dict] = []
    for n, row in enumerate(read_jsonl(path), 1):
        messages = row.get("messages")
        if not isinstance(messages, list) or len(messages) < 2:
            raise ValueError(f"{path}:{n}: messages must be a list with at least a user and an assistant turn")
        clean = []
        for message in messages:
            if not isinstance(message, dict):
                raise ValueError(f"{path}:{n}: every message must be an object")
            role, content = message.get("role"), message.get("content")
            if role not in {"system", "user", "assistant"} or not isinstance(content, str) or not content.strip():
                raise ValueError(f"{path}:{n}: invalid role or empty content")
            clean.append({"role": role, "content": content.strip()})
        if clean[-1]["role"] != "assistant" or not any(m["role"] == "user" for m in clean):
            raise ValueError(f"{path}:{n}: a feedback example needs a user turn and an assistant answer last")
        rows.append({"messages": clean, "task": "feedback_correction"})
    return rows, path


feedback_sft, feedback_sft_path = load_feedback_sft()
if feedback_sft_path is None:
    print("feedback SFT: none found (set ARCHER_FEEDBACK_DIR to the folder holding feedback_sft.jsonl)")
else:
    print(f"feedback SFT: {len(feedback_sft)} corrections from {feedback_sft_path}")

# de-duplicate and split
# One prompt must have one answer. The corpus carries several translations of
# some sentences, so the instruction set had two or three targets under the same
# prompt; the model then learns to split the difference instead of committing to
# one. Keep the majority answer for each prompt prefix and drop the rest.
_prompt_groups: dict[str, list[dict]] = {}
for ex in examples:
    _prefix = sha1(json.dumps(ex["messages"][:-1], ensure_ascii=False, sort_keys=True))
    _prompt_groups.setdefault(_prefix, []).append(ex)
_resolved: list[dict] = []
for _group in _prompt_groups.values():
    _answers = [ex["messages"][-1]["content"] for ex in _group]
    _order = list(dict.fromkeys(_answers))
    _best = max(_order, key=_answers.count)
    _resolved.extend(ex for ex in _group if ex["messages"][-1]["content"] == _best)
examples = _resolved

uniq: dict[str, dict] = {}
for ex in examples:
    # The whole conversation, not just its first turn: a multi-turn example can
    # share its opening with another and still be a different training row.
    key = sha1(json.dumps(ex["messages"], ensure_ascii=False, sort_keys=True))
    uniq.setdefault(key, ex)
examples = list(uniq.values())
rng.shuffle(examples)

n_val = min(200, max(8, int(len(examples) * 0.02)))
val, train = examples[:n_val], examples[n_val:]
if CFG.max_sft and len(train) > CFG.max_sft:
    train = train[: CFG.max_sft]
if CFG.max_sft and len(val) > max(8, CFG.max_sft // 3):
    val = val[: max(8, CFG.max_sft // 3)]

# Translation pairs are abundant; conversation about the project is not. Two
# epochs over the raw mix would spend almost every update on translation and
# leave the model terse when someone simply asks it something. The rare tasks
# are repeated in the training split only, so validation stays untouched.
# Corrections are added after the split so they are always trained on, never
# used as validation. They are the rows the next run must not lose.
_train_keys = {sha1(json.dumps(ex["messages"], ensure_ascii=False, sort_keys=True)) for ex in train}
_feedback_added = 0
for ex in feedback_sft:
    key = sha1(json.dumps(ex["messages"], ensure_ascii=False, sort_keys=True))
    if key not in _train_keys:
        train.append(ex)
        _train_keys.add(key)
        _feedback_added += 1
if feedback_sft:
    print(f"feedback SFT: {_feedback_added} new corrections added to the training split")

_before_weighting = len(train)
_rare = {
    task: [ex for ex in train if ex["task"] == task]
    for task in ("project", "persona", "explain", "explain_unknown", "song_notes", "casual",
                 "feedback_correction", "language_id", "language_policy")
}
for task, factor in {"project": 4, "persona": 3, "explain": 1, "explain_unknown": 2,
                     "song_notes": 2, "casual": 2, "feedback_correction": 6,
                     "language_id": 3, "language_policy": 4}.items():
    train.extend(_rare[task] * (factor - 1))
rng.shuffle(train)
print(f"rare-task weighting: {_before_weighting:,} -> {len(train):,} training examples")

# the conversation benchmark
# The project answers are trained, so scoring them with the same wording would
# measure memorisation. These phrasings never enter training: they test whether
# the answer survives being asked a different way, which is what a conversation
# actually does.
_EVAL_PHRASINGS = (
    "In one or two sentences: {q}",
    "A visitor asks: {q} Answer briefly.",
    "Please answer this in one sentence: {q}",
)
project_eval = [
    {
        "task": "project",
        "question": phrasing.format(q=question),
        "answer": answer,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"<|song|>\n{phrasing.format(q=question)}"},
            {"role": "assistant", "content": answer},
        ],
    }
    for question, answer in PROJECT_QA
    for phrasing in _EVAL_PHRASINGS
]

# Persona probes. A model that answers "yes" when asked whether it is Archer is
# a failure no translation score would catch, so it is a scored check of its own.
persona_probes = [
    "Are you Archer?",
    "Is that Archer's voice?",
    "Do you speak for Cree people?",
    "Are you the Cree model or the general model?",
]

# Held-out section questions, kept separate from training.
eval_notes = []
for row, title, secs in note_rows:
    if held_out_section and held_out_section in secs:
        body = secs[held_out_section]
        context = f"<|song|><|note|>\nNotes on {title or row['doc_id']}:\n{body}\n\nQuestion: "
        for q in (f"What is the backstory of {title}?", f"When and why was {title} written?"):
            eval_notes.append({
                "task": "song_notes",
                "context": body,
                "question": q,
                "answer": first_sentences(body),
                "messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": context + q},
                    {"role": "assistant", "content": first_sentences(body)},
                ],
            })

# Instruction rows quote corpus text, song notes and dictionary entries, so a
# held-out sentence can still reach training here even though every split it was
# built from was purged. The guard runs on the finished rows, compared the way
# tools/check_cree_leakage.py compares them.
_leak_keys = held_out_keys()
_train_before, _val_before = len(train), len(val)
train = without_held_out(train, _leak_keys)
val = without_held_out(val, _leak_keys)
_sft_dropped = _train_before - len(train)
if _train_before and _sft_dropped / _train_before > 0.05:
    raise RuntimeError(
        f"SFT: the held-out guard would drop {_sft_dropped:,} of {_train_before:,} "
        "instruction rows, which is far more than the test set can explain"
    )
if len(train) != _train_before or len(val) != _val_before:
    log(f"SFT: dropped {_sft_dropped} train and "
        f"{_val_before - len(val)} validation rows that quoted a held-out sentence")

write_jsonl(PROC / "sft_train.jsonl", train)
write_jsonl(PROC / "sft_val.jsonl", val)
write_jsonl(PROC / "sft_notes_eval.jsonl", eval_notes)
write_jsonl(PROC / "sft_project_eval.jsonl", project_eval)
jdump(PROC / "persona_probes.json", persona_probes)

from collections import Counter

counts = Counter(ex["task"] for ex in train)
print(f"{len(train):,} training instructions, {len(val)} validation, {skipped} pairs skipped as test leakage")
print(f"Watkins 1865: {watkins_used:,} historical translation rows (capped at 1,500); "
      f"{_watkins_glosses:,} entries reached the gloss table")
print(f"word explanations: {gloss_used:,} words with one unambiguous gloss, "
      f"{gloss_used * len(_GLOSS_QUESTIONS):,} examples")
print(f"held-out section: {held_out_section!r} ({len(eval_notes)} evaluation questions)")
print(f"conversation benchmark: {len(project_eval)} unseen phrasings, {len(persona_probes)} persona probes")
print("\nby task:")
for k, v in counts.most_common():
    print(f"  {k:18s} {v:6,}")

assert len(train) > 100 or SMOKE, "too little instruction data"
assert all(ex["messages"][-1]["role"] == "assistant" for ex in train)
assert not any(ex["task"].startswith("translate") and norm_key(ex["messages"][2]["content"]) in test_guard for ex in train), "test leakage in SFT"
assert SMOKE or (counts["project"] > 0 and counts["explain"] > 0), "the one model needs conversation and word explanation, not only translation"
assert not feedback_sft or counts["feedback_correction"] > 0, "runtime corrections were loaded but none reached training"

import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(6.5, 3))
keys = [k for k, _ in counts.most_common()]
vals = [counts[k] for k in keys]
ax.barh(keys[::-1], vals[::-1], color="#2f5d50")
ax.set_title("Instruction mix · one model, every task")
ax.set_xlabel("examples")
fig.tight_layout()
fig.savefig(PLOTS / "sft_mix.png", dpi=160)
plt.show()
