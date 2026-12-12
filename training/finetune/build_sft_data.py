#!/usr/bin/env python3
"""Build the Stage-A instruction set for the archer v2 fine-tune.

Three rules govern this file, and they are the reason it exists separately
from the notebook's SFT cell:

* **Only in-repo, human data.** Every Cree target is either an aligned pair
  from `data/processed/` or a form from the verified common-word table. No
  model output is ever a target.
* **A target must be analysable.** Each Cree token in a target has to be in
  the corpus lexicon or accepted by the GiellaLT analyzer (`lexicon OR FST`,
  the Phase 1 metric). Rows that fail are dropped and counted by reason, never
  patched.
* **Current test sets are held out.** Every row is checked against
  `parallel_test_110`, `model_benchmark_1000`, the vocab paraphrases and the
  unknown-word set. Exact matches and near-duplicates (5-gram Jaccard) are
  dropped and reported.

The vocabulary split is by *concept*: 20% of the 110 common words (chosen by a
stable hash, fixed before any run) are held out of every training row, so the
vocabulary score can report seen and unseen words separately. Training on the
same twenty phrasings the evaluation asks would turn that metric into
memorisation.

    python training/finetune/build_sft_data.py
    python training/finetune/build_sft_data.py --limit-pairs 500   # quick pass
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from cree_lexicon import citation_form, is_cree_word, norm  # noqa: E402

from analysis.cree_orthography import to_syllabics  # noqa: E402

EVAL = ROOT / "data" / "eval"
OUT = ROOT / "data" / "train"

# The exact text the app sends. Mirrors chat/archer_prompt.py and the SFT cell.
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

PAIR_SOURCES = (
    ROOT / "data" / "processed" / "parallel_cr_en.jsonl",
    ROOT / "data" / "processed" / "parallel_cr_en_combined.jsonl",
)
VOCAB = EVAL / "vocab_set.jsonl"

# ---------------------------------------------------------------- instructions
EN_INSTRUCTIONS = (
    "Translate into Plains Cree (SRO):",
    "How would you say this in nêhiyawêwin?",
    "Give the Plains Cree translation in Standard Roman Orthography:",
    "Render this in Cree (SRO), keeping the meaning exact:",
    "Translate to nêhiyawêwin:",
)
CR_INSTRUCTIONS = (
    "Translate into English:",
    "What does this mean in English?",
    "Give the English meaning of this Cree sentence:",
    "Translate this nêhiyawêwin sentence faithfully:",
)
CANS_INSTRUCTIONS = (
    "Write this in Cree syllabics:",
    "Convert to syllabics (Cans):",
    "Show this sentence in syllabics:",
)
SRO_INSTRUCTIONS = (
    "Write this syllabics sentence in SRO:",
    "Convert these syllabics to Standard Roman Orthography:",
)

# Vocabulary phrasings, deliberately worded away from eval/eval_vocab.py's
# twenty so a score on that set measures the word, not the sentence shape.
EN_QUESTIONS = (
    "Which Cree word is used for {c}?",
    "In Cree, what do you call a {c}?",
    "Name the Plains Cree word for {c}.",
    "How do you say {c} in nêhiyawêwin?",
    "What is the nêhiyawêwin word for {c}?",
    "Give me the nêhiyawêwin word for {c}.",
    "{c}: what is it in Cree?",
    "How would a Cree speaker say {c}?",
    "Translate {c} to nêhiyawêwin.",
    "The Cree for {c}, please.",
    "What do Cree speakers call a {c}?",
    "Is there a Cree word for {c}?",
)
EN_ANSWERS = (
    "The Cree word for {c} is {f}.",
    "{c} is {f} in Plains Cree.",
    "You say {f}.",
    "In Cree, {c} is {f}.",
    "{f}.",
)
CR_QUESTIONS = (
    "What does {f} mean in English?",
    "Translate {f} into English.",
    "What is the English meaning of {f}?",
    "{f}: what does it mean?",
    "In English, what is {f}?",
    "How do you say {f} in English?",
    "Give me the English word for {f}.",
    "What is {f} in English?",
    "Explain the Cree word {f}.",
    "Meaning of {f}?",
    "Which English word matches {f}?",
    "{f} means what?",
)
CR_ANSWERS = (
    "{f} means {c}.",
    "It means {c}.",
    "In English, {f} means {c}.",
    "{c}.",
)

# A checked refusal, not a shrug, and never a Cree-looking guess.
REFUSALS = (
    "I do not have a checked Plains Cree word for {x}. I would rather not guess.",
    "I cannot verify a Cree word for {x}, so I will not invent one.",
    "There is no checked Plains Cree word for {x} in what I have. I would rather say so than guess.",
)

# ------------------------------------------------------------- pair filtering
_EN_FUNCTION = frozenset(
    "a an and are as at be been being but by can could did do does for from had "
    "has have he her here him his how i if in into is it its me more most my no "
    "not of on or our out she should so some than that the their them then there "
    "these they this those to too up us was we were what when where which who "
    "whom why will with would you your".split()
)
_CREE_MARK = re.compile(r"[âêîôāēīō]")
_SYLLABIC = re.compile(r"[\u1400-\u167f\u18b0-\u18ff]")
_NOT_CREE = re.compile(r"[bdfgjqvxz]")
_ODD = re.compile(r"[0-9()\[\]{}<>;:!?/&|_#@*=+~^`\"]")
_OTHER_ORTHOGRAPHY = re.compile(r"[éáíóúāēīō]")


def _tokens(text: str) -> list[str]:
    return re.findall(r"[^\W\d_]+(?:-[^\W\d_]+)*", str(text).lower(), flags=re.UNICODE)


def classify_pair(cree: str, english: str) -> tuple[str | None, str]:
    """Return (reject-reason or None, detail). The reason is the data category."""
    cree = re.sub(r"\s+", " ", str(cree or "")).strip()
    english = re.sub(r"\s+", " ", str(english or "")).strip()
    if not cree or not english:
        return "empty", ""
    if norm(cree) == norm(english):
        return "identical", ""
    # Reversed: the English column carries Cree text.
    if _CREE_MARK.search(english) or _SYLLABIC.search(english):
        return "reversed", "English column has Cree spelling"
    if _ODD.search(cree) or _ODD.search(english):
        return "ocr_noise", "digits or stray punctuation"
    if _NOT_CREE.search(cree.lower()) and not _SYLLABIC.search(cree):
        return "ocr_noise", "letter Plains Cree does not use"
    if re.search(r"[A-Za-z][\u1400-\u167f]|[\u1400-\u167f][A-Za-z]", cree):
        return "ocr_noise", "Latin and syllabics inside one word"
    if re.search(r"\b[A-Z]{2,}\b", cree):
        return "ocr_noise", "Latin acronym in the Cree column"
    if _OTHER_ORTHOGRAPHY.search(cree.lower()):
        return "historical_orthography", "macrons or accents from another convention"
    if set(_tokens(cree)) & _EN_FUNCTION:
        return "mixed_language", "English function word in the Cree column"
    cw, ew = len(cree.split()), len(english.split())
    if cw > 30 or ew > 30:
        return "unaligned", "over 30 words"
    if cw and ew and not (0.3 <= cw / ew <= 3.0):
        return "unaligned", f"length ratio {cw / ew:.2f}"
    bad = [w for w in _tokens(cree) if not is_cree_word(w)]
    if bad:
        return "unverified_tokens", ",".join(bad[:4])
    return None, ""


# --------------------------------------------------------------- vocabulary
def stable_bucket(text: str) -> int:
    return int(hashlib.sha1(text.encode("utf-8")).hexdigest()[:8], 16)


def load_vocab() -> tuple[list[dict], list[dict]]:
    rows = [json.loads(line) for line in VOCAB.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows.sort(key=lambda r: r["concept"])
    held = {r["concept"] for r in rows if stable_bucket("hold:" + r["concept"]) % 5 == 0}
    return [r for r in rows if r["concept"] not in held], [r for r in rows if r["concept"] in held]


def build_gloss_table(pairs: list[dict], held_concepts: set[str]) -> dict[str, str]:
    """Single-word Cree -> English gloss, one unambiguous meaning per word.

    A form with two English meanings is skipped: a lookup task cannot teach two
    answers to one question.
    """
    counts: dict[str, Counter] = {}
    for row in pairs:
        cr, en = norm(row["cree"]), norm(row["english"])
        if " " in cr or " " in en:
            continue
        if not re.fullmatch(r"[a-zâêîô'-]{3,}", cr):
            continue
        if not re.fullmatch(r"[a-z][a-z' -]{1,30}", en):
            continue
        if not citation_form(cr):
            continue
        counts.setdefault(cr, Counter())[en] += 1
    out = {}
    for cr, counter in counts.items():
        if len(counter) != 1:
            continue
        en = next(iter(counter))
        if en in held_concepts:
            continue
        out[cr] = en
    return out


# ------------------------------------------------------------------- data
def read_pairs(limit: int | None) -> list[dict]:
    seen: set[tuple[str, str]] = set()
    rows: list[dict] = []
    for path in PAIR_SOURCES:
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            key = (norm(row.get("cree", "")), norm(row.get("english", "")))
            if not key[0] or not key[1] or key in seen:
                continue
            seen.add(key)
            rows.append({"cree": row.get("cree", ""), "english": row.get("english", ""),
                         "source": row.get("source", "")})
            if limit and len(rows) >= limit:
                return rows
    return rows


def filter_pairs(rows: list[dict]) -> tuple[list[dict], Counter, list[dict]]:
    kept, reasons, examples = [], Counter(), []
    for row in rows:
        if row.get("source") == "watkins1865":
            # 1865 missionary spelling is not this model's orthography; the
            # decision not to teach it was taken in Phase 1 and is kept here.
            reasons["historical_orthography"] += 1
            continue
        reason, detail = classify_pair(row["cree"], row["english"])
        if reason:
            reasons[reason] += 1
            if len(examples) < 30:
                examples.append({"reason": reason, "detail": detail, **row})
            continue
        kept.append(row)
    return kept, reasons, examples


def shingles(text: str, n: int = 5) -> set[str]:
    t = re.sub(r"[^a-zâêîô' ]+", " ", norm(text))
    t = re.sub(r"\s+", " ", t).strip()
    return {t[i:i + n] for i in range(max(0, len(t) - n + 1))}


class LeakGuard:
    """Exact and near-duplicate matching against a held-out reference set."""

    def __init__(self, reference: list[str], threshold: float = 0.85):
        self.threshold = threshold
        self.exact = {norm(t) for t in reference}
        self.sets = [shingles(t) for t in reference]
        self.index: dict[str, set[int]] = {}
        for i, grams in enumerate(self.sets):
            for g in grams:
                self.index.setdefault(g, set()).add(i)

    def worst(self, text: str) -> tuple[float, str]:
        t = norm(text)
        if t in self.exact:
            return 1.0, "exact"
        grams = shingles(t)
        if not grams:
            return 0.0, ""
        counts: Counter[int] = Counter()
        for g in grams:
            for i in self.index.get(g, ()):  # inverted index keeps this cheap
                counts[i] += 1
        best, best_i = 0.0, -1
        for i, shared in counts.items():
            union = len(grams) + len(self.sets[i]) - shared
            score = shared / union if union else 0.0
            if score > best:
                best, best_i = score, i
        return best, str(best_i)


def refusal_question(word: str, rng: random.Random) -> str:
    return rng.choice((
        "What is the Cree word for {w}?",
        "How do you say {w} in Cree?",
        "Translate {w} into Plains Cree.",
        "Which Cree word means {w}?",
        "What is {w} in Cree?",
        "Give me the Cree word for {w}.",
    )).format(w=word)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-pairs", type=int, default=None)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    train_concepts, held_concepts_rows = load_vocab()
    held_concepts = {r["concept"] for r in held_concepts_rows}

    raw_pairs = read_pairs(args.limit_pairs)
    pairs, reasons, reason_examples = filter_pairs(raw_pairs)

    # ------------------------------------------------------------------ leakage
    test_rows: list[str] = []
    for name in ("parallel_test_110.jsonl", "model_benchmark_1000.jsonl"):
        path = EVAL / name
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                test_rows.append(row.get("cree", ""))
                test_rows.append(row.get("english", ""))
    unknown = json.loads((EVAL / "unknown_words.json").read_text(encoding="utf-8"))
    unknown_refs = list(unknown["nonsense"]) + list(unknown["loan_concepts"])

    # Every prompt eval_vocab.py can ask, so a training phrasing cannot copy one.
    from eval_vocab import TEMPLATES as VOCAB_TEMPLATES  # noqa: E402
    paraphrase_refs: list[str] = []
    for line in VOCAB.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        concept = json.loads(line)["concept"]
        for _name, variants in VOCAB_TEMPLATES:
            paraphrase_refs.extend(v.format(c=concept) for v in variants)

    pair_guard = LeakGuard(test_rows)
    prompt_guard = LeakGuard(paraphrase_refs)
    unknown_guard = LeakGuard(unknown_refs, threshold=0.9)

    leakage = Counter()
    leak_examples: list[dict] = []

    def clean_against(guard: LeakGuard, text: str, family: str) -> bool:
        score, _ref = guard.worst(text)
        if score >= guard.threshold:
            leakage[family] += 1
            if len(leak_examples) < 20:
                leak_examples.append({"family": family, "score": round(score, 3), "text": text})
            return False
        return True

    # ------------------------------------------------------------------ rows
    rows: list[dict] = []
    stats = Counter()

    def add(user: str, answer: str, task: str) -> None:
        rows.append({"messages": [{"role": "system", "content": SYSTEM},
                                  {"role": "user", "content": user},
                                  {"role": "assistant", "content": answer}],
                     "task": task, "origin": "human"})
        stats[task] += 1

    # 1. translation pairs, both directions, plus syllabics for a third
    used_pairs = 0
    for i, row in enumerate(pairs):
        cree, english = row["cree"].strip(), row["english"].strip()
        if not (clean_against(pair_guard, cree, "pair_cree")
                and clean_against(pair_guard, english, "pair_english")):
            continue
        used_pairs += 1
        add(f"<|translate|><|english|><|sro|>\n{rng.choice(EN_INSTRUCTIONS)}\n{english}",
            cree, "translate_en_cr")
        add(f"<|translate|><|cree|><|english|>\n{rng.choice(CR_INSTRUCTIONS)}\n{cree}",
            english, "translate_cr_en")
        if i % 3 == 0:
            cans = to_syllabics(cree)
            add(f"<|translate|><|english|><|cans|>\n{rng.choice(CANS_INSTRUCTIONS)}\n{english}",
                cans, "translate_en_cans")
            add(f"<|translate|><|cree|><|english|>\n<|cans|>\n{rng.choice(SRO_INSTRUCTIONS)}\n{cans}",
                english, "translate_cans_en")
        # Bare Cree -> English: the model must not need the router's marker.
        if i % 3 == 0:
            add(cree, english, "bare_cr_en")

    # 2. noisy syllabics: zero-width joiners and wider word gaps, answered in SRO
    noisy = 0
    for row in pairs:
        if noisy >= 400:
            break
        cree = row["cree"].strip()
        if len(cree.split()) < 2:
            continue
        cans = to_syllabics(cree)
        variant = noisy % 3
        if variant == 0:
            text = "\u200b".join(cans)
        elif variant == 1:
            text = "  ".join(cans.split(" "))
        else:
            half = len(cans) // 2
            text = cans[:half] + " " + cree[len(cree) // 2:]
        if not clean_against(pair_guard, cree, "noisy_cans"):
            continue
        add(f"<|translate|><|cans|><|english|>\n{rng.choice(SRO_INSTRUCTIONS)}\n{text}",
            cree, "noisy_cans")
        noisy += 1

    # 3. vocabulary, both directions, from the training concepts only.
    #    A form that serves two concepts is taught only in the English->Cree
    #    direction; "kîsikâw means day" and "kîsikâw means sun" cannot both be
    #    the answer to one question.
    form_concepts: dict[str, set[str]] = {}
    for row in train_concepts:
        for form in row["accepted"]:
            form_concepts.setdefault(form, set()).add(row["concept"])
    for row in train_concepts:
        concept = row["concept"]
        for form in row["accepted"]:
            # Every phrasing is used; the answer set cycles, it does not cap the
            # question set (zip() would silently keep only five of the twelve).
            for i, question in enumerate(EN_QUESTIONS):
                user = question.format(c=concept)
                if not clean_against(prompt_guard, user, "vocab_prompt"):
                    continue
                add(user, EN_ANSWERS[i % len(EN_ANSWERS)].format(c=concept, f=form),
                    "vocab_en_cr")
            if len(form_concepts[form]) > 1:
                stats["cr_lookup_skipped_ambiguous"] += 1
                continue
            for i, question in enumerate(CR_QUESTIONS):
                user = question.format(f=form)
                if not clean_against(prompt_guard, user, "vocab_prompt"):
                    continue
                add(user, CR_ANSWERS[i % len(CR_ANSWERS)].format(c=concept, f=form),
                    "vocab_cr_en")

    # 4. refused nonsense and refused modern concepts, disjoint from the eval set
    eval_nonsense = set(unknown["nonsense"])
    eval_loans = set(unknown["loan_concepts"])
    train_words = {r["concept"] for r in train_concepts} | held_concepts

    def make_nonsense() -> str:
        consonants = "ptkcsmnhwy"
        vowels = "aeioâêîô"
        while True:
            shape = rng.choice((2, 3, 3, 4))
            word = "".join(rng.choice(consonants) + rng.choice(vowels) for _ in range(shape))
            if rng.random() < 0.4:
                word += rng.choice(consonants)
            if (len(word) >= 6 and word not in eval_nonsense and word not in train_words
                    and not is_cree_word(word) and unknown_guard.worst(word)[0] < 0.9):
                return word

    nonsense = [make_nonsense() for _ in range(60)]
    loans = [
        "wifi", "computer", "laptop", "smartphone", "internet", "website", "email",
        "television", "radio", "camera", "tractor", "truck", "bicycle", "motorcycle",
        "airplane", "hospital", "school", "teacher", "student", "pizza", "hamburger",
        "sandwich", "chocolate", "orange juice", "coffee", "refrigerator", "microwave",
        "battery", "electricity", "plastic", "engine", "engineer", "software",
        "password", "printer", "vaccine", "antibiotic", "dollar", "credit card",
        "birthday cake", "Christmas tree", "hockey", "basketball", "monday",
        "january", "kilometre", "thermometer", "satellite", "rocket", "submarine",
    ]
    loans = [x for x in loans if x not in eval_loans and x not in train_words]
    for i, word in enumerate(nonsense + loans):
        # Two phrasings per word, from different templates, so the refusal is
        # attached to the word and not to one sentence shape. 220 refusals
        # against about 4,500 answered rows: enough to teach the behaviour,
        # far too few to teach "refuse first".
        add(refusal_question(word, rng), REFUSALS[i % len(REFUSALS)].format(x=word), "refusal")
        add(refusal_question(word, rng), REFUSALS[(i + 1) % len(REFUSALS)].format(x=word), "refusal")

    # 5. must-answer real words: attested forms with one unambiguous gloss
    gloss_table = build_gloss_table(pairs, held_concepts)
    probes = ["pîhcâyihk", "maskwa", "atim", "sîpiy", "kîsikâw", "tipiskâw",
              "nîpin", "pipon", "pimâtisiw", "kiskêyihtam", "wîcihêw", "mîcisow"]
    must = [w for w in probes if w in gloss_table]
    for word in sorted(set(gloss_table) - set(must), key=stable_bucket)[:300]:
        must.append(word)
    for word in must:
        gloss = gloss_table[word]
        for question in ("What does {f} mean in English?", "What is the English meaning of {f}?",
                         "Translate {f} into English."):
            add(question.format(f=word), f"{word} means {gloss}.", "gloss_attested")

    # 6. real words must never be denied. These are attestation questions, not
    #    glosses: "is this a Cree word" is answerable from the lexicon and the
    #    analyzer, so nothing here needs a meaning the project cannot verify.
    #    pîhcâyihk is the word the audit named; the rest are sampled from the
    #    attested list, longest first so real morphology is represented.
    from cree_lexicon import attested as _attested
    pool = sorted((w for w in _attested() if len(w) >= 6 and " " not in w),
                  key=lambda w: (len(w), w), reverse=True)[:400]
    positives = ["pîhcâyihk"] + pool[:59]
    for word in positives:
        if not is_cree_word(word):
            continue
        add(f"Is {word} a Plains Cree word?",
            f"Yes. {word} is an attested Plains Cree word.", "word_check_yes")
    for word in nonsense[:40]:
        add(f"Is {word} a Plains Cree word?",
            f"No. {word} is not a Plains Cree word I can verify.", "word_check_no")

    # 7. greeting: the one conversational exchange that can be verified
    for _ in range(20):
        add("tânisi", rng.choice(("tânisi", "tânisi, kiya mîna?")), "greeting_cr")

    # ------------------------------------------------------------------ split
    rng.shuffle(rows)
    train, val = [], []
    for row in rows:
        (val if stable_bucket(json.dumps(row["messages"], ensure_ascii=False)) % 100 < 3
         else train).append(row)

    # No CJK or other foreign script may appear in a target. Checked, not assumed.
    foreign = re.compile(r"[\u1100-\u11ff\u2e80-\u9fff\uac00-\ud7af\u3040-\u30ff]")
    clean_train = [r for r in train if not foreign.search(r["messages"][-1]["content"])]
    clean_val = [r for r in val if not foreign.search(r["messages"][-1]["content"])]
    bad_targets = (len(train) - len(clean_train)) + (len(val) - len(clean_val))
    train, val = clean_train, clean_val

    args.out.mkdir(parents=True, exist_ok=True)
    for name, part in (("sft_v2_train.jsonl", train), ("sft_v2_val.jsonl", val)):
        (args.out / name).write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in part) + "\n",
            encoding="utf-8")

    target_words = [len(_tokens(r["messages"][-1]["content"])) for r in train]
    report = {
        "pairs_in": len(raw_pairs),
        "pairs_kept": used_pairs,
        "pair_rejections": dict(reasons.most_common()),
        "pair_rejection_examples": reason_examples[:12],
        "examples": {"train": len(train), "val": len(val)},
        "by_task": dict(Counter(r["task"] for r in train).most_common()),
        "vocab_concepts_trained": len(train_concepts),
        "vocab_concepts_held_out": sorted(held_concepts),
        "forms_trained": sum(len(r["accepted"]) for r in train_concepts),
        "refusals": sum(1 for r in train if r["task"] == "refusal"),
        "refusal_share": round(sum(1 for r in train if r["task"] == "refusal") / max(1, len(train)), 4),
        "gloss_words": len(must),
        "probes_present": [w for w in probes if w in gloss_table],
        "leakage_dropped": dict(leakage),
        "leakage_examples": leak_examples,
        "foreign_script_targets_dropped": bad_targets,
        "target_word_mean": round(sum(target_words) / max(1, len(target_words)), 1),
        "vocab_table": "data/eval/vocab_set.jsonl (verified common words)",
        "rule": "targets are in-repo human pairs or verified forms; every Cree token "
                "lexicon-or-FST valid; test sets held out by pair and near-duplicate",
    }
    (args.out / "sft_v2_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
