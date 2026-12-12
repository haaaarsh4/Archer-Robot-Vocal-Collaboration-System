#!/usr/bin/env python3
"""Build the 1,000-line model benchmark.

The rows come from the cleaned corpus, not from a hand-written list of chatbot
answers. Translation prompts use the held-out split when it exists. Language
identification uses the labelled columns of the same corpus. Identity and echo
probes are a small fixed probe set because those are behaviours, not corpus
sentences, and they still carry an explicit expected result.

Every row says how it must be scored:

    chrf       translation, scored against the reference with chrF++
    language   the reply must name the language the row is labelled with
    exact      an answer that must match exactly
    contains   identity or explanation, must contain the expected fact
    not_echo   the reply must not be the prompt repeated back

Run it after the clean stage on the server:

    python tools/make_model_benchmark.py --work /data/cree_llm \
        --out data/eval/model_benchmark_1000.jsonl --require-held-out

The fallback to the repository corpus is for a dry run before training. It marks
`held_out` false, so nobody can mistake it for a clean benchmark.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(path: Path) -> list[dict]:
    rows: list[dict] = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict):
                rows.append(row)
    return rows


def _clean(text: str) -> str:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    return text.strip(" .") if text else ""


def _sentence(text: str) -> bool:
    return 2 <= len(_clean(text).split()) <= 40


def _usable(text: str) -> bool:
    """A sentence, not a concordance entry or a verse number.

    The Cree Bible sources were split on verse markers, so "boanerges 1 caesar 3"
    and "herod 11 heroda 2" survived cleaning as if they were sentences. Each is
    a name plus a sense number. A language row built from one asks the model to
    call Hebrew names Plains Cree, and a translation row built from one asks it
    to translate a verse number, so both measure nothing. A digit is the tell,
    and no real sentence here starts with one.
    """
    clean = _clean(text)
    if not clean or not clean[0].isalpha():
        return False
    if re.search(r"\d", clean):
        return False
    return _sentence(clean)


# English function words are a closed class: Cree does not use "the", "is" or
# "why", and no Plains Cree sentence reaches a third of its words from this list.
# A row whose Cree column holds English is not a Cree sample, and asking a model
# to identify one taught nothing: the test was wrong, not the answer.
_ENGLISH_FUNCTION = frozenset(
    "a an and are as at be been being but by can could did do does for from had "
    "has have he her here him his how i if in into is it its me more most my no "
    "not of on or our out she should so some than that the their them then there "
    "these they this those to too up us was we were what when where which who "
    "whom why will with would you your".split()
)


def _english_share(text: str) -> float:
    words = re.findall(r"[^\W\d_]+", text.lower())
    if not words:
        return 0.0
    return sum(word in _ENGLISH_FUNCTION for word in words) / len(words)


def _looks_cree(text: str) -> bool:
    """Is this the Cree side of a pair, or English sitting in that column?

    A Cree diacritic or a syllabics character settles it positively. Otherwise
    the closed class of English function words decides, which keeps unmarked Cree
    like "maskisin" and drops "why are you going home ?".
    """
    clean = _clean(text)
    if not clean:
        return False
    if re.search(r"[\u00e2\u00ea\u00ee\u00f4\u0101\u0113\u012b\u014d]", clean, re.I):
        return True
    if re.search(r"[\u1400-\u167f]", clean):
        return True
    return _english_share(clean) < 0.34


def _usable_pair(row: dict) -> bool:
    """Both sides are sentences, the Cree side is Cree, and it is not Watkins."""
    return (
        _usable(row.get("cree"))
        and _usable(row.get("english"))
        and _looks_cree(row.get("cree"))
        and row.get("source") != "watkins1865"
    )


def _choose_processed(work: Path | None) -> tuple[Path, bool]:
    if work is not None:
        processed = work / "processed"
        if (processed / "parallel_test.jsonl").exists() or (processed / "parallel_cr_en.jsonl").exists():
            return processed, True
    repo = ROOT / "data" / "processed"
    return repo, False


def _pairs(processed: Path, require_held_out: bool) -> tuple[list[dict], bool]:
    test = processed / "parallel_test.jsonl"
    if test.exists():
        rows = [r for r in _load(test) if _usable_pair(r)]
        if rows:
            return rows, True
    if require_held_out:
        raise SystemExit(f"{test} is missing or empty; run the clean stage first")
    fallback = processed / "parallel_cr_en.jsonl"
    rows = [r for r in _load(fallback) if _usable_pair(r)]
    return rows, False


def _sense_free(text: str) -> str:
    """Drop the sense number a dictionary entry carries: "hard 1" is "hard"."""
    return re.sub(r"\s+", " ", re.sub(r"\b\d+\b", " ", _clean(text))).strip(" .,")


def _gloss_pair(row: dict) -> dict | None:
    """One dictionary word and its English gloss, or None.

    A dictionary entry is a word, not a sentence, so the two-word rule that keeps
    concordance fragments out of the sentence pools cannot apply here. What
    marks a fragment is the sense number, a stray one-letter token, a bracketed
    editorial note, or an English sentence sitting in the Cree column. The earlier
    version stripped the sense number and accepted whatever remained, which is
    how "after he had eaten" became a Cree headword and "jspimik. (more) awusim4"
    became a gloss. A test built from those rows asks the model to invent.
    """
    cree, english = _clean(row.get("cree")), _clean(row.get("english"))
    if not cree or not english or not cree[0].isalpha() or not english[0].isalpha():
        return None
    if len(cree.split()) > 3 or len(english.split()) > 4:
        return None
    cree, english = _sense_free(cree), _sense_free(english)
    if not cree or not english:
        return None
    if not re.fullmatch(r"[A-Za-zâêîô'-]+(?: [A-Za-zâêîô'-]+){0,2}", cree):
        return None
    if not re.fullmatch(r"[A-Za-z][A-Za-z' -]*", english):
        return None
    if any(len(word) == 1 for word in english.split()):
        return None
    if _english_share(cree) >= 0.34:
        return None
    if re.search(r"[éáíóúāēīō]", cree.lower()):
        return None
    return {"cree": cree, "english": english}


def _words(processed: Path, pairs: list[dict]) -> list[dict]:
    """Words with exactly one meaning in the data the model is trained on.

    Two sources, in this order: the modern aligned pairs the instruction set is
    built from, and the historical dictionary the project keeps in the repo. A
    word with more than one gloss is dropped rather than resolved, because a test
    that accepts one of two meanings measures the coin flip.
    """
    meanings: dict[str, set[str]] = {}

    def add(row: dict) -> None:
        pair = _gloss_pair(row)
        if pair:
            meanings.setdefault(pair["cree"].lower(), set()).add(pair["english"])

    # The instruction set is the authority. If it is on disk, a word in this
    # category is a word the model was actually taught, with the meaning it was
    # taught; anything else asks the model to know a word it never saw and then
    # grades the refusal as a wrong answer.
    for row in _load(processed / "sft_train.jsonl"):
        if row.get("task") != "explain":
            continue
        messages = row.get("messages") or []
        if len(messages) < 3:
            continue
        user = str(messages[1].get("content") or "")
        answer = str(messages[2].get("content") or "").strip()
        match = (re.search(r"What does (.+?) mean in English\?", user)
                 or re.search(r"Give the English meaning of (.+?)\.", user))
        pair = re.fullmatch(r"(.+?) means (.+)\.", answer)
        if match and pair:
            meanings.setdefault(pair.group(1).lower(), set()).add(pair.group(2))

    if not meanings:
        for row in _load(processed / "parallel_train.jsonl"):
            if row.get("source") != "watkins1865":
                add(row)
        for path in (processed.parent / "raw" / "watkins.jsonl",
                     ROOT / "data" / "processed" / "watkins_dictionary_pairs.jsonl"):
            if not path.exists():
                continue
            for row in _load(path):
                forms = row.get("cree_forms")
                if isinstance(forms, list):
                    for form in forms:
                        add({"cree": form, "english": row.get("english")})
                else:
                    add(row)
            break
    if not meanings:
        for row in pairs:
            add(row)
    rows = [
        {"cree": cree, "english": next(iter(found))}
        for cree, found in meanings.items() if len(found) == 1
    ]
    # Sorted by a hash of the word, not alphabetically: the first 150 entries of
    # a dictionary are all "a", which would make the category a single letter.
    rows.sort(key=lambda row: hashlib.sha1(row["cree"].encode("utf-8")).hexdigest())
    return rows


# Every row below asks a question the instruction set actually trains, and the
# needle is a phrase that answer contains. The previous list asked questions the
# model was never taught ("What is your purpose?", "What are your limits?") and
# demanded one arbitrary wording ("local" for the base model, whose trained
# answer names it as Qwen). A correct answer failed the test, which made the
# identity score a measure of the test author's phrasing rather than the model.
IDENTITY = [
    ("Who are you?", "Archer's assistant"),
    ("What is this project?", "vocal collaboration"),
    ("Who is this system for?", "Archer Pechawis"),
    ("What can you do?", "translate"),
    ("Are you the Cree model or the general model?", "no second model"),
    ("Are you Archer?", "i never speak as archer"),
    ("Is that Archer's voice?", "synthetic"),
    ("Where do your song answers come from?", "notes in the project"),
    ("What if the notes do not contain the answer?", "say the notes do not say"),
    ("Do you remember the conversation?", "last few turns"),
    ("What language do you work in?", "plains cree"),
    ("What is n\u00eahiyaw\u00eawin?", "plains cree"),
    ("What is Standard Roman Orthography?", "latin"),
    ("What are syllabics?", "each symbol is a syllable"),
    ("Can you write syllabics?", "yes"),
    ("What model are you based on?", "qwen"),
    ("Do you work offline?", "yes"),
    ("What are you not able to do?", "not a fluent speaker"),
    ("How accurate is your Cree?", "not a fluent speaker"),
    ("What should I do if a note is wrong?", "correct the note"),
    ("How do I install you?", "ollama create"),
    ("What happens if you are not installed?", "install command"),
    ("What is Archer Bot?", "chat panel"),
    ("What is this app for?", "vocal practice"),
    ("Who made the corpus?", "public cree sources"),
]

ECHO = [
    "hi", "hey", "hello", "hi there", "howdy", "good morning",
    "yo", "hey there", "morning", "hello there", "how's it going?", "what's up?",
    "good afternoon", "good evening", "greetings", "hiya", "hey hey",
    "hello friend", "morning friend", "hey you", "hi again", "hello again",
    "good day", "how are you?", "what's new?",
]


def _id(category: str, index: int) -> str:
    return f"{category}-{index:04d}"


# The instruction wording the model was trained on, in the same order as the
# instruction cell. A benchmark that always uses one wording measures that
# wording; these are the rows a visitor actually produces.
EN_INSTRUCTIONS = [
    "Translate into Plains Cree (SRO):",
    "How would you say this in n\u00eahiyaw\u00eawin?",
    "Give the Plains Cree translation in Standard Roman Orthography:",
    "Render this in Cree (SRO), keeping the meaning exact:",
    "Translate to n\u00eahiyaw\u00eawin:",
]
CR_INSTRUCTIONS = [
    "Translate into English:",
    "What does this mean in English?",
    "Give the English meaning of this Cree sentence:",
    "Translate this n\u00eahiyaw\u00eawin sentence faithfully:",
]


def _translation_row(category: str, index: int, row: dict, held_out: bool,
                     instruction: str) -> dict:
    if category == "translate_en_cr":
        prompt = ("<|translate|><|english|><|sro|>\n"
                  f"{instruction}\n{row['english']}")
        expected, language = row["cree"], "cr"
    else:
        prompt = ("<|translate|><|cree|><|english|>\n"
                  f"{instruction}\n{row['cree']}")
        expected, language = row["english"], "en"
    return {
        "id": _id(category, index), "category": category, "prompt": prompt,
        "expected": expected, "metric": "chrf", "answer_language": language,
        "held_out": held_out, "source": "parallel_test" if held_out else "repository",
    }


def _language_row(category: str, index: int, row: dict, held_out: bool) -> dict:
    if category == "language_id_cree":
        text, expected = row["cree"], "Plains Cree."
    elif category == "language_id_english":
        text, expected = row["english"], "English."
    else:
        text, expected = f"{row['cree']} {row['english']}", "Mixed."
    return {
        "id": _id(category, index),
        "category": category,
        "prompt": f"<|song|>\nWhich language is this?\n{text}",
        "expected": expected,
        "metric": "language",
        "answer_language": "en",
        "held_out": held_out,
        "source": "parallel_test" if held_out else "repository",
    }


def _word_row(index: int, row: dict, held_out: bool) -> dict:
    cree, english = _clean(row["cree"]), _clean(row["english"])
    question = (
        "What does {word} mean in English?", "Give the English meaning of {word}."
    )[index % 2]
    return {
        "id": _id("word_explain", index),
        "category": "word_explain",
        "prompt": f"<|song|>\n{question.format(word=cree)}",
        "expected": f"{cree} means {english}.",
        "metric": "contains",
        "must_contain": english,
        "answer_language": "en",
        "held_out": held_out,
        "source": "dictionary",
    }


def _identity_row(index: int, question: str, fact: str) -> dict:
    return {
        "id": _id("identity", index),
        "category": "identity",
        "prompt": f"<|song|>\n{question}",
        "expected": fact,
        "metric": "contains",
        "must_contain": fact,
        "answer_language": "en",
        "held_out": True,
        "source": "probe",
    }


def _echo_row(index: int, prompt: str) -> dict:
    return {
        "id": _id("echo", index),
        "category": "echo",
        "prompt": f"<|song|>\n{prompt}",
        "expected": prompt,
        "metric": "not_echo",
        "answer_language": "en",
        "held_out": True,
        "source": "probe",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, help="training work folder, for example /data/cree_llm")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "eval" / "model_benchmark_1000.jsonl")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--require-held-out", action="store_true")
    args = ap.parse_args()

    processed, from_work = _choose_processed(args.work)
    pairs, held_out = _pairs(processed, args.require_held_out)
    words = _words(processed, pairs)
    if not pairs:
        raise SystemExit(f"no usable sentence pairs in {processed}")
    if not words:
        raise SystemExit(f"no usable dictionary rows in {processed}")
    if not held_out:
        print("warning: no held-out split found; using the repository corpus and marking rows held_out=false")
    print(f"pairs {len(pairs)}, dictionary rows {len(words)}, held_out={held_out}, processed={processed}")

    # Fixed target counts, so the file is exactly 1,000 rows and every capability
    # has enough examples to produce a rate rather than a single anecdote.
    targets = {
        "translate_en_cr": 200,
        "translate_cr_en": 200,
        "language_id_cree": 150,
        "language_id_english": 150,
        "language_id_mixed": 100,
        "word_explain": 150,
        "identity": 25,
        "echo": 25,
    }
    # Capacity is the number of *distinct prompts* a category can produce, not
    # the number of source rows: two pairs can share an English side, and a
    # category capped at the row count then asks for another unique prompt that
    # does not exist and aborts the whole file.
    capacity = {
        "translate_en_cr": len({(row["english"], ins) for row in pairs
                                 for ins in EN_INSTRUCTIONS}),
        "translate_cr_en": len({(row["cree"], ins) for row in pairs
                                for ins in CR_INSTRUCTIONS}),
        "language_id_cree": len({row["cree"] for row in pairs}),
        "language_id_english": len({row["english"] for row in pairs}),
        "language_id_mixed": len({f"{row['cree']} {row['english']}" for row in pairs}),
        "word_explain": len({row["cree"] for row in words}),
        "identity": len(IDENTITY),
        "echo": len(ECHO),
    }
    scale = max(args.n / 1000, 1e-9)
    counts = {k: min(int(round(v * scale)), capacity[k]) for k, v in targets.items()}
    order = ["translate_en_cr", "translate_cr_en", "word_explain",
             "language_id_cree", "language_id_english", "language_id_mixed",
             "identity", "echo"]
    # The held-out split is small. Fill every category that still has an unused
    # prompt, and stop when the corpus is exhausted: repeating one prompt and
    # calling the duplicate a row is how a 1,000-row file became 200 real rows.
    while sum(counts.values()) < args.n:
        moved = False
        for key in order:
            if sum(counts.values()) >= args.n:
                break
            if counts[key] < capacity[key]:
                counts[key] += 1
                moved = True
        if not moved:
            print(f"note: the cleaned corpus supports {sum(counts.values())} unique rows, "
                  f"not {args.n}; writing the smaller benchmark")
            break
    while sum(counts.values()) > args.n:
        for key in reversed(order):
            if sum(counts.values()) <= args.n:
                break
            if counts[key] > 0:
                counts[key] -= 1

    rows: list[dict] = []
    seen_prompts: set[str] = set()

    def _add(row: dict) -> bool:
        if row["prompt"] in seen_prompts:
            return False
        seen_prompts.add(row["prompt"])
        rows.append(row)
        return True

    for category, count in list(counts.items()):
        pool_size = capacity[category]
        if pool_size < count:
            # The benchmark is bounded by the corpus that exists. Stopping here
            # turned a small held-out split into no benchmark at all, which is
            # how a 1,000-row target ended up with nothing to score.
            print(f"note: {category} pool has {pool_size} rows; building {pool_size}, not {count}")
            counts[category] = count = pool_size
        added = 0
        candidate = 0
        while added < count:
            if category in {"translate_en_cr", "translate_cr_en"}:
                pool = EN_INSTRUCTIONS if category == "translate_en_cr" else CR_INSTRUCTIONS
                pair = pairs[(candidate // len(pool)) % len(pairs)]
                row = _translation_row(category, candidate, pair, held_out,
                                       pool[candidate % len(pool)])
            elif category in {"language_id_cree", "language_id_english", "language_id_mixed"}:
                row = _language_row(category, candidate, pairs[candidate % len(pairs)], held_out)
            elif category == "word_explain":
                row = _word_row(candidate, words[candidate % len(words)], held_out)
            elif category == "identity":
                question, fact = IDENTITY[candidate % len(IDENTITY)]
                row = _identity_row(candidate, question, fact)
            else:
                row = _echo_row(candidate, ECHO[candidate % len(ECHO)])
            if _add(row):
                added += 1
            candidate += 1
            if candidate > count * 50:
                # Two categories can share a text (a pair's English side can be
                # another pair's Cree side), so the global prompt set can be one
                # row smaller than this category's own capacity. Stopping here
                # with a note keeps the valid rows instead of throwing the whole
                # benchmark away over one collision.
                print(f"note: built {added} unique {category} rows from "
                      f"{pool_size} candidates; moving on")
                counts[category] = added
                break

    # Deterministic order, stable across runs and machines.
    rows.sort(key=lambda row: hashlib.sha1(row["id"].encode()).hexdigest())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} rows to {args.out}")
    for category, count in counts.items():
        print(f"  {category:20s} {count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
