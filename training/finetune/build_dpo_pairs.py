#!/usr/bin/env python3
"""Stage B pair builder: gold answer vs a labelled bad answer from today's model.

The chosen side is always the gold instruction-set answer, whose Cree tokens
were already required to be lexicon-or-FST valid when the SFT data was built.
A model-generated Cree sentence is never a positive target: it can appear only
on the rejected side, and only when the analyzer or the vocabulary table labels
it wrong. That is the rule this file exists to enforce.

Rejected examples are kept only when the label is mechanical:

  invalid_token   a Cree-looking token in the reply is in neither the lexicon
                  nor the analyzer
  wrong_word      a vocabulary question answered with some other real Cree word
  not_refused     a nonsense or loan word answered as if it had a Cree form
  echo            a translation whose Cree side is the English input copied

    python training/finetune/build_dpo_pairs.py --limit 300
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
sys.path.insert(0, str(ROOT / "training" / "finetune"))

from cree_lexicon import is_cree_word, norm  # noqa: E402

from build_sft_data import EN_QUESTIONS, CR_QUESTIONS, load_vocab  # noqa: E402

DATA = ROOT / "data" / "train"
URL = "http://127.0.0.1:11434"
MODEL = "archer-cree:14b"
WORD = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*", re.UNICODE)
REFUSAL_MARK = re.compile(
    r"checked|verify|cannot|can not|no cree|not a (?:plains )?cree word|will not invent",
    re.IGNORECASE,
)


def ask(system: str, user: str, seed: int, temperature: float = 0.7) -> str:
    import requests

    body = {
        "model": MODEL,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
        "stream": False,
        "options": {"temperature": temperature, "seed": seed, "num_predict": 64},
    }
    for _ in range(3):
        try:
            r = requests.post(f"{URL}/api/chat", json=body, timeout=180)
            r.raise_for_status()
            return str(r.json()["message"]["content"]).strip()
        except Exception:
            time.sleep(2)
    return ""


def cree_tokens(text: str) -> list[str]:
    return [norm(w) for w in WORD.findall(str(text)) if re.search(r"[âêîô]", w.lower())
            or is_cree_word(w)]


def invalid_tokens(text: str) -> list[str]:
    return [w for w in cree_tokens(text) if not is_cree_word(w)]


def refusal_like(text: str) -> bool:
    return bool(REFUSAL_MARK.search(text))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--out", type=Path, default=DATA / "dpo_v2.jsonl")
    ap.add_argument("--seed", type=int, default=23)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    rows = [json.loads(line) for line in
            (DATA / "sft_v2_train.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    by_task: dict[str, list[dict]] = {}
    for row in rows:
        by_task.setdefault(row["task"], []).append(row)

    # One prompt per concept keeps the pairs from repeating the same word.
    seen_concepts: set[str] = set()
    vocab_prompts: list[dict] = []
    for row in by_task.get("vocab_en_cr", []):
        user = row["messages"][1]["content"]
        if user in seen_concepts:
            continue
        seen_concepts.add(user)
        vocab_prompts.append(row)
    rng.shuffle(vocab_prompts)

    wanted = min(args.limit, 300)
    picks: list[tuple[str, dict]] = []
    for row in vocab_prompts[: wanted // 2]:
        picks.append(("vocab_en_cr", row))
    for task, share in (("translate_en_cr", 0.25), ("translate_cr_en", 0.10),
                        ("gloss_attested", 0.10), ("refusal", 0.10)):
        pool = by_task.get(task, [])
        rng.shuffle(pool)
        picks.extend((task, row) for row in pool[: max(1, int(wanted * share))])
    picks = picks[:wanted]

    train_concepts, _held = load_vocab()
    accepted = {r["concept"]: set(r["accepted"]) for r in train_concepts}

    out, stats = [], Counter()
    for i, (task, row) in enumerate(picks):
        messages = row["messages"]
        system, user, gold = messages[0]["content"], messages[1]["content"], messages[2]["content"]
        for sample in range(args.samples):
            reply = ask(system, user, seed=rng.randrange(1_000_000))
            if not reply:
                stats["no_reply"] += 1
                continue
            reason = None
            bad = invalid_tokens(reply)
            if task == "refusal":
                if not refusal_like(reply) and cree_tokens(reply):
                    reason = "not_refused"
            elif bad:
                reason = "invalid_token"
            elif task == "vocab_en_cr":
                concept = user.split(" for ")[-1].rstrip("?.").lower() if " for " in user else ""
                forms = accepted.get(concept, set())
                if forms and not any(re.search(rf"(?<!\w){re.escape(f)}(?!\w)", norm(reply))
                                     for f in forms):
                    reason = "wrong_word"
            elif task == "translate_en_cr":
                if norm(reply).strip(" .") == norm(user.split("\n")[-1]).strip(" ."):
                    reason = "echo"
            if not reason:
                stats["kept_out"] += 1
                continue
            stats[reason] += 1
            if task != "refusal" and invalid_tokens(gold):
                stats["gold_invalid_skipped"] += 1
                continue
            out.append({
                "prompt": [messages[0], messages[1]],
                "chosen": gold,
                "rejected": reply,
                "reason": reason,
                "task": task,
                "model": MODEL,
            })
        if (i + 1) % 20 == 0:
            print(f"{i + 1}/{len(picks)} prompts, {len(out)} pairs", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out) + "\n",
                        encoding="utf-8")
    report = {
        "prompts": len(picks),
        "pairs": len(out),
        "labels": dict(stats.most_common()),
        "by_task": dict(Counter(r["task"] for r in out).most_common()),
        "rule": "chosen is always the gold instruction answer; rejected is a sampled "
                "reply labelled invalid by the lexicon/analyzer or the vocabulary table",
        "generator": f"{MODEL} via {URL}, temperature {0.7}",
    }
    args.out.with_suffix(".report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
