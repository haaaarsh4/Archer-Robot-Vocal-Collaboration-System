#!/usr/bin/env python3
"""Check a Cree answer against the lexicon and the analyzer, then warn.

The guard itself lives in chat/cree_guard.py, because the chat app imports it.
This file is the command line around it: the same checks, on a prompt or a file
of prompts, for a person who wants to see what the guard would say.

    python tools/cree_guard.py --check
    python tools/cree_guard.py --prompt "Translate into Plains Cree: the dog runs"
    python tools/cree_guard.py --file prompts.txt --json --mode block
    python tools/cree_guard.py --check-text "atim pimipahtâw"

Exit status: 0 when the guard ran, 1 when the vocabulary file is missing, 2 when
Ollama cannot be reached.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chat.cree_guard import CreeGuard, check_text, load_vocabulary  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default=os.environ.get("CREE_MODEL", "archer-cree:14b"))
    ap.add_argument("--vocab", default=os.environ.get("CREE_ATTESTED", ""),
                    help="path to attested_words.txt (default: <work>/out/export/attested_words.txt)")
    ap.add_argument("--url", default=None, help="Ollama endpoint")
    ap.add_argument("--prompt", help="one prompt to answer")
    ap.add_argument("--file", help="file of prompts, one per line")
    ap.add_argument("--check-text", help="check one answer, without asking the model")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    ap.add_argument("--check", action="store_true", help="report the guard's state and exit")
    ap.add_argument("--num-predict", type=int, default=160)
    ap.add_argument("--mode", default="warn", choices=["warn", "block"])
    ap.add_argument("--retries", type=int, default=1)
    args = ap.parse_args()

    vocab_path = Path(args.vocab).expanduser() if args.vocab else \
        Path(os.environ.get("CREE_WORK", Path.home() / "cree-work")) / "out/export/attested_words.txt"
    if not vocab_path.exists():
        print(f"[guard] no vocabulary at {vocab_path}", file=sys.stderr)
        print("[guard] run the export stage, or pass --vocab", file=sys.stderr)
        return 1
    vocab = load_vocabulary(vocab_path)

    if args.check:
        guard = CreeGuard(args.model, vocab, args.url)
        print(f"vocabulary   {len(vocab):,} word forms  {vocab_path}")
        print(f"mode         {guard.mode}, retries {guard.retries}")
        print(f"refusal      {guard.refusal}")
        print("validity     lexicon OR analyzer (the Phase 1 metric)")
        return 0

    if args.check_text:
        invalid, analysable, syll = check_text(args.check_text, vocab)
        out = {"answer": args.check_text, "invalid": invalid,
               "analysable_only": analysable, "syllabics": syll}
        print(json.dumps(out, ensure_ascii=False, indent=1) if args.json else
              f"invalid: {invalid or 'none'}\nanalysable only: {analysable or 'none'}"
              f"\nsyllabics: {syll}")
        return 0

    prompts: list[str] = []
    if args.prompt:
        prompts.append(args.prompt)
    if args.file:
        prompts.extend(line.strip() for line in
                       Path(args.file).read_text(encoding="utf-8").splitlines() if line.strip())
    if not prompts:
        ap.error("pass --prompt, --file or --check-text")

    try:
        guard = CreeGuard(args.model, vocab, args.url, retries=args.retries, mode=args.mode)
        results = [guard.reply(p, args.num_predict) for p in prompts]
    except urllib.error.URLError as exc:
        print(f"[guard] cannot reach Ollama: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps({"results": [r.as_dict() for r in results],
                          "stats": guard.stats,
                          "refusal_rate": guard.refusal_rate},
                         ensure_ascii=False, indent=1))
    else:
        for prompt, result in zip(prompts, results):
            print(f"\nQ: {prompt[:200]}")
            print(f"A ({result.action}, {result.attempts} attempt(s)): {result.answer[:600]}")
            for warning in result.warnings:
                print(f"   warning: {warning}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
