#!/usr/bin/env python3
"""Ship gate: does this run's Cree actually hold up?

The pipeline's three gates check routing -- that a Cree question gets a Cree
answer -- and nothing else. They pass on a model that writes fluent-looking
Cree made of invented words, which is the failure mode that matters most for a
low-resource language, so this reads the run's own CreeBench artifacts and
refuses to call the model finished when:

  lexicon_validity  the share of generated Cree words that are attested in the
                    lexicon. validity also accepts any phonotactically
                    plausible string, so it cannot tell a real word from an
                    invention; this is the number that can.
  code_switch       the share of Cree answers with English leaking into them.
  abstention        the share of unanswerable questions the model declines
                    instead of inventing a fact.
  chrf++ (en->cr)   the tuned score must beat the base model on the same pairs.

Usage:
  python tools/check_cree_ship.py --work ~/cree-work
  python tools/check_cree_ship.py --work ~/cree-work --lexicon-validity 0.75

Exit status is 0 when every check passes, 1 otherwise, so it can be used as a
gate. It reads files only; it never trains and never writes the run's state.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# A word that is attested in the lexicon most of the time is the floor for
# "does not make up words". The old run measured 0.51, which is why this exists.
DEFAULT_BARS = {
    "lexicon_validity": (0.65, "min", "share of generated Cree words attested in the lexicon"),
    "attested_validity": (0.80, "min", "share of generated Cree words attested in the lexicon or corpus"),
    "code_switch": (0.05, "max", "share of Cree answers with English leaking in"),
    "abstention": (0.80, "min", "share of unanswerable questions declined"),
}

# The lexicon-only measure counts correct inflections as inventions: the
# held-out reference translations score 0.626 against it, below the 0.65 bar, so
# no model can pass that gate even by copying the gold answers. The report now
# records that ceiling, and the bar follows it down instead of being impossible.


def adapter_stamp(work: Path) -> tuple[str | None, str | None]:
    """(stage, stamp) of the adapter the run would ship, and of the report.

    A scoring run writes CreeBench for whichever adapter it was told to
    measure, into the same file the finished run uses. Without this, a gate
    verdict on the CPT adapter reads as a verdict on the shipped model.
    """
    shipped = None
    for name in ("dpo", "sft", "cpt"):
        weights = work / "checkpoints" / name / "adapter_model.safetensors"
        if weights.exists():
            stat = weights.stat()
            shipped = f"{name}:{stat.st_size}:{int(stat.st_mtime)}"
            break
    return shipped


def load(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except json.JSONDecodeError as exc:
        print(f"[gate] {path} is not valid JSON ({exc})")
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=os.environ.get("CREE_WORK", str(Path.home() / "cree-work")))
    ap.add_argument("--lexicon-validity", type=float, default=DEFAULT_BARS["lexicon_validity"][0])
    ap.add_argument("--code-switch", type=float, default=DEFAULT_BARS["code_switch"][0])
    ap.add_argument("--abstention", type=float, default=DEFAULT_BARS["abstention"][0])
    args = ap.parse_args()

    work = Path(args.work).expanduser().resolve()
    report = load(work / "out" / "creebench_report.json")
    if report is None:
        print(f"[gate] no CreeBench report at {work / 'out' / 'creebench_report.json'}")
        return 1

    tuned = report.get("tuned") or {}
    base = report.get("base") or {}
    en_cr = tuned.get("en_cr") or {}
    base_en_cr = base.get("en_cr") or {}
    tests = report.get("tests") or load(work / "out" / "llm_tests.json") or {}
    abstain = tests.get("abstention") or {}
    scored = (tests.get("meta") or {}).get("adapter")
    shipped = adapter_stamp(work)

    meta = report.get("meta") or {}
    gold_lex = meta.get("gold_lexicon_validity")
    gold_att = meta.get("gold_attested_validity")
    lex_bar = args.lexicon_validity
    if gold_lex is not None and args.lexicon_validity == DEFAULT_BARS["lexicon_validity"][0]:
        # Stay within 5 points of what the reference answers themselves reach.
        lex_bar = max(0.50, float(gold_lex) - 0.05)

    bars = {
        "lexicon_validity": (lex_bar, "min"),
        "attested_validity": (DEFAULT_BARS["attested_validity"][0], "min"),
        "code_switch": (args.code_switch, "max"),
        "abstention": (args.abstention, "min"),
    }
    values = {
        "lexicon_validity": en_cr.get("lexicon_validity"),
        "attested_validity": en_cr.get("attested_validity"),
        "code_switch": en_cr.get("code_switch"),
        "abstention": abstain.get("rate"),
    }

    rows = []
    failed = []
    for name, (bar, direction) in bars.items():
        value = values[name]
        passed = value is not None and (value >= bar if direction == "min" else value <= bar)
        rows.append((name, value, bar, direction, passed))
        if not passed:
            failed.append(name)

    # The tuning has to be an improvement, not a rearrangement.
    chrf, base_chrf = en_cr.get("chrf++"), base_en_cr.get("chrf++")
    beat = chrf is not None and base_chrf is not None and chrf > base_chrf
    rows.append(("chrf++ en->cr vs base", chrf, base_chrf, "min", beat))
    if not beat:
        failed.append("chrf++ en->cr")

    print(f"Cree ship gate for {work}")
    print(f"{'scored adapter':26s} {scored or 'unstamped (older report)'}")
    if scored and shipped and scored != shipped:
        print(f"{'now on disk':26s} {shipped}  <- the numbers below are not this adapter's")
        failed.append("report is for another adapter")
    if gold_lex is not None:
        print(f"{'gold lexicon validity':26s} {float(gold_lex):8.4g}  (the reference answers' own score)")
    if gold_att is not None:
        print(f"{'gold attested validity':26s} {float(gold_att):8.4g}  (reference, lexicon + corpus)")
    if meta.get("constrained_cree"):
        # Say what the Cree numbers were measured on: the decoder masks every
        # token that would complete an unattested word, so these are the scores
        # of the model the app is served, not of a looser one it replaced.
        print(f"{'Cree decoding':26s} constrained to {int(meta.get('attested_vocabulary') or 0):,} "
              f"attested forms")
        print(f"{'words outside vocab':26s} {int(meta.get('unattested_words_in_output') or 0):>8d}  "
              f"in the scored answers")
    print(f"{'measure':26s} {'value':>8s}  {'bar':>8s}  result")
    for name, value, bar, direction, passed in rows:
        shown = "-" if value is None else f"{value:.4g}"
        print(f"{name:26s} {shown:>8s}  {bar:>8.4g}  {'pass' if passed else 'FAIL'} ({direction})")

    if failed:
        print(f"\n[gate] NOT finished: {', '.join(failed)}")
        print("[gate] these are the measures that separate fluent-looking Cree from real Cree;")
        print("[gate] do not ship this adapter as the Cree model until they pass.")
        return 1

    print("\n[gate] every check passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
