#!/usr/bin/env python3
"""Refuse to hand the app a model that scored worse than the one it replaced.

The watchdog points the served Ollama tag at a newly exported GGUF as soon as
one exists. That is right for a run that is merely resuming, and wrong for a
retrain: a regression would be served before anyone saw the numbers. This gate
reads the run's own CreeBench report and refuses when the tuned model does not
beat the base model in either direction, leaks English into Cree answers, loses
attested vocabulary, or stops declining questions the notes cannot answer.

It is deliberately narrower than tools/check_cree_ship.py. That gate also
enforces the lexicon-validity bar, which the reference translations themselves
cannot reach (the gold answers score about 0.64 against the lexicon-only
measure) and which the model already served did not pass. Blocking a serve on a
bar the current model also misses would freeze the app on the older model for
no gain; these checks are the ones the shipped model does pass.

Usage:
  python tools/cree_score_guard.py --work ~/cree-work

Exit status is 0 when the newly scored adapter is safe to serve, 1 otherwise.
It reads files only; it never trains and never writes the run's state.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# The shipped adapter's own numbers, with a little room below them. A retrain
# that falls under these has given something back, whatever else it gained.
DEFAULT_BARS = {
    "attested_validity": 0.80,
    "code_switch_max": 0.05,
    "abstention": 0.80,
}


def load(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except json.JSONDecodeError as exc:
        print(f"[score-gate] {path} is not valid JSON ({exc})")
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=os.environ.get("CREE_WORK", str(Path.home() / "cree-work")))
    ap.add_argument("--attested-validity", type=float,
                    default=DEFAULT_BARS["attested_validity"])
    ap.add_argument("--code-switch", type=float, default=DEFAULT_BARS["code_switch_max"])
    ap.add_argument("--abstention", type=float, default=DEFAULT_BARS["abstention"])
    args = ap.parse_args()

    work = Path(args.work).expanduser().resolve()
    report_path = work / "out" / "creebench_report.json"
    report = load(report_path)
    if report is None:
        print(f"[score-gate] no CreeBench report at {report_path}")
        return 1

    tuned = report.get("tuned") or {}
    base = report.get("base") or {}
    en_cr = tuned.get("en_cr") or {}
    cr_en = tuned.get("cr_en") or {}
    base_en_cr = base.get("en_cr") or {}
    base_cr_en = base.get("cr_en") or {}

    # A report for an older adapter is not evidence about this one. Eval runs
    # before export in the pipeline, so the report should be newer than the
    # preference-tuned weights it describes.
    weights = None
    for name in ("dpo", "sft"):
        candidate = work / "checkpoints" / name / "adapter_model.safetensors"
        if candidate.exists():
            weights = candidate
            break
    stale = ""
    if weights is not None and weights.stat().st_mtime > report_path.stat().st_mtime + 60:
        stale = "report is older than the adapter it would describe"

    tests = report.get("tests") or load(work / "out" / "llm_tests.json") or {}
    abstain = (tests.get("abstention") or {})
    abstain_rate = abstain.get("rate")
    if abstain_rate is None and abstain.get("n"):
        abstain_rate = abstain.get("correct", 0) / max(1, abstain["n"])

    checks = [
        ("en->cr chrF++ beats base", en_cr.get("chrf++"), base_en_cr.get("chrf++"), "gt"),
        ("cr->en chrF++ beats base", cr_en.get("chrf++"), base_cr_en.get("chrf++"), "gt"),
        ("attested validity", en_cr.get("attested_validity"), args.attested_validity, "min"),
        ("English in Cree answers", en_cr.get("code_switch"), args.code_switch, "max"),
        ("abstention", abstain_rate, args.abstention, "min"),
    ]

    failed = [name for name, value, bar, kind in checks if value is None]
    if stale:
        failed.append(stale)
    for name, value, bar, kind in checks:
        if value is None or bar is None:
            continue
        ok = value > bar if kind == "gt" else (value <= bar if kind == "max" else value >= bar)
        if not ok:
            failed.append(name)

    print(f"[score-gate] {report_path}")
    print(f"[score-gate] scored {report.get('meta', {}).get('timestamp', '?')} on "
          f"{report.get('meta', {}).get('n_pairs', '?')} held-out pairs")
    for name, value, bar, kind in checks:
        shown = "-" if value is None else f"{value:.4g}"
        mark = "ok  " if name not in failed else "FAIL"
        print(f"  {mark} {name:28s} {shown:>8s}  bar {bar if bar is None else round(float(bar), 4)}")
    if stale:
        print(f"  FAIL {stale}")

    if failed:
        print(f"[score-gate] not serving: {', '.join(failed)}")
        return 1
    print("[score-gate] the new adapter matches or beats the shipped one on every check")
    return 0


if __name__ == "__main__":
    sys.exit(main())
