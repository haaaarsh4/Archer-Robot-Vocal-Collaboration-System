from __future__ import annotations

import json
import re
import time
from pathlib import Path

from chat.memory import Memory

ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = ROOT / "data" / "training"
EVAL_DIR = ROOT / "data" / "eval"

_CORRECTION = re.compile(
    r"^\s*(?:no|nope|wrong|incorrect|that(?:'s| is) (?:wrong|not right)|"
    r"not quite|actually)\b"
    r"|\byou (?:said|wrote|answered)\b[^.!?]{0,80}\bbut\b"
    r"|\bit(?:'s| is) actually\b",
    re.IGNORECASE,
)

_REMEMBER = re.compile(
    r"^\s*(?:please\s+)?(?:remember(?:\s+that)?|keep\s+in\s+mind(?:\s+that)?)"
    r"\s*[:,-]?\s+(.+)$",
    re.IGNORECASE | re.DOTALL,
)
_NOTE_TO_SELF = re.compile(
    r"^\s*note\s+to\s+self\s*[:,-]\s*(.+)$", re.IGNORECASE | re.DOTALL
)


def looks_like_correction(text: str) -> bool:
    text = " ".join(str(text).split())
    if not text or len(text) > 600:
        return False
    return bool(_CORRECTION.search(text))

_EXACT_ANSWER = re.compile(
    r"\b(?:reply|answer|respond|say)\s+(?:exactly\s*)?(?:with\s+)?[:,-]?\s*"
    r"[\"'“”]?(.+?)[\"'“”]?\s*$",
    re.IGNORECASE | re.DOTALL,
)
_SHOULD_BE = re.compile(
    r"\b(?:the correct answer is|it should (?:be|say)|it is actually|"
    r"it's actually)\b\s*[:,-]?\s*(.+)$",
    re.IGNORECASE | re.DOTALL,
)
_BUT_ANSWER = re.compile(
    r"\byou (?:said|wrote|answered)\b.*?\bbut\b\s*(.+)$",
    re.IGNORECASE | re.DOTALL,
)
_COMPLAINT = re.compile(
    r"^\s*(?:no|nope|wrong|incorrect|that(?:'s| is) (?:wrong|not right)|"
    r"not quite|actually)\b[\s,.;:!-]*",
    re.IGNORECASE,
)


def corrected_answer(text: str) -> str:
    text = " ".join(str(text).split())
    if not text:
        return ""
    for pattern in (_EXACT_ANSWER, _SHOULD_BE, _BUT_ANSWER):
        match = pattern.search(text)
        if match:
            text = match.group(1)
            break
    else:
        text = _COMPLAINT.sub("", text, count=1)
    return text.strip().strip('"\'“”').strip()[:1000]

def remember_command(text: str) -> str | None:
    for pattern in (_REMEMBER, _NOTE_TO_SELF):
        match = pattern.match(" ".join(str(text).split()))
        if match:
            fact = match.group(1).strip().strip('"“”')
            return fact[:1000] or None
    return None

def export(memory: Memory | None = None, train_dir: str | Path | None = None,
           eval_dir: str | Path | None = None) -> dict:
    memory = memory or Memory()
    train_dir = Path(train_dir or TRAIN_DIR)
    eval_dir = Path(eval_dir or EVAL_DIR)
    train_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    from chat.archer_prompt import ARCHER_SYSTEM_PROMPT

    sft: list[dict] = []
    dpo: list[dict] = []
    regressions: list[dict] = []
    for row in memory.feedback_rows():
        user = str(row.get("user") or "").strip()
        assistant = str(row.get("assistant") or "").strip()
        correction = str(row.get("correction") or "").strip()
        prompt = str(row.get("prompt") or "").strip()
        if not user or not assistant:
            continue
        if correction:
            sft.append({
                "messages": [
                    {"role": "system", "content": ARCHER_SYSTEM_PROMPT},
                    {"role": "user", "content": user},
                    {"role": "assistant", "content": correction},
                ],
                "task": "feedback_correction",
            })
            dpo.append({
                "prompt": prompt or f"<|song|>\n{user}",
                "chosen": correction,
                "rejected": assistant,
            })
            regressions.append({
                "user": user,
                "expected": correction,
                "rejected": assistant,
                "created_at": row.get("created_at") or time.time(),
            })
        elif row.get("rating") == "up":
            sft.append({
                "messages": [
                    {"role": "system", "content": ARCHER_SYSTEM_PROMPT},
                    {"role": "user", "content": user},
                    {"role": "assistant", "content": assistant},
                ],
                "task": "feedback_up",
            })

    sft_path = train_dir / "feedback_sft.jsonl"
    dpo_path = train_dir / "feedback_dpo.jsonl"
    _write_jsonl(sft_path, sft)
    _write_jsonl(dpo_path, dpo)

    regression_path = eval_dir / "regressions.jsonl"
    merged: dict[str, dict] = {}
    for row in load_regressions(regression_path):
        if row.get("user"):
            merged[str(row["user"])] = row
    for row in regressions:
        merged[str(row["user"])] = row
    _write_jsonl(regression_path, list(merged.values()))

    return {
        "sft": len(sft),
        "dpo": len(dpo),
        "regressions": len(merged),
        "sft_path": str(sft_path),
        "dpo_path": str(dpo_path),
        "regression_path": str(regression_path),
    }

def load_regressions(path: str | Path | None = None) -> list[dict]:
    path = Path(path or EVAL_DIR / "regressions.jsonl")
    if not path.exists():
        return []
    rows: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and row.get("user"):
                rows.append(row)
    return rows

def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
