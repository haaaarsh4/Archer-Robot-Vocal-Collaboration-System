#!/usr/bin/env python3

from __future__ import annotations

import json
import os
import re
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if str(_ROOT / "eval") not in sys.path:
    sys.path.insert(0, str(_ROOT / "eval"))

__all__ = ["GuardResult", "CreeGuard", "load_vocabulary", "check_text", "REFUSALS"]

WORD = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*", re.UNICODE)
SYLLABICS = ((0x1400, 0x167F), (0x18B0, 0x18FF))

REFUSALS = (
    "Namôya kiskêyihtên.",
    "Namôya ni-kiskêyihtên.",
    "Namôya kaskihtân.",
)

EN_STOP = frozenset("""
 a about after all also am an and any are as at be because been before being
 but by can could did do does doing done for from had has have having he her
 here hers him his how i if in into is it its itself just like me more most my
 no nor not now of off on once only or other our out over own same she should
 so some such than that the their them then there these they this those through
 to too under until up very was we were what when where which while who whom why
 will with would you your yours
""".split())

RETRY_INSTRUCTION = (
    "Your answer used {words}. No Plains Cree source contains {them}, so {they} "
    "cannot be shown to a learner. Answer again using only Plains Cree words you "
    "are sure of. If you cannot say it without those words, say "
    "\"Namôya kiskêyihtên.\" instead."
)


def _token(word: str) -> str:
    import unicodedata
    return unicodedata.normalize("NFC", word).lower().strip("\"“”‘’.,!?;:'-")

def looks_like_syllabics(text: str) -> bool:
    return any(lo <= ord(ch) <= hi for ch in str(text) for lo, hi in SYLLABICS)

def load_vocabulary(path: Path) -> frozenset[str]:
    words = (_token(line) for line in path.read_text(encoding="utf-8").splitlines())
    return frozenset(w for w in words if w)

@dataclass
class GuardResult:
    answer: str
    action: str
    invalid: list[str] = field(default_factory=list)
    analysable_only: list[str] = field(default_factory=list)
    syllabics: bool = False
    attempts: int = 1
    warnings: list[str] = field(default_factory=list)
    rejected: list[list[str]] = field(default_factory=list)

    @property
    def verified(self) -> bool:
        return self.action in {"pass", "warn"}

    def as_dict(self) -> dict:
        return {
            "action": self.action,
            "verified": self.verified,
            "attempts": self.attempts,
            "invalid": self.invalid,
            "analysable_only": self.analysable_only[:12],
            "syllabics": self.syllabics,
            "warnings": self.warnings,
            "rejected": self.rejected,
        }

def check_text(text: str, vocab: frozenset[str]) -> tuple[list[str], list[str], bool]:
    from cree_lexicon import analyzer

    if looks_like_syllabics(text):
        return [], [], True
    invalid: list[str] = []
    analysable: list[str] = []
    for raw in WORD.findall(str(text)):
        word = _token(raw)
        if not word or word in EN_STOP:
            continue
        if word in vocab:
            continue
        if analyzer().is_valid(word):
            if word not in analysable and word not in invalid:
                analysable.append(word)
            continue
        if word not in invalid:
            invalid.append(word)
    return invalid, analysable, False

def _post(url: str, payload: dict, timeout: int = 300) -> dict:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))

class CreeGuard:
    def __init__(self, model: str, vocab: frozenset[str], url: str | None = None,
                 system: str | None = None, retries: int = 1, mode: str = "warn",
                 verify_syllabics: bool = False):
        self.model = model
        self.vocab = vocab
        self.url = (url or os.environ.get("CREE_OLLAMA_URL", "http://127.0.0.1:11434")).rstrip("/")
        self.system = system
        self.retries = max(0, retries)
        self.mode = mode if mode in {"warn", "block"} else "warn"
        self.verify_syllabics = verify_syllabics
        self.refusal = next((r for r in REFUSALS
                             if not check_text(r, vocab)[0]), "Namôya kiskêyihtên.")
        self.stats = {"answers": 0, "warned": 0, "retried": 0, "blocked": 0}

    def _ask(self, messages: list[dict], num_predict: int) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0.0, "num_predict": num_predict},
        }
        reply = _post(f"{self.url}/api/chat", payload)
        return str(reply.get("message", {}).get("content", "")).strip()

    def _result(self, answer: str, invalid: list[str], analysable: list[str],
                syllabics: bool, attempts: int, rejected: list[list[str]]) -> GuardResult:
        warnings: list[str] = []
        action = "pass"
        if syllabics:
            warnings.append("syllabics: the word list is SRO, so this answer could "
                            "not be checked word by word")
            action = "warn"
        if analysable:
            warnings.append("not in the corpus lexicon, but analysable: "
                            + ", ".join(analysable[:6]))
            action = "warn"
        if invalid:
            warnings.append("not attested and not analysable: " + ", ".join(invalid[:6]))
            if self.mode == "block" and attempts > self.retries:
                action = "block"
            else:
                action = "warn"
        return GuardResult(answer, action, invalid, analysable, syllabics,
                           attempts, warnings, rejected)

    def check(self, answer: str) -> GuardResult:
        invalid, analysable, syll = check_text(answer, self.vocab)
        return self._result(answer, invalid, analysable, syll, 1, [])

    def reply(self, prompt: str, num_predict: int = 120) -> GuardResult:
        messages: list[dict] = []
        if self.system:
            messages.append({"role": "system", "content": self.system})
        messages.append({"role": "user", "content": prompt})
        rejected: list[list[str]] = []
        answer = ""
        attempts = 0
        for attempt in range(1, self.retries + 2):
            attempts = attempt
            answer = self._ask(messages, num_predict)
            invalid, analysable, syll = check_text(answer, self.vocab)
            if not invalid:
                result = self._result(answer, invalid, analysable, syll, attempt, rejected)
                self._count(result)
                return result
            rejected.append(invalid)
            if attempt > self.retries:
                break
            shown = ", ".join(invalid[:6])
            them = "it" if len(invalid) == 1 else "them"
            messages.append({"role": "assistant", "content": answer})
            messages.append({"role": "user", "content": RETRY_INSTRUCTION.format(
                words=shown, them=them, they="it" if len(invalid) == 1 else "they")})
        self.stats["retried"] += 1
        result = self._result(answer, rejected[-1] if rejected else [], [], False,
                              attempts, rejected)
        if result.action == "block":
            self.stats["blocked"] += 1
            result = GuardResult(self.refusal, "block", result.invalid, [], False,
                                 attempts, result.warnings, rejected)
        self._count(result)
        return result

    def _count(self, result: GuardResult) -> None:
        self.stats["answers"] += 1
        self.stats["warned"] += result.action == "warn"

    @property
    def refusal_rate(self) -> float:
        return round(self.stats["blocked"] / max(1, self.stats["answers"]), 4)
