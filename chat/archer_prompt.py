from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from chat.language_id import is_cree, language_of
from chat.script_guard import normalise_syllabics

__all__ = [
    "ARCHER_SYSTEM_PROMPT", "script_of", "looks_like_cree",
    "wants_cree", "task_of", "format_prompt",
]

ARCHER_SYSTEM_PROMPT = (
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

_SYLLABICS = re.compile(r"[\u1400-\u167F\u18B0-\u18FF]")

_TO_CREE = re.compile(
    r"\b(?:in|into|to)\s+(?:plains\s+)?cree\b"
    r"|\bcree\s+(?:word|translation|version|spelling|name)\b"
    r"|\b(?:translate|say|write|spell|pronounce)\b[^?.!]{0,60}\bcree\b"
    r"|\bhow\s+do\s+you\s+say\b[^?.!]{0,60}\bcree\b",
    re.IGNORECASE,
)
_ANSWER_IN_CREE = re.compile(
    r"^\s*(?:please\s+)?(?:answer|reply|respond)\s+in\s+(?:plains\s+)?cree\s*[:\-]\s*(.+)$",
    re.IGNORECASE | re.DOTALL,
)
_TO_ENGLISH = re.compile(
    r"\b(?:in|into|to)\s+(?:english|eng)\b|\btranslate\b[^?.!]{0,60}\b(?:english|eng)\b",
    re.IGNORECASE,
)

_STRONG_VOCAB = re.compile(
    r"\b(?:cree\s+)?word\s+for\b"
    r"|\b(?:cree\s+)?word\s+(?:means|is)\b"
    r"|\bgive\s+me\s+(?:the\s+)?(?:plains\s+)?cree\b"
    r"|\bhow\s+(?:do|would|can)\s+(?:you|i)\s+say\b"
    r"|\btranslate\b",
    re.IGNORECASE,
)

_DEICTIC = re.compile(
    r"\b(?:this|that|it|those|these|the\s+answer|the\s+last\s+answer|the\s+above)\b",
    re.IGNORECASE,
)

_SONG_INTENT = re.compile(
    r"\b(?:what|who|when|where|why|how|explain|describe|tell|is|are|was|were|does|did)\b",
    re.IGNORECASE,
)

_LEAD_PLEASE = re.compile(r"^\s*(?:pls|plz|please)\b[\s,:-]*", re.IGNORECASE)
_ENG_SHORT = re.compile(r"\b(to|into|in)\s+eng\b", re.IGNORECASE)
_TO_SYLLABICS = re.compile(r"\bsyllabics?\b|\bcans\b", re.IGNORECASE)
_TO_SRO = re.compile(r"\bsro\b|\bstandard\s+roman\b|\broman\s+orthography\b", re.IGNORECASE)

_CREE_GREETING = re.compile(
    r"^\s*(?:t[âa]n[îi]?(?:'|’)?si|tansi)\b",
    re.IGNORECASE,
)

_MEANING_QUESTION = re.compile(
    r"\bwhat\s+does\b[^?.!]{0,80}\bmean\b"
    r"|\bmeaning\s+of\b"
    r"|\bexplain\b[^?.!]{0,40}\b(?:word|meaning|mean)\b",
    re.IGNORECASE,
)

_ENGLISH_QUESTION = re.compile(
    r"\b(?:what|hows|how|why|who|when|where|which|whose|explain|describe|tell|"
    r"mean|means|meaning|about|difference)\b",
    re.IGNORECASE,
)

def _nfc(text: str) -> str:
    return normalise_syllabics(unicodedata.normalize("NFC", str(text)))

def _normalise_request(text: str) -> str:
    text = _nfc(text).strip()
    text = _LEAD_PLEASE.sub("please ", text)
    text = _ENG_SHORT.sub(lambda m: f"{m.group(1)} English", text)
    return text

def _last_assistant(history: list[tuple[str, str]] | None) -> str | None:
    for role, content in reversed(history or []):
        if role == "assistant" and str(content).strip():
            return str(content).strip()
    return None

def _refers_back(text: str) -> bool:
    if not _DEICTIC.search(text):
        return False
    return any(pattern.search(text) for pattern in (
        _TO_CREE, _TO_ENGLISH, _TO_SYLLABICS, _TO_SRO,
    ))

def _mentions_note(text: str, notes: list[tuple[str, str]]) -> bool:
    low = _nfc(text).lower()
    for title, _passage in notes:
        title = str(title).strip().lower()
        if len(title) < 2:
            continue
        if re.search(rf"(?<!\w){re.escape(title)}(?!\w)", low):
            return True
    return False

def _asked_for_cree(text: str) -> bool:
    return bool(_TO_CREE.search(text)) and not bool(_MEANING_QUESTION.search(text))

_CREE_INTERROGATIVE = re.compile(
    r"\b(?:k[îi]kway|t[âa]n[êe]hki|t[âa]nita|t[âa]nsp[îi]|aw[îi]na)\b",
    re.IGNORECASE,
)
_CREE_SECOND_PERSON = re.compile(
    r"(?<![\w-])(?:k[îi]ya|k[îi]-(?=\w)|k[îi]\b|c[îi]\b)", re.IGNORECASE
)


def _is_cree_question_to_me(text: str) -> bool:
    text = _nfc(text).strip()
    if not text or not looks_like_cree(text):
        return False
    if not _CREE_INTERROGATIVE.search(text):
        return False
    asked = "?" in text or bool(re.search(r"\bc[îi]\b", text))
    return asked and bool(_CREE_SECOND_PERSON.search(text))

def _is_cree_greeting(text: str) -> bool:
    text = _nfc(text).strip()
    if not text:
        return False
    if re.fullmatch(r"(?:t[âa]n[îi]?(?:'|’)?si|tansi)[\s.!?]*", text, re.IGNORECASE):
        return True
    return len(text.split()) >= 2 and bool(_CREE_GREETING.match(text))

def _english_question(text: str) -> str:
    q = _nfc(text).strip()
    q = re.sub(
        r"^\s*(?:please\s+)?(?:answer|reply|respond|explain|tell\s+me)\s+in\s+"
        r"(?:plains\s+)?cree\s*[:\-]\s*",
        "", q, flags=re.IGNORECASE,
    )
    q = re.sub(r"\s+in\s+(?:plains\s+)?cree\s*([?.!]*)\s*$", r"\1", q,
               flags=re.IGNORECASE)
    return q.strip()

def script_of(text: str) -> str | None:
    text = _nfc(text)
    if _SYLLABICS.search(text):
        return "Cans"
    return "Latn" if language_of(text).lang == "cr" else None

def looks_like_cree(text: str) -> bool:
    return is_cree(_nfc(text))

def wants_cree(text: str) -> bool:
    return looks_like_cree(text) or bool(_TO_CREE.search(_nfc(text)))

def _is_script_conversion(text: str) -> bool:
    if not (_TO_SYLLABICS.search(text) or _TO_SRO.search(text)):
        return False
    return script_of(_payload(text)) is not None

_QUOTED = re.compile(r"[\"“”]([^\"“”]{2,})[\"“”]")
_COLON = re.compile(
    r"^\s*(?:please\s+)?(?:translate|write|convert|render|say)\b[^:\n]*[:\n]\s*(.+)$",
    re.IGNORECASE | re.DOTALL,
)
_SAY = re.compile(
    r"^\s*(?:how\s+(?:do|would|can)\s+(?:you|i)\s+say)\s+(.+?)"
    r"(?:\s+in\s+(?:plains\s+)?cree)?\s*[?.!]*$",
    re.IGNORECASE,
)
_WORD_FOR = re.compile(
    r"^\s*(?:what(?:'s|\s+is)\s+)?(?:the\s+)?(?:cree\s+)?(?:word|translation)\s+for\s+(.+?)\s*[?.!]*$",
    re.IGNORECASE,
)
_IN_CREE = re.compile(
    r"^\s*what(?:'s|\s+is)\s+(.+?)\s+in\s+(?:plains\s+)?cree\s*[?.!]*$",
    re.IGNORECASE | re.DOTALL,
)
_WHICH_MEANS = re.compile(
    r"^\s*which\s+(?:plains\s+)?cree\s+word\s+(?:means|is)\s+(.+?)\s*[?.!]*$",
    re.IGNORECASE | re.DOTALL,
)
_GIVE_ME = re.compile(
    r"^\s*(?:please\s+)?(?:give|tell)\s+me\s+(?:the\s+)?(?:plains\s+)?cree\s+"
    r"(?:word\s+)?(?:for\s+)?(.+?)\s*[?.!]*$",
    re.IGNORECASE | re.DOTALL,
)
_INTO = re.compile(
    r"^\s*(?:please\s+)?(?:translate|say|write|render|convert|give\s+me)\s+(.+?)\s+"
    r"(?:in|into|to)\s+(?:plains\s+)?(?:"
    r"cree\s+(?:syllabics?|cans)|"
    r"cree|english|syllabics?|cans|sro|standard\s+roman\s+orthography"
    r")\s*[?.!]*$",
    re.IGNORECASE | re.DOTALL,
)


def _clean_body(body: str) -> str:
    body = body.strip().strip("\"“”'")
    if body.lower().startswith("the word "):
        body = body[len("the word "):].strip()
    return body

def _payload(message: str, history: list[tuple[str, str]] | None = None) -> str:
    text = _normalise_request(message)
    asked = _ANSWER_IN_CREE.match(text)
    if asked:
        body = _clean_body(asked.group(1))
        if body and body.lower() not in {"this", "that", "it"}:
            return body
    quoted = _QUOTED.search(text)
    if quoted and quoted.group(1).strip():
        return quoted.group(1).strip()

    match = _COLON.match(text)
    if match:
        body = _clean_body(match.group(1))
        if body and body.lower() not in {"this", "that", "it"}:
            return body

    if _refers_back(text):
        last = _last_assistant(history)
        if last:
            return last

    for pattern in (_SAY, _WORD_FOR, _WHICH_MEANS, _IN_CREE, _GIVE_ME, _INTO):
        match = pattern.match(text)
        if match:
            body = _clean_body(match.group(1))
            if body and body.lower() not in {"this", "that", "it"}:
                return body
    return text

def _is_translation(text: str) -> bool:
    if _MEANING_QUESTION.search(text):
        return False
    if _TO_ENGLISH.search(text):
        return True
    if _TO_CREE.search(text) or _is_script_conversion(text):
        return True
    return looks_like_cree(text) and not _ENGLISH_QUESTION.search(text)

def task_of(message: str, has_notes: bool = False,
            notes: list[tuple[str, str]] | None = None) -> str:
    text = _normalise_request(message)
    if _is_script_conversion(text):
        return "orthography"
    if _ANSWER_IN_CREE.match(text):
        if has_notes and notes and _mentions_note(text, notes) and _SONG_INTENT.search(text):
            return "song_notes"
        return "chat"
    if _is_cree_greeting(text) or _is_cree_question_to_me(text):
        return "chat"
    if _STRONG_VOCAB.search(text):
        return "translate"
    if has_notes and notes and _mentions_note(text, notes) and _SONG_INTENT.search(text):
        return "song_notes"
    if _is_translation(text):
        return "translate"
    if _MEANING_QUESTION.search(text):
        return "chat"
    if has_notes:
        return "song_notes"
    return "chat"

def translation_prompt(text: str, target: str) -> str:
    text = str(text).strip()
    if target == "en":
        marker = "<|cans|>\n" if script_of(text) == "Cans" else ""
        return f"<|translate|><|cree|><|english|>\n{marker}Translate into English:\n{text}"
    if target == "cans":
        return f"<|translate|><|english|><|cans|>\nWrite this in Cree syllabics:\n{text}"
    return f"<|translate|><|english|><|sro|>\nTranslate into Plains Cree (SRO):\n{text}"

@dataclass(frozen=True)
class PromptPlan:
    task: str
    prompt: str
    payload: str
    answer_language: str
    used_history: bool
    memory_used: int = 0
    web_used: int = 0

def route(message: str, notes: list[tuple[str, str]] | None = None,
          history: list[tuple[str, str]] | None = None,
          memory: list[tuple[str, str]] | None = None,
          web: list[dict] | None = None,
          correction: str | None = None) -> PromptPlan:
    notes = list(notes or [])
    memory = list(memory or [])
    web = list(web or [])
    message = str(message).strip()
    text = _normalise_request(message)
    task = task_of(message, bool(notes), notes)
    body = _payload(message, history)
    last = _last_assistant(history)
    used_history = bool(last and body == last and body != text)
    if (
        task == "chat"
        and _refers_back(text)
        and (_TO_SYLLABICS.search(text) or _TO_SRO.search(text))
        and script_of(body) is not None
    ):
        task = "orthography"
    verdict = language_of(text)
    answer_language = "en"
    if task == "song_notes" and _asked_for_cree(text):
        answer_language = "cr"
    if _ANSWER_IN_CREE.match(text) and task in {"chat", "song_notes"}:
        answer_language = "cr"
    if (
        task in {"chat", "song_notes"}
        and not _TO_ENGLISH.search(text)
        and not _ENGLISH_QUESTION.search(text)
    ):
        if verdict.lang == "cr" or (
            verdict.lang == "mixed" and verdict.cree_share >= 0.5
        ):
            answer_language = "cr"

    if task == "orthography":
        if script_of(body) == "Cans":
            prompt = f"<|cans|><|sro|>\nWrite this syllabics sentence in SRO:\n{body}"
        else:
            prompt = f"<|sro|><|cans|>\nWrite this in Cree syllabics:\n{body}"
        return PromptPlan(task, prompt, body, "cr", used_history)

    if task == "translate":
        if _TO_ENGLISH.search(text) or (
            looks_like_cree(body) and not _TO_CREE.search(text)
        ):
            target = "en"
        elif _TO_SYLLABICS.search(text):
            target = "cans"
        else:
            target = "cr"
        return PromptPlan(
            task, translation_prompt(body, target), body,
            "cr" if target in {"cr", "cans"} else "en", used_history,
        )

    context: list[str] = []
    if correction:
        context.append(
            "The visitor says your previous answer was wrong. Previous answer:\n"
            + str(correction).strip()
        )
    if memory:
        context.append(
            "Relevant memory from earlier conversations:\n"
            + "\n".join(f"- ({kind}) {text}" for kind, text in memory)
        )
    if web:
        lines: list[str] = []
        for index, row in enumerate(web, 1):
            title = str(row.get("title") or "result")
            url = str(row.get("url") or "")
            snippet = str(row.get("snippet") or "")
            lines.append(f"{index}. {title} ({url})")
            if snippet:
                lines.append(f"   {snippet}")
        context.append(
            "Web results. They are the current evidence; answer from them and "
            "name the source URL. If they do not contain the answer, say so.\n"
            + "\n".join(lines)
        )
    context_text = "\n\n".join(context)

    if task == "song_notes" and notes:
        blocks = "\n\n".join(
            f"Notes on {title}:\n{text_.strip()}" for title, text_ in notes if text_.strip()
        )
        if blocks:
            question = _english_question(message) if answer_language == "cr" else message
            if answer_language == "cr":
                question = f"{question}\nAnswer in English."
            prompt = f"<|song|><|note|>\n{blocks}\n\nQuestion: {question}"
            if context_text:
                prompt = prompt.replace(
                    "\n\nQuestion:",
                    "\n\n" + context_text + "\n\nQuestion:",
                    1,
                )
            return PromptPlan(task, prompt, body, answer_language, used_history,
                              len(memory), len(web))

    prompt = f"<|song|>\n{message}"
    if answer_language == "en" and (
        verdict.cree_share > 0 or verdict.lang in {"cr", "mixed"}
    ):
        prompt += "\n\nAnswer in English."
    if context_text:
        prompt += "\n\n" + context_text
    return PromptPlan("chat", prompt, body, answer_language, used_history,
                      len(memory), len(web))

def format_prompt(message: str, notes: list[tuple[str, str]] | None = None,
                  history: list[tuple[str, str]] | None = None) -> str:
    return route(message, notes, history).prompt
