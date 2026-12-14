from __future__ import annotations

import base64
import io
import json
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf
from fastapi import APIRouter, File, Form, UploadFile
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel
from loguru import logger

from chat.rag_index import SongNotesIndex
from chat.llm_client import LocalLLMClient, LLMConfig, ChatTurn
from chat.archer_prompt import (
    ARCHER_SYSTEM_PROMPT,
    looks_like_cree,
    route,
    script_of,
    translation_prompt,
    wants_cree,
)
from chat.cree_glossary import asked_word, gloss_of
from chat.cree_vocab import (
    answer_for as _vocab_answer,
    asked_concept as _vocab_concept,
    forms_for as _vocab_forms,
)
from chat.language_id import language_of
from chat.script_guard import FOREIGN_SCRIPT_REPLY, foreign_scripts
from chat.tts_engine import LocalTTS
from chat.memory import Memory
from chat import learning
from chat.web_search import WebSearch, query_for as _web_query, sources as _web_sources

router = APIRouter(prefix="/api/chat", tags=["chat"])

MIN_NOTE_SCORE = 0.30

_MEMORY = Memory()
_WEB = WebSearch()

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_CREE_TRANSLATION_MAX_SENTENCES = 2


def _foreign_reply(message: str) -> str | None:
    scripts = foreign_scripts(message)
    if not scripts:
        return None
    return FOREIGN_SCRIPT_REPLY.format(script=sorted(scripts)[0])

def _plain_text(text: str) -> str:
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text, flags=re.S)
    text = re.sub(r"__(.+?)__", r"\1", text, flags=re.S)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"^\s{0,3}#{1,6}\s+", "", text, flags=re.M)
    return text

_DASH_ASIDE = re.compile(r"\s*\u2014\s*")
_SPACED_DASH = re.compile(r"\s+[\u2013-]\s+")
_DOUBLE_COMMA = re.compile(r",\s*,")
_COMMA_BEFORE_STOP = re.compile(r",\s+([.!?])")
_LEAD_COMMA = re.compile(r"^\s*,\s*")
_DASH_ONLY = re.compile(r"[\s\u2013\u2014-]*")


def _plain_dashes(text: str) -> str:
    text = _DASH_ASIDE.sub(", ", str(text))
    text = _SPACED_DASH.sub(", ", text)
    text = _DOUBLE_COMMA.sub(",", text)
    text = _COMMA_BEFORE_STOP.sub(r"\1", text)
    text = _LEAD_COMMA.sub(lambda m: m.group(0).lstrip(" \t,"), text)
    return text

def _gloss_reply(message: str) -> str | None:
    word = asked_word(message)
    hit = gloss_of(word or "")
    if not hit and (not word or script_of(word) is None):
        return None
    if not hit:
        return (
            f'I do not have a gloss for "{word}" in the dictionaries on this '
            "machine, so I will not guess at one."
        )
    meaning, source = hit
    said = f'{word} means "{meaning}".'
    return f"{said} ({source})" if source else said

def _bare_word_reply(message: str) -> str | None:
    text = " ".join(str(message).split()).strip(" \t.?,!\u2026")
    if not text or len(text.split()) > 1:
        return None
    hit = gloss_of(text)
    if not hit:
        if script_of(text) is None:
            return None
        return (
            f'I do not have a gloss for "{text}" in the dictionaries on this '
            "machine, so I will not guess at one."
        )
    meaning, source = hit
    said = f'{text} means "{meaning}".'
    return f"{said} ({source})" if source else said

def _vocab_reply(message: str) -> str | None:
    try:
        hit = _vocab_answer(message)
        concept = None if hit else _vocab_concept(message)
    except Exception:  # noqa: BLE001
        return None
    if not hit:
        if not concept or _vocab_forms(concept):
            return None
        return (
            f'I do not have a checked Plains Cree word for "{concept}" in this '
            "project's dictionary, so I will not guess at one."
        )
    concept, forms = hit
    primary = forms[0]
    said = f'The Cree word for "{concept}" is {primary}.'
    others = [f for f in forms[1:] if f != primary]
    if others:
        said = f'{said[:-1]}, also written {", ".join(others)}.'
    return said

def _quick_reply(message: str) -> str | None:
    return (_gloss_reply(message) or _bare_word_reply(message)
            or _vocab_reply(message))

def _reliable_cree(text: str) -> bool:
    verdict = language_of(text)
    english_words = sum(1 for _w, label, _c in verdict.words if label == "en")
    if not (
        (verdict.lang == "cr" and verdict.cree_share >= 0.5)
        or (verdict.lang == "mixed" and verdict.cree_share >= 0.85 and english_words <= 1)
    ):
        return False
    words = re.findall(r"[A-Za-zâêîôûāēīōū'’‑-]+", text.lower())
    if len(words) >= 8 and len(set(words)) / len(words) < 0.4:
        return False
    counted = [word for word in words if len(word) >= 3]
    if counted:
        repeated = max(Counter(counted).values())
        if repeated >= 4 and repeated / len(counted) >= 0.2:
            return False
    return True

def _get_guard():
    global _guard
    if _guard is not None:
        return _guard or None
    settings = _chat_settings().get("guard") or {}
    if not settings.get("enabled", True):
        _guard = False
        return None
    path = Path(os.environ.get("CREE_ATTESTED") or
                (Path(os.environ.get("CREE_WORK", Path.home() / "cree-work"))
                 / "out/export/attested_words.txt"))
    if not path.exists():
        logger.warning(f"[guard] no vocabulary at {path}; validation is off")
        _guard = False
        return None
    try:
        from chat.cree_guard import CreeGuard, load_vocabulary
        llm = _get_llm()
        _guard = CreeGuard(
            llm.cfg.model, load_vocabulary(path), llm.cfg.ollama_url,
            system=ARCHER_SYSTEM_PROMPT,
            retries=int(settings.get("retries", 1) or 1),
            mode=str(settings.get("mode", "warn") or "warn"),
        )
        logger.info(f"[guard] on, {len(_guard.vocab):,} word forms, mode {_guard.mode}")
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"[guard] could not start: {exc}")
        _guard = False
    return _guard or None

def _guard_translation(llm: LocalLLMClient, plan, reply_text: str):
    guard = _get_guard()
    if guard is None:
        return reply_text, None
    try:
        first = guard.check(reply_text)
        if not first.invalid or guard.retries <= 0:
            return reply_text, first.as_dict()
        retry = guard.reply(plan.prompt, num_predict=llm.cfg.max_tokens)
        info = retry.as_dict()
        info["first_invalid"] = first.invalid
        if retry.invalid and len(retry.invalid) >= len(first.invalid):
            return reply_text, first.as_dict()
        return retry.answer, info
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"[guard] check failed: {exc}")
        return reply_text, None

_rag_index: Optional[SongNotesIndex] = None
_llm_client: Optional[LocalLLMClient] = None
_guard = None
_tts: Optional[LocalTTS] = None
_svs_pipeline = None


def _get_rag() -> SongNotesIndex:
    global _rag_index
    if _rag_index is None:
        _rag_index = SongNotesIndex(notes_dir="data/song_notes")
        n = _rag_index.build_or_load()
        logger.info(f"Song notes RAG index ready: {n} chunks indexed from data/song_notes/")
    return _rag_index

def _get_llm() -> LocalLLMClient:
    global _llm_client
    if _llm_client is None:
        try:
            from config.config_loader import get_config
            cfg = get_config()
            ccfg = cfg.get("chat", {})
            llm_cfg = LLMConfig(
                backend=ccfg.get("backend", "ollama"),
                ollama_url=ccfg.get("ollama_url", "http://127.0.0.1:11434"),
                model=str(ccfg.get("model", "archer:14b") or "archer:14b"),
                gguf_path=ccfg.get("gguf_path"),
                temperature=float(ccfg.get("temperature", 0.3)),
                max_tokens=int(ccfg.get("max_tokens", 260)),
                keep_alive=str(ccfg.get("keep_alive", "1h") or "1h"),
                num_thread=int(ccfg.get("num_thread", 0) or 0),
                min_p=float(ccfg.get("min_p", 0.05)),
                top_p=float(ccfg.get("top_p", 1.0)),
                top_k=int(ccfg.get("top_k", 0) or 0),
                dry_multiplier=float(ccfg.get("dry_multiplier", 0.8)),
                dry_base=float(ccfg.get("dry_base", 1.75)),
                dry_allowed_length=int(ccfg.get("dry_allowed_length", 2)),
                repeat_penalty=ccfg.get("repeat_penalty"),
                repeat_last_n=ccfg.get("repeat_last_n"),
            )
        except Exception:
            llm_cfg = LLMConfig()
        _llm_client = LocalLLMClient(llm_cfg)
    return _llm_client

def _get_tts() -> LocalTTS:
    global _tts
    if _tts is None:
        try:
            from config.config_loader import get_config
            voice_path = get_config().get("tts", {}).get("voice_path")
        except Exception:
            voice_path = None
        _tts = LocalTTS(voice_path=voice_path)
    return _tts

def _plain_for_translation(text: str) -> str:
    text = re.sub(r"[*_`#]+", "", str(text))
    text = re.sub(r"^\s*[-\u2022]\s*", "", text, flags=re.MULTILINE)
    return re.sub(r"\s+", " ", text).strip()

def _split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENTENCE_END.split(_plain_for_translation(text)) if p.strip()]
    return parts or [_plain_for_translation(text)]

def _translation_target(plan) -> str:
    if plan.prompt.startswith("<|translate|><|english|><|cans|>"):
        return "cans"
    if plan.prompt.startswith("<|translate|><|english|>"):
        return "cr"
    return "en"

def _translate_sentences(llm: LocalLLMClient, text: str, target: str) -> str:
    pieces: list[str] = []
    for sentence in _split_sentences(text):
        piece = llm.chat(
            translation_prompt(sentence, target), [], system_prompt=ARCHER_SYSTEM_PROMPT,
        ).strip()
        if piece:
            pieces.append(piece)
    return " ".join(pieces).strip()

def _answer_in_cree(llm: LocalLLMClient, english: str) -> str:
    return _translate_sentences(llm, english, "cr")

def _get_svs(neural_timbre):
    global _svs_pipeline
    if _svs_pipeline is None:
        from chat.svs_pipeline import ScratchToSungVoice, SVSConfig
        try:
            from config.config_loader import get_config
            scfg = get_config().get("svs", {})
            svs_cfg = SVSConfig(
                diffsinger_url=scfg.get("diffsinger_url", "http://127.0.0.1:8802"),
                diffsinger_timeout_s=float(scfg.get("diffsinger_timeout_s", 600.0)),
                default_voice_index=int(scfg.get("default_voice_index", 0)),
            )
        except Exception:
            svs_cfg = SVSConfig()
        _svs_pipeline = ScratchToSungVoice(neural_timbre, svs_cfg)
    return _svs_pipeline

class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    message: str
    history: list[ChatMessage] = []
    mode: str = "text"
    session_id: str = "local"

class PromptRequest(BaseModel):
    message: str

class FeedbackRequest(BaseModel):
    session_id: str = "local"
    turn_id: int | None = None
    rating: str
    correction: str = ""
    note: str = ""

class RememberRequest(BaseModel):
    text: str
    session_id: str = "local"

@router.get("/health")
def chat_health():
    try:
        rag = _get_rag()
        rag_ok, rag_chunks = True, rag.num_chunks
    except Exception as e:
        rag_ok, rag_chunks = False, 0
        logger.error(f"RAG index unavailable: {e}")

    tts = _get_tts()
    llm = _get_llm()
    return {
        "rag_ready": rag_ok,
        "rag_chunks_indexed": rag_chunks,
        "tts_ready": tts.available,
        "backend": llm.cfg.backend,
        "model": llm.cfg.model if llm.cfg.backend == "ollama" else llm.cfg.gguf_path,
        "model_installed": llm.installed(),
        "note_floor": MIN_NOTE_SCORE,
        "memory": _MEMORY.stats(),
        "web_search": str(
            ((_chat_settings().get("web_search") or {}).get("mode", "auto"))
        ),
    }

@router.post("/feedback")
def chat_feedback(req: FeedbackRequest):
    if req.rating not in {"up", "down"}:
        return JSONResponse(
            {"error": "rating must be 'up' or 'down'"}, status_code=400,
        )
    correction = req.correction
    if correction and learning.looks_like_correction(correction):
        correction = learning.corrected_answer(correction)
    feedback_id = _MEMORY.record_feedback(
        req.session_id, req.turn_id, req.rating, correction, req.note,
    )
    exported: dict = {}
    if req.rating == "down" and correction.strip():
        try:
            exported = learning.export(_MEMORY)
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"[learning] export failed: {exc}")
    return {
        "ok": bool(feedback_id),
        "feedback_id": feedback_id,
        "exported": exported,
        "stats": _MEMORY.stats(),
    }

@router.get("/memory")
def chat_memory():
    return _MEMORY.stats()

@router.delete("/memory")
def chat_memory_clear():
    _MEMORY.clear()
    return {"ok": True, "stats": _MEMORY.stats()}

@router.post("/remember")
def chat_remember(req: RememberRequest):
    fact_id = _MEMORY.remember(req.text)
    return {"ok": bool(fact_id), "fact_id": fact_id, "stats": _MEMORY.stats()}

@router.post("/prompt")
def chat_prompt(req: PromptRequest):
    message = (req.message or "").strip()
    foreign = _foreign_reply(message)
    retrieved = _get_rag().query(message, top_k=4, min_score=MIN_NOTE_SCORE)
    notes = [(Path(r.chunk.source).stem, r.chunk.text) for r in retrieved if r.chunk.text.strip()]
    plan = route(message, notes, [])
    verdict = language_of(message)
    used_notes = notes if plan.task == "song_notes" else []
    return {
        "message": message,
        "task": plan.task,
        "answer_language": plan.answer_language,
        "script": script_of(message),
        "looks_like_cree": looks_like_cree(message),
        "language": verdict.lang,
        "language_confidence": round(verdict.confidence, 3),
        "cree_share": round(verdict.cree_share, 3),
        "words": [
            {"word": word, "language": label, "confidence": round(conf, 3)}
            for word, label, conf in verdict.words
        ] if verdict.lang == "mixed" else [],
        "wants_cree": wants_cree(message),
        "notes": [
            {"source": r.chunk.source, "score": round(r.score, 4), "text": r.chunk.text}
            for r in retrieved
        ],
        "notes_used": [title for title, _ in used_notes],
        "prompt": plan.prompt,
        "system_prompt": ARCHER_SYSTEM_PROMPT,
    }

@router.post("/reindex")
def chat_reindex():
    rag = _get_rag()
    n = rag.build_or_load(force_rebuild=True)
    return {"chunks_indexed": n}

@router.post("/retrieve")
def chat_retrieve(req: ChatRequest):
    try:
        rag = _get_rag()
        retrieved = rag.query(req.message, top_k=4, min_score=MIN_NOTE_SCORE)
        return {
            "query": req.message,
            "indexed": rag.num_chunks,
            "floor": MIN_NOTE_SCORE,
            "chunks": [
                {"source": r.chunk.source, "score": round(r.score, 4),
                 "text": r.chunk.text}
                for r in retrieved
            ],
        }
    except Exception as e:  # noqa: BLE001
        logger.error(f"[chat retrieve error] {e}")
        return JSONResponse({"error": f"Retrieval failed: {e}"}, status_code=500)

def warm_chat_model() -> bool:
    try:
        rag = _get_rag()
        logger.info(f"[chat] notes index ready: {rag.num_chunks} chunks")
    except Exception as e:  # noqa: BLE001
        logger.warning(f"[chat] notes index warm-up failed: {e}")
    try:
        return _get_llm().warm()
    except Exception as e:  # noqa: BLE001
        logger.warning(f"[chat] model warm-up failed: {e}")
        return False

def _chat_settings() -> dict:
    try:
        from config.config_loader import get_config
        return (get_config() or {}).get("chat", {}) or {}
    except Exception:  # noqa: BLE001
        return {}

def _memory_on() -> bool:
    return bool((_chat_settings().get("memory") or {}).get("enabled", True))

def _server_history(req: ChatRequest) -> list[tuple[str, str]]:
    pairs = [(m.role, m.content) for m in req.history]
    if pairs or not _memory_on():
        return pairs
    out: list[tuple[str, str]] = []
    for turn in _MEMORY.recent(req.session_id, limit=6):
        out.append(("user", turn.user))
        out.append(("assistant", turn.assistant))
    return out

def _gather_context(req: ChatRequest, plan, notes) -> tuple[list, list, str | None, str | None]:
    hits: list = []
    web: list = []
    correction = None
    remembered = None
    settings = _chat_settings()
    if _memory_on():
        try:
            last = _MEMORY.last_turn(req.session_id)
            if last and learning.looks_like_correction(req.message):
                fix = learning.corrected_answer(req.message)
                _MEMORY.record_feedback(
                    req.session_id, last.id, "down", fix,
                    "auto-detected correction; rejected: " + last.assistant[:200],
                )
                if fix:
                    try:
                        learning.export(_MEMORY)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning(f"[learning] export failed: {exc}")
                correction = fix or None
            fact = learning.remember_command(req.message)
            if fact:
                _MEMORY.remember(fact)
                remembered = fact
            recall_n = int((settings.get("memory") or {}).get("recall", 3) or 3)
            hits = _MEMORY.recall(req.message, limit=recall_n)
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"[memory] context failed: {exc}")

    if plan.task in {"chat", "song_notes"} and plan.answer_language == "en":
        try:
            web_cfg = settings.get("web_search") or {}
            query = _web_query(
                req.message, has_notes=bool(notes),
                mode=str(web_cfg.get("mode", "auto")),
            )
            if query:
                web = _WEB.search(
                    query,
                    max_results=int(web_cfg.get("max_results", 5) or 5),
                    timeout=float(web_cfg.get("timeout", 8) or 8),
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"[web] context failed: {exc}")
    return hits, web, correction, remembered

def _record_turn(req: ChatRequest, plan, reply: str) -> int:
    if not _memory_on():
        return 0
    try:
        return _MEMORY.record_turn(
            req.session_id, req.message, reply, prompt=plan.prompt,
            task=plan.task, answer_language=plan.answer_language,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"[memory] turn not saved: {exc}")
        return 0

def _with_context(req: ChatRequest, plan, notes):
    history_pairs = _server_history(req)
    hits, web, correction, remembered = _gather_context(req, plan, notes)
    if hits or web or correction:
        plan = route(
            req.message, notes, history_pairs,
            memory=[(hit.kind, hit.text) for hit in hits],
            web=[{"title": r.title, "url": r.url, "snippet": r.snippet} for r in web],
            correction=correction,
        )
    return plan, hits, web, remembered

def _cree_answer_pair(llm: LocalLLMClient, english: str) -> tuple[str, bool]:
    cree = ""
    if len(_split_sentences(english)) <= _CREE_TRANSLATION_MAX_SENTENCES:
        try:
            cree = _answer_in_cree(llm, english)
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"[chat] Cree translation failed: {exc}")
            cree = ""
    if cree and _reliable_cree(cree):
        return f"{cree}\n\nEnglish answer it was translated from:\n{english}", True
    return (
        f"{english}\n\n"
        "The Cree translation was not reliable enough to show, so this is "
        "the English answer."
    ), False

def _immediate(req: ChatRequest, reply: str, plan, language: str = "english") -> dict:
    llm = _get_llm()
    turn_id = 0
    if _memory_on():
        turn_id = _MEMORY.record_turn(
            req.session_id, req.message, reply, task=plan.task,
            answer_language=plan.answer_language,
        )
    return {
        "reply": reply,
        "sources": [],
        "task": plan.task,
        "answer_language": plan.answer_language,
        "machine_translation": False,
        "used_history": plan.used_history,
        "language": language,
        "notes_used": 0,
        "model": llm.cfg.model if llm.cfg.backend == "ollama" else "llama_cpp",
        "turn_id": turn_id,
        "memory_used": 0,
        "web_used": 0,
        "remembered": False,
    }

@router.post("")
def chat(req: ChatRequest):
    started = time.perf_counter()
    foreign = _foreign_reply(req.message)
    if foreign:
        return _immediate(req, foreign, route(req.message, [], []), "english")
    plan = route(req.message, [], _server_history(req))
    quick = _quick_reply(req.message)
    if quick:
        return _immediate(req, quick, plan)
    try:
        rag = _get_rag()
        llm = _get_llm()

        retrieved = rag.query(req.message, top_k=4, min_score=MIN_NOTE_SCORE)
        notes = [(Path(r.chunk.source).stem, r.chunk.text) for r in retrieved if r.chunk.text.strip()]
        history_pairs = _server_history(req)
        plan = route(req.message, notes, history_pairs)
        plan, hits, web, remembered = _with_context(req, plan, notes)
        used_notes = notes if plan.task == "song_notes" else []
        sources = sorted({r.chunk.source for r in retrieved}) if used_notes else []
        sources = list(dict.fromkeys(sources + _web_sources(web)))

        history = [ChatTurn(role=role, content=content) for role, content in history_pairs]
        chat_history = [] if plan.task in {"translate", "orthography"} else history
        if plan.task == "translate" and len(_split_sentences(plan.payload)) > 1:
            reply_text = _translate_sentences(
                llm, plan.payload, _translation_target(plan),
            )
        else:
            reply_text = llm.chat(plan.prompt, chat_history, system_prompt=ARCHER_SYSTEM_PROMPT)
        machine_translation = False

        guard_info = None
        if plan.task == "translate":
            target = _translation_target(plan)
            if target in {"cr", "cans"}:
                reply_text, guard_info = _guard_translation(llm, plan, reply_text)
            if target in {"cr", "cans"} and not _reliable_cree(reply_text):
                reply_text = (
                    "The model could not produce a reliable Cree translation for that "
                    "text."
                )
            elif target == "en" and looks_like_cree(reply_text):
                reply_text = "The model did not produce an English translation for that text."

        if (plan.answer_language == "en" and plan.task in {"chat", "song_notes"}
                and _reliable_cree(reply_text)):
            retry = (
                f"{plan.prompt}\n\nAnswer in English. Use English words only. "
                "Do not answer in Cree."
            )
            second = llm.chat(retry, chat_history, system_prompt=ARCHER_SYSTEM_PROMPT)
            if not _reliable_cree(second):
                reply_text = second
            elif second.strip():
                translated = _translate_sentences(llm, second, "en")
                reply_text = (
                    translated if translated and not _reliable_cree(translated) else second
                )
            else:
                reply_text = second

        if plan.answer_language == "cr" and plan.task in {"song_notes", "chat"}:
            reply_text, machine_translation = _cree_answer_pair(llm, reply_text)

        reply_text = _plain_dashes(_plain_text(reply_text))
        used_model = llm.cfg.model if llm.cfg.backend == "ollama" else "llama_cpp"
        reply_is_cree = _reliable_cree(reply_text)

        turn_id = _record_turn(req, plan, reply_text)
        response: dict = {
            "reply": reply_text,
            "sources": sources,
            "task": plan.task,
            "answer_language": plan.answer_language,
            "machine_translation": machine_translation,
            "used_history": plan.used_history,
            "language": "cree" if reply_is_cree else "english",
            "notes_used": len(used_notes),
            "model": used_model,
            "turn_id": turn_id,
            "memory_used": len(hits),
            "web_used": len(web),
            "remembered": bool(remembered),
        }
        if guard_info is not None:
            response["guard"] = guard_info

        if req.mode == "audio":
            tts = _get_tts()
            if not tts.available:
                response["audio_error"] = (
                    "Text-to-speech voice not configured, set tts.voice_path in config.yaml. "
                    "Returning text only."
                )
            else:
                wav_bytes = tts.synthesize(reply_text)
                response["audio_base64"] = base64.b64encode(wav_bytes).decode("ascii")

        logger.info(
            f"[chat] {plan.task} answered in {time.perf_counter() - started:.1f}s "
            f"({len(used_notes)} notes, {len(reply_text)} chars, "
            f"{len(chat_history)} history turns)"
        )
        return response

    except RuntimeError as e:
        return JSONResponse({"error": str(e)}, status_code=503)
    except Exception as e:
        logger.error(f"[chat error] {e}")
        return JSONResponse({"error": f"Chat failed: {e}"}, status_code=500)

def _sse(payload: dict) -> str:
    return "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"

def _stream_events(req: ChatRequest):
    started = time.perf_counter()

    foreign = _foreign_reply(req.message)
    if foreign:
        payload = _immediate(req, foreign, route(req.message, [], []))
        yield _sse({"type": "token", "text": foreign})
        yield _sse({"type": "done", **payload})
        return
    plan = route(req.message, [], _server_history(req))
    quick = _quick_reply(req.message)
    if quick:
        payload = _immediate(req, quick, plan)
        yield _sse({"type": "token", "text": quick})
        yield _sse({"type": "done", **payload})
        return

    try:
        llm = _get_llm()
        rag = _get_rag()
        retrieved = rag.query(req.message, top_k=4, min_score=MIN_NOTE_SCORE)
        notes = [(Path(r.chunk.source).stem, r.chunk.text)
                 for r in retrieved if r.chunk.text.strip()]
        history_pairs = _server_history(req)
        plan = route(req.message, notes, history_pairs)
        plan, hits, web, remembered = _with_context(req, plan, notes)
        used_notes = notes if plan.task == "song_notes" else []
        sources = sorted({r.chunk.source for r in retrieved}) if used_notes else []
        sources = list(dict.fromkeys(sources + _web_sources(web)))

        if (plan.task in {"chat", "song_notes"} and plan.answer_language == "en"
                and language_of(req.message).cree_share == 0):
            yield _sse({"type": "meta", "task": plan.task,
                        "sources": sources, "notes_used": len(used_notes)})
            history = [ChatTurn(role=m.role, content=m.content) for m in req.history]
            pieces: list[str] = []
            held = ""
            for piece in llm.stream_chat(plan.prompt, history):
                held += piece
                if len(held) <= 4 and _DASH_ONLY.fullmatch(held):
                    continue
                clean = _plain_dashes(held)
                held = ""
                if clean:
                    pieces.append(clean)
                    yield _sse({"type": "token", "text": clean})
            tail = _plain_dashes(held)
            if tail:
                pieces.append(tail)
                yield _sse({"type": "token", "text": tail})
            reply = _plain_text("".join(pieces).strip())
            if plan.task == "song_notes" and not reply:
                reply = "The notes do not say."
            logger.info(
                f"[chat] streamed {plan.task} in {time.perf_counter() - started:.1f}s "
                f"({len(used_notes)} notes, {len(reply)} chars)"
            )
            turn_id = _record_turn(req, plan, reply)
            yield _sse({"type": "done", "reply": reply, "sources": sources,
                        "task": plan.task, "notes_used": len(used_notes),
                        "answer_language": "en", "turn_id": turn_id,
                        "memory_used": len(hits), "web_used": len(web),
                        "remembered": bool(remembered)})
            return

        result = chat(req)
        if isinstance(result, JSONResponse):
            detail = {}
            try:
                detail = json.loads(result.body.decode("utf-8"))
            except Exception:  # noqa: BLE001
                pass
            yield _sse({"type": "error", "error": detail.get("error", "Chat failed.")})
            return
        yield _sse({"type": "token", "text": result.get("reply", "")})
        yield _sse({"type": "done", **{k: result.get(k) for k in (
            "reply", "sources", "task", "notes_used", "answer_language",
            "machine_translation", "audio_base64", "audio_error", "turn_id",
            "memory_used", "web_used", "remembered")}})
    except RuntimeError as e:
        yield _sse({"type": "error", "error": str(e)})
    except Exception as e:  # noqa: BLE001
        logger.error(f"[chat] stream failed: {e}")
        yield _sse({"type": "error", "error": f"Chat failed: {e}"})

@router.post("/stream")
def chat_stream(req: ChatRequest):
    return StreamingResponse(
        _stream_events(req),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )

@router.post("/sing")
async def sing_from_scratch_vocal(
    file: UploadFile = File(...),
    voice_index: int = Form(0),
):
    try:
        import server as _server
        neural_timbre = getattr(_server, "neural_timbre", None)
    except Exception:
        neural_timbre = None

    if neural_timbre is None:
        return JSONResponse(
            {"error": "Neural timbre stage not loaded on the server, check startup logs."},
            status_code=503,
        )

    svs = _get_svs(neural_timbre)

    raw = await file.read()
    audio, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    try:
        converted = svs.hum_to_archer(audio, sr, voice_index=voice_index)
    except RuntimeError as e:
        return JSONResponse({"error": str(e)}, status_code=503)

    out_buf = io.BytesIO()
    sf.write(out_buf, converted.astype(np.float32), sr, format="WAV")
    out_buf.seek(0)
    return Response(content=out_buf.read(), media_type="audio/wav")

class SingFromLyricsRequest(BaseModel):
    lyrics: str
    notes: list[dict]
    voice_index: int = 0

@router.post("/sing-from-lyrics")
def sing_from_lyrics(req: SingFromLyricsRequest):
    try:
        import server as _server
        neural_timbre = getattr(_server, "neural_timbre", None)
    except Exception:
        neural_timbre = None

    if neural_timbre is None:
        return JSONResponse(
            {"error": "Neural timbre stage not loaded on the server, check startup logs."},
            status_code=503,
        )

    svs = _get_svs(neural_timbre)
    try:
        converted = svs.lyrics_and_melody_to_archer(req.lyrics, req.notes, voice_index=req.voice_index)
    except RuntimeError as e:
        return JSONResponse({"error": str(e)}, status_code=503)

    out_buf = io.BytesIO()
    sf.write(out_buf, converted.astype(np.float32), 44100, format="WAV")
    out_buf.seek(0)
    return Response(content=out_buf.read(), media_type="audio/wav")
