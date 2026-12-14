from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import requests
from loguru import logger

from chat.archer_prompt import ARCHER_SYSTEM_PROMPT


@dataclass
class ChatTurn:
    role: str
    content: str

@dataclass
class LLMConfig:
    backend: str = "ollama"
    ollama_url: str = "http://127.0.0.1:11434"
    model: str = "archer:14b"
    gguf_path: str | None = None
    n_ctx: int = 4096
    temperature: float = 0.0
    max_tokens: int = 260
    timeout_s: float = 120.0
    keep_alive: str = "1h"
    num_thread: int = 0
    min_p: float = 0.05
    top_p: float = 1.0
    top_k: int = 0
    dry_multiplier: float = 0.8
    dry_base: float = 1.75
    dry_allowed_length: int = 2
    repeat_penalty: float | None = None
    repeat_last_n: int | None = None

class LocalLLMClient:
    def __init__(self, config: LLMConfig | None = None):
        self.cfg = config or LLMConfig()
        self._llama_cpp_model = None
        self._checked = False

    def installed(self) -> bool | None:
        if self.cfg.backend == "llama_cpp":
            return bool(self.cfg.gguf_path) and Path(self.cfg.gguf_path).exists()
        try:
            resp = requests.get(f"{self.cfg.ollama_url}/api/tags", timeout=2.0)
            resp.raise_for_status()
            return self.cfg.model in [m["name"] for m in resp.json().get("models", [])]
        except requests.exceptions.RequestException:
            return None

    def _ensure_backend(self) -> None:
        if self.cfg.backend == "llama_cpp":
            return
        if self.cfg.backend != "ollama":
            raise ValueError(f"Unknown LLM backend: {self.cfg.backend!r}")
        if self._checked:
            return
        try:
            resp = requests.get(f"{self.cfg.ollama_url}/api/tags", timeout=3.0)
            resp.raise_for_status()
            available = [m["name"] for m in resp.json().get("models", [])]
        except requests.exceptions.RequestException as e:
            raise RuntimeError(
                f"Can't reach Ollama at {self.cfg.ollama_url}: {e}\n"
                "Start it with `ollama serve`, or switch chat.backend to 'llama_cpp' "
                "in config.yaml and set chat.gguf_path."
            ) from e
        if self.cfg.model not in available:
            tag = self.cfg.model.split(":")[-1]
            raise RuntimeError(
                f"The Archer model '{self.cfg.model}' is not installed in Ollama. "
                "Install it once:\n"
                "  mkdir -p assets/archer_llm\n"
                f"  cp archer-{tag}.Q4_K_M.gguf Modelfile assets/archer_llm/\n"
                f"  cd assets/archer_llm && ollama create {self.cfg.model} -f Modelfile\n"
                "There is no second chat model to fall back to."
            )
        self._checked = True

    def chat(self, user_message: str, history: list[ChatTurn],
             system_prompt: str = ARCHER_SYSTEM_PROMPT) -> str:
        self._ensure_backend()
        temperature = self.cfg.temperature
        max_tokens = self.cfg.max_tokens

        if self.cfg.backend == "ollama":
            return self._chat_ollama(user_message, history, system_prompt,
                                     temperature, max_tokens)
        return self._chat_llama_cpp(user_message, history, system_prompt,
                                    temperature, max_tokens)

    def _messages(self, user_message: str, history: list[ChatTurn], system_prompt: str):
        messages = [{"role": "system", "content": system_prompt}]
        for turn in history[-8:]:
            messages.append({"role": turn.role, "content": turn.content})
        messages.append({"role": "user", "content": user_message})
        return messages

    def _options(self, temperature: float, max_tokens: int) -> dict:
        options = {
            "temperature": temperature,
            "num_predict": max_tokens,
            "num_ctx": self.cfg.n_ctx,
        }
        if self.cfg.num_thread > 0:
            options["num_thread"] = self.cfg.num_thread
        if self.cfg.min_p > 0:
            options["min_p"] = self.cfg.min_p
            options["top_p"] = self.cfg.top_p
            options["top_k"] = self.cfg.top_k
        if self.cfg.dry_multiplier > 0:
            options["dry_multiplier"] = self.cfg.dry_multiplier
            options["dry_base"] = self.cfg.dry_base
            options["dry_allowed_length"] = self.cfg.dry_allowed_length
        if self.cfg.repeat_penalty is not None:
            options["repeat_penalty"] = self.cfg.repeat_penalty
        if self.cfg.repeat_last_n is not None:
            options["repeat_last_n"] = self.cfg.repeat_last_n
        return options

    def _ollama_body(self, user_message: str, history: list[ChatTurn],
                     system_prompt: str, temperature: float, max_tokens: int,
                     stream: bool) -> dict:
        return {
            "model": self.cfg.model,
            "messages": self._messages(user_message, history, system_prompt),
            "stream": stream,
            "keep_alive": self.cfg.keep_alive,
            "options": self._options(temperature, max_tokens),
        }

    def _chat_ollama(self, user_message: str, history: list[ChatTurn],
                     system_prompt: str, temperature: float, max_tokens: int) -> str:
        try:
            resp = requests.post(
                f"{self.cfg.ollama_url}/api/chat",
                json=self._ollama_body(user_message, history, system_prompt,
                                       temperature, max_tokens, stream=False),
                timeout=(10.0, self.cfg.timeout_s),
            )
        except requests.exceptions.Timeout as e:
            raise RuntimeError(
                "The model did not answer within "
                f"{self.cfg.timeout_s:.0f}s. If the machine is short of memory "
                "Ollama reloads the weights on the next message, which is slow: "
                "check `free -m` and `ollama ps`."
            ) from e
        resp.raise_for_status()
        return resp.json().get("message", {}).get("content", "").strip()

    def stream_chat(self, user_message: str, history: list[ChatTurn],
                    system_prompt: str = ARCHER_SYSTEM_PROMPT) -> Iterator[str]:
        self._ensure_backend()
        if self.cfg.backend != "ollama":
            yield self.chat(user_message, history, system_prompt)
            return
        with requests.post(
            f"{self.cfg.ollama_url}/api/chat",
            json=self._ollama_body(user_message, history, system_prompt,
                                   self.cfg.temperature, self.cfg.max_tokens, stream=True),
            stream=True,
            timeout=(10.0, self.cfg.timeout_s),
        ) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines(decode_unicode=True):
                if not line:
                    continue
                try:
                    chunk = json.loads(line)
                except ValueError:
                    continue
                piece = (chunk.get("message") or {}).get("content", "")
                if piece:
                    yield piece
                if chunk.get("done"):
                    break

    def warm(self) -> bool:
        if self.cfg.backend != "ollama":
            return False
        try:
            self._ensure_backend()
            resp = requests.post(
                f"{self.cfg.ollama_url}/api/chat",
                json={
                    "model": self.cfg.model,
                    "messages": [{"role": "user", "content": "<|song|>\nhello"}],
                    "stream": False,
                    "keep_alive": self.cfg.keep_alive,
                    "options": self._options(0.0, 1),
                },
                timeout=(5.0, 600.0),
            )
            resp.raise_for_status()
            return True
        except Exception as e:  # noqa: BLE001
            logger.warning(f"[chat] model warm-up failed: {e}")
            return False

    def _load_llama_cpp(self):
        if not self.cfg.gguf_path:
            raise RuntimeError(
                "chat.backend is 'llama_cpp' but chat.gguf_path is not set. "
                "Point it at the exported Q4_K_M GGUF, the same model the Ollama "
                "backend serves as chat.model."
            )
        if self._llama_cpp_model is not None:
            return self._llama_cpp_model
        from llama_cpp import Llama
        logger.info(f"Loading GGUF model from {self.cfg.gguf_path} (CPU, this can take a bit)...")
        self._llama_cpp_model = Llama(
            model_path=self.cfg.gguf_path,
            n_ctx=self.cfg.n_ctx,
            n_threads=None,
            verbose=False,
        )
        return self._llama_cpp_model

    def _chat_llama_cpp(self, user_message: str, history: list[ChatTurn],
                        system_prompt: str, temperature: float, max_tokens: int) -> str:
        model = self._load_llama_cpp()
        sampling = {
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if self.cfg.min_p > 0:
            sampling["min_p"] = self.cfg.min_p
            sampling["top_p"] = self.cfg.top_p
            sampling["top_k"] = self.cfg.top_k
        if self.cfg.repeat_penalty is not None:
            sampling["repeat_penalty"] = self.cfg.repeat_penalty
        if self.cfg.repeat_last_n is not None:
            sampling["repeat_last_n"] = self.cfg.repeat_last_n
        result = model.create_chat_completion(
            messages=self._messages(user_message, history, system_prompt),
            **sampling,
        )
        return result["choices"][0]["message"]["content"].strip()
