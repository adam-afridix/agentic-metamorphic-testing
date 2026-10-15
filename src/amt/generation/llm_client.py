"""Thin client for a local Ollama server (Qwen3). Uses the HTTP API directly via requests."""
from __future__ import annotations

import copy
import re
import time

import requests

from amt.core.config import load_config


class LLMError(RuntimeError):
    pass


# After a server-side failure the same request would fail the same way (the seed is fixed), so a retry
# changes the seed and discourages the repetition loops that make Ollama abort with
# "prediction aborted, token repeat limit reached".
RETRY_REPEAT_PENALTY = 1.1


_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)
_THINK_OPEN = re.compile(r"<think>.*\Z", re.DOTALL)


def strip_thinking(text: str) -> str:
    """Remove Qwen3 <think> blocks, including an unterminated one at the end."""
    return _THINK_OPEN.sub("", _THINK_BLOCK.sub("", text)).strip()


class OllamaClient:
    def __init__(
        self,
        model: str = "qwen3:4b",
        host: str = "http://localhost:11434",
        temperature: float = 0.4,
        timeout_s: float = 300,
        num_ctx: int = 8192,
        num_predict: int = 2048,
        seed: int | None = 42,
        max_retries: int = 2,
        session=None,
        sleep=time.sleep,
    ):
        self.model = model
        self.host = host.rstrip("/")
        self.temperature = temperature
        self.timeout_s = timeout_s
        self.num_ctx = num_ctx
        self.num_predict = num_predict
        self.seed = seed
        self.max_retries = max_retries
        self.session = session or requests.Session()
        self._sleep = sleep

    @classmethod
    def from_config(cls, config: dict | None = None, **overrides) -> "OllamaClient":
        cfg = config or load_config()
        llm = cfg["llm"]
        kwargs = dict(
            model=llm["model"],
            host=llm["host"],
            temperature=llm["temperature"],
            timeout_s=llm["timeout_s"],
            num_ctx=llm["num_ctx"],
            num_predict=llm["num_predict"],
            max_retries=llm["max_retries"],
            seed=cfg.get("seed"),
        )
        kwargs.update(overrides)
        return cls(**kwargs)

    def installed_models(self) -> list[str]:
        r = self.session.get(f"{self.host}/api/tags", timeout=10)
        r.raise_for_status()
        return [m["name"] for m in r.json().get("models", [])]

    def is_available(self) -> bool:
        """True if the server answers and the configured model is installed."""
        try:
            return self.model in self.installed_models()
        except requests.RequestException:
            return False

    @staticmethod
    def _perturbed(payload: dict, attempt: int) -> dict:
        """A copy of the request for a retry after a server error: new seed, mild repeat penalty."""
        retry = copy.deepcopy(payload)
        if "seed" in retry["options"]:
            retry["options"]["seed"] += attempt
        retry["options"]["repeat_penalty"] = RETRY_REPEAT_PENALTY
        return retry

    def chat(
        self,
        messages: list[dict],
        json_mode: bool = False,
        temperature: float | None = None,
        seed: int | None = None,
    ) -> str:
        """Send a chat request and return the reply text with thinking removed."""
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "think": False,
            "options": {
                "temperature": self.temperature if temperature is None else temperature,
                "num_ctx": self.num_ctx,
                "num_predict": self.num_predict,
            },
        }
        s = self.seed if seed is None else seed
        if s is not None:
            payload["options"]["seed"] = s
        if json_mode:
            payload["format"] = "json"

        last_err: Exception | None = None
        body = payload
        for attempt in range(self.max_retries + 1):
            try:
                r = self.session.post(f"{self.host}/api/chat", json=body, timeout=self.timeout_s)
            except (requests.ConnectionError, requests.Timeout) as e:
                last_err = e
            else:
                if r.status_code == 200:
                    try:
                        content = r.json()["message"]["content"]
                    except (ValueError, KeyError) as e:
                        raise LLMError(f"unexpected Ollama response: {r.text[:200]}") from e
                    return strip_thinking(content)
                if r.status_code < 500:
                    raise LLMError(f"Ollama returned {r.status_code}: {r.text[:200]}")
                last_err = LLMError(f"Ollama returned {r.status_code}: {r.text[:200]}")
                body = self._perturbed(payload, attempt + 1)
            if attempt < self.max_retries:
                self._sleep(2 ** attempt)
        raise LLMError(f"Ollama request failed after {self.max_retries + 1} attempts: {last_err}")
