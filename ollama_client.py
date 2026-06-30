"""Thin wrapper around Ollama /api/generate with logprobs support."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import requests

DEFAULT_BASE_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
DEFAULT_STOP = ["\nQ:", "\n\nQ:", " Q:", "  Q:"]


@dataclass
class TokenLogprob:
    token: str
    logprob: float
    top_logprobs: list[TokenLogprob] = field(default_factory=list)


@dataclass
class LogprobStep:
    token: str
    logprob: float
    top_logprobs: list[TokenLogprob]


@dataclass
class GenerateResponse:
    text: str
    logprobs: list[LogprobStep]


class OllamaError(Exception):
    pass


class OllamaClient:
    def __init__(self, base_url: str = DEFAULT_BASE_URL, model: str = "llama3.2:1b") -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model

    def generate(
        self,
        prompt: str,
        *,
        num_predict: int,
        logprobs: bool = True,
        top_logprobs: int = 2,
        temperature: float = 0.0,
        stop: list[str] | None = DEFAULT_STOP,
    ) -> GenerateResponse:
        options: dict[str, Any] = {
            "num_predict": num_predict,
            "temperature": temperature,
        }
        if stop:
            options["stop"] = stop

        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "raw": True,
            "options": options,
        }
        if logprobs:
            payload["logprobs"] = True
            payload["top_logprobs"] = top_logprobs

        try:
            resp = requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=300,
            )
        except requests.RequestException as exc:
            raise OllamaError(f"Failed to reach Ollama at {self.base_url}: {exc}") from exc

        if resp.status_code != 200:
            raise OllamaError(f"Ollama generate failed ({resp.status_code}): {resp.text}")

        data = resp.json()
        if "error" in data:
            raise OllamaError(data["error"])

        raw_logprobs = data.get("logprobs") or []
        if logprobs and not raw_logprobs:
            raise OllamaError(
                "Ollama did not return logprobs. Requires Ollama >= 0.12.11 with logprobs support."
            )

        steps: list[LogprobStep] = []
        for step in raw_logprobs:
            top = [
                TokenLogprob(token=t["token"], logprob=t["logprob"])
                for t in step.get("top_logprobs", [])
            ]
            steps.append(
                LogprobStep(
                    token=step.get("token", ""),
                    logprob=step.get("logprob", float("-inf")),
                    top_logprobs=top,
                )
            )

        return GenerateResponse(text=data.get("response", ""), logprobs=steps)

    def health_check(self) -> None:
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=10)
        except requests.RequestException as exc:
            raise OllamaError(f"Ollama not reachable at {self.base_url}: {exc}") from exc

        if resp.status_code != 200:
            raise OllamaError(f"Ollama health check failed ({resp.status_code})")

        models = {m["name"].split(":")[0] for m in resp.json().get("models", [])}
        model_base = self.model.split(":")[0]
        full_names = {m["name"] for m in resp.json().get("models", [])}

        if self.model not in full_names and model_base not in models:
            available = ", ".join(sorted(full_names)) or "(none)"
            raise OllamaError(f"Model '{self.model}' not found. Available: {available}")

    def get_top_k_first_tokens(self, prompt: str, k: int) -> list[TokenLogprob]:
        resp = self.generate(
            prompt,
            num_predict=1,
            logprobs=True,
            top_logprobs=min(max(k * 3, k + 10), 20),
            stop=[],
        )
        if not resp.logprobs:
            return []

        step = resp.logprobs[0]
        all_top = step.top_logprobs
        top2 = [
            TokenLogprob(t.token, t.logprob)
            for t in all_top[:2]
        ]

        greedy = TokenLogprob(token=step.token, logprob=step.logprob, top_logprobs=top2)
        seen: set[str] = {greedy.token}
        unique: list[TokenLogprob] = [greedy]

        for token in all_top:
            if token.token in seen:
                continue
            if not token.token.strip() or len(token.token.strip()) <= 1:
                continue
            seen.add(token.token)
            unique.append(
                TokenLogprob(token.token, token.logprob, top_logprobs=top2)
            )
            if len(unique) >= k:
                break
        return unique
