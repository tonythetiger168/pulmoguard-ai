"""
llm.py — OpenAI 相容 chat completions（含 tool calling）的最小客戶端

本機預設：Ollama（http://localhost:11434/v1）+ Gemma 4 E4B 4-bit，RTX 4060 8 GB 放得下。
HeliosLM、vLLM、llama.cpp server 只要提供 OpenAI 相容 API 都能直接換上。
環境變數沿用報告產生器：PULMOGUARD_LLM_BASE_URL / PULMOGUARD_LLM_MODEL / PULMOGUARD_LLM_API_KEY。
"""
from __future__ import annotations

import os
from typing import Protocol


class ChatLLM(Protocol):
    name: str

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        """回傳 OpenAI 格式的 assistant message：{"role": "assistant", "content": ..., "tool_calls": [...]}"""
        ...


class OpenAICompatible:
    def __init__(self, base_url: str | None = None, model: str | None = None, api_key: str | None = None,
                 timeout: float = 120.0, temperature: float = 0.2):
        self.base = (base_url or os.environ.get("PULMOGUARD_LLM_BASE_URL", "http://localhost:11434/v1")).rstrip("/")
        self.model = model or os.environ.get("PULMOGUARD_LLM_MODEL", "gemma4:e4b")
        self.key = api_key or os.environ.get("PULMOGUARD_LLM_API_KEY", "none")
        self.timeout = timeout
        self.temperature = temperature
        self.name = f"llm:{self.model}@{self.base}"

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        import requests

        body = {"model": self.model, "messages": messages, "temperature": self.temperature}
        if tools:
            body["tools"] = [{"type": "function", "function": t} for t in tools]
        r = requests.post(f"{self.base}/chat/completions", json=body, timeout=self.timeout,
                          headers={"Authorization": f"Bearer {self.key}"})
        r.raise_for_status()
        msg = r.json()["choices"][0]["message"]
        msg.setdefault("content", "")
        msg["content"] = msg["content"] or ""
        return msg
